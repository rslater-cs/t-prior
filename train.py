from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import islice
import math
from pathlib import Path
import random
import shutil
import signal
import tempfile
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from tqdm import tqdm

from checkpoints import atomic_write, open_run, save_checkpoint, save_config, tokenizer_dir
from config import parse_config
from data import eval_batches, prepare_data, training_batches, training_data
from generate import choose_device
from model import PriorTransformer


@dataclass
class Progress:
    epoch: int = 1
    batch: int = 0
    step: int = 0
    best_val: float = math.inf
    val_loss: float | None = None
    epoch_loss_sum: float = 0.0
    epoch_tokens: int = 0
    running_loss: float = 0.0
    running_steps: int = 0


def make_optimizer(model, args):
    other = [p for name, p in model.named_parameters() if name != "prior_tokens"]
    groups = [{"params": other, "lr": args.lr}]
    if model.prior_tokens.numel():
        groups.append({
            "params": [model.prior_tokens],
            "lr": args.lr * args.prior_lr_multiplier,
            "weight_decay": 0.0,
        })
    return torch.optim.AdamW(
        groups,
        weight_decay=args.weight_decay,
    )


def find_batch_size(model, args, max_batch_size, device, accelerator):
    """Find the largest training batch that fits with a small VRAM reserve."""
    if not args.auto_batch_size:
        return
    if device.type != "cuda":
        print("Automatic batch sizing requires CUDA; using configured batch size "
              f"{args.batch_size}", flush=True)
        return

    torch.cuda.synchronize(device)
    total_memory = torch.cuda.get_device_properties(device).total_memory
    memory_budget = int(total_memory * 0.95)
    original_state = {name: value.detach().cpu().clone()
                      for name, value in model.state_dict().items()}
    cpu_rng = torch.get_rng_state()
    cuda_rng = accelerator.get_rng_state(device)
    original_training = model.training
    best = 0
    high = None
    candidate = 1

    def try_batch_size(batch_size):
        optimizer = None
        loss = None
        inputs = None
        labels = None
        fits = False
        peak_reserved = 0
        try:
            model.load_state_dict(original_state)
            model.train()
            optimizer = make_optimizer(model, args)
            optimizer.zero_grad(set_to_none=True)
            inputs = torch.zeros((batch_size, args.block_size), dtype=torch.long, device=device)
            labels = torch.zeros_like(inputs)
            torch.cuda.reset_peak_memory_stats(device)
            loss = batch_loss(model, {"input_ids": inputs, "labels": labels},
                              device, args.precision)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            torch.cuda.synchronize(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
            fits = peak_reserved <= memory_budget
        except torch.cuda.OutOfMemoryError:
            torch.cuda.synchronize(device)
        finally:
            if optimizer is not None:
                del optimizer
            model.zero_grad(set_to_none=True)
            del loss, inputs, labels
            torch.cuda.empty_cache()
            model.load_state_dict(original_state)
            torch.set_rng_state(cpu_rng)
            accelerator.set_rng_state(cuda_rng, device)
            model.train(original_training)
        return fits, peak_reserved

    while candidate <= max_batch_size:
        fits, peak_reserved = try_batch_size(candidate)
        print(f"Batch size probe: {candidate} {'fits' if fits else 'does not fit'}"
              + (f" (peak reserved {peak_reserved / 1024**3:.2f} GiB)" if peak_reserved else ""),
              flush=True)
        if not fits:
            high = candidate
            break
        best = candidate
        if candidate == max_batch_size:
            break
        candidate = min(candidate * 2, max_batch_size)

    if high is not None:
        low = best + 1
        upper = high - 1
        while low <= upper:
            candidate = (low + upper) // 2
            fits, peak_reserved = try_batch_size(candidate)
            print(f"Batch size probe: {candidate} {'fits' if fits else 'does not fit'}"
                  + (f" (peak reserved {peak_reserved / 1024**3:.2f} GiB)" if peak_reserved else ""),
                  flush=True)
            if fits:
                best = candidate
                low = candidate + 1
            else:
                upper = candidate - 1

    if best < 1:
        raise ValueError("No training batch fits in CUDA memory with the 5% reserve; "
                         "reduce block_size/model size or use a larger GPU")
    args.batch_size = best
    print(f"Using automatically selected batch size {best} "
          f"(5% CUDA memory reserve; search capped at {max_batch_size})", flush=True)


def perplexity(loss):
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


def autocast_context(device, precision):
    if precision == "fp32":
        return nullcontext()
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("fp16 precision currently requires a CUDA device; use bf16 or fp32")
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def batch_loss(model, batch, device, precision):
    x = batch["input_ids"].to(device, non_blocking=True)
    y = batch["labels"].to(device, non_blocking=True)
    with autocast_context(device, precision):
        logits = model(x)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)


@torch.no_grad()
def evaluate(model, loader, device, max_batches, precision):
    model.eval()
    batches = loader if max_batches is None else islice(loader, max_batches)
    losses = [batch_loss(model, batch, device, precision).item() for batch in batches]
    model.train()
    return sum(losses) / len(losses)


def save_tokenizer(tokenizer, run):
    if (tokenizer_dir(run) / "tokenizer_config.json").is_file():
        return
    temporary = Path(tempfile.mkdtemp(prefix=".tokenizer-", dir=run))
    try:
        tokenizer.save_pretrained(temporary)
        temporary.rename(run / "tokenizer")
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def train(run, args, checkpoint, stopping):
    device = choose_device() if args.device == "auto" else torch.device(args.device)
    accelerator = getattr(torch, device.type, None) if device.type in {"cuda", "xpu"} else None
    if device.type in {"cuda", "xpu"} and (accelerator is None or not accelerator.is_available()):
        raise ValueError(f"Requested {device} but PyTorch cannot access that accelerator")
    if accelerator is not None:
        accelerator.set_device(device.index or 0)
    if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("bf16 precision was requested, but this CUDA device does not support bfloat16")
    if args.precision == "fp16" and device.type != "cuda":
        raise ValueError("fp16 precision currently requires a CUDA device; use bf16 or fp32")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"Run directory: {run}", flush=True)
    print(f"Device: {device}", flush=True)

    dataset, tokenizer = training_data(args, tokenizer_dir(run))
    fingerprints = {split: dataset[split]._fingerprint for split in ("train", "eval")}
    if checkpoint is not None and checkpoint.get("data_fingerprints", fingerprints) != fingerprints:
        raise ValueError("Dataset fingerprints changed since the checkpoint")
    model = PriorTransformer(
        vocab_size=len(tokenizer), d_model=args.d_model, n_blocks=args.n_blocks,
        n_heads=args.n_heads, max_seq_len=args.block_size,
        max_prior_len=args.prior_len, dropout=args.dropout,
        attn_include_x=args.attn_include_x,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Learned prior: {tuple(model.prior_tokens.shape)} "
          f"({model.prior_tokens.numel():,} trainable parameters)")
    find_batch_size(model, args, len(dataset["train"]), device, accelerator)
    steps_per_epoch = math.ceil(len(dataset["train"]) / args.batch_size)
    valid_loader = eval_batches(dataset["eval"], args, device)
    optimizer = make_optimizer(model, args)
    scaler = torch.cuda.amp.GradScaler(enabled=args.precision == "fp16") if device.type == "cuda" else None

    progress = Progress()
    if checkpoint is not None:
        saved_batch_size = checkpoint.get("config", {}).get("batch_size", args.batch_size)
        batch_size_changed = saved_batch_size != args.batch_size
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "progress" in checkpoint:
            progress = Progress(**checkpoint["progress"])
            random.setstate(checkpoint["python_rng"])
            torch.set_rng_state(checkpoint["torch_rng"])
            if accelerator is not None and checkpoint.get("rng_device") == device.type:
                accelerator.set_rng_state(checkpoint["accelerator_rng"], device)
            if batch_size_changed:
                progress.batch = 0
                progress.epoch_loss_sum = 0.0
                progress.epoch_tokens = 0
                progress.running_loss = 0.0
                progress.running_steps = 0
                print("Batch size changed; restarting the current epoch from its beginning")
        else:
            step = checkpoint["step"]
            if batch_size_changed:
                old_steps_per_epoch = math.ceil(len(dataset["train"]) / saved_batch_size)
                completed_epochs = step // old_steps_per_epoch
                batch = 0
                print("Batch size changed; restarting the current epoch from its beginning")
            else:
                completed_epochs, batch = divmod(step, steps_per_epoch)
            progress = Progress(epoch=completed_epochs + 1, batch=batch, step=step,
                                best_val=checkpoint["val_loss"], val_loss=checkpoint["val_loss"])
            print("Legacy checkpoint restored using its saved step and optimizer state")
        print(f"Resuming at step {progress.step}, epoch {progress.epoch}, batch {progress.batch}")
    del checkpoint

    completed_epochs = progress.epoch - 1
    if args.epochs < completed_epochs or (args.epochs == completed_epochs and progress.batch):
        raise ValueError("epochs cannot be earlier than the checkpoint's progress")
    save_tokenizer(tokenizer, run)
    if progress.epoch <= args.epochs:
        (run / "completed").unlink(missing_ok=True)
    save_config(run, args)

    def save(kind):
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": vars(args),
            "step": progress.step, "val_loss": progress.val_loss, "vocab_size": len(tokenizer),
            "prior_tokens": model.prior_tokens.detach().cpu(),
            "progress": asdict(progress), "finished": progress.epoch > args.epochs,
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "rng_device": device.type, "data_fingerprints": fingerprints,
        }
        if accelerator is not None:
            state["accelerator_rng"] = accelerator.get_rng_state(device)
        tqdm.write(f"Saved {save_checkpoint(run, kind, state)}")

    interval = args.poll_minutes * 60
    next_poll = time.monotonic() + interval
    while progress.epoch <= args.epochs and not stopping():
        epoch = progress.epoch
        loader = training_batches(dataset["train"], args, epoch, progress.batch, device)
        with tqdm(total=steps_per_epoch, initial=progress.batch, desc=f"Epoch {epoch}/{args.epochs}",
                  unit="batch", dynamic_ncols=True) as batches:
            for batch in loader:
                if stopping():
                    break
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(model, batch, device, args.precision)
                if scaler is not None and args.precision == "fp16":
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                value = loss.item()
                tokens = batch["labels"].numel()
                progress.step += 1
                progress.batch += 1
                progress.running_loss += value
                progress.running_steps += 1
                progress.epoch_loss_sum += value * tokens
                progress.epoch_tokens += tokens
                train_loss = progress.epoch_loss_sum / progress.epoch_tokens
                batches.set_postfix(train_loss=f"{train_loss:.4f}",
                                    train_ppl=f"{perplexity(train_loss):.2f}", refresh=False)
                batches.update()

                end_of_epoch = progress.batch == steps_per_epoch
                if end_of_epoch or progress.step % args.eval_every == 0:
                    val = evaluate(model, valid_loader, device, args.eval_batches, args.precision)
                    progress.val_loss = val
                    tqdm.write(f"epoch={epoch} step={progress.step} train_loss="
                               f"{progress.running_loss / progress.running_steps:.4f} "
                               f"val_loss={val:.4f} val_ppl={perplexity(val):.2f} "
                               f"prior_norm={model.prior_tokens.norm().item():.3f}")
                    progress.running_loss = 0.0
                    progress.running_steps = 0
                    if end_of_epoch:
                        progress.epoch += 1
                        progress.batch = 0
                        progress.epoch_loss_sum = 0.0
                        progress.epoch_tokens = 0
                    if math.isfinite(val) and val < progress.best_val:
                        progress.best_val = val
                        save("best")

                if progress.epoch <= args.epochs and interval and time.monotonic() >= next_poll:
                    save("poll")
                    next_poll = time.monotonic() + interval

    save("poll")
    if progress.epoch > args.epochs:
        atomic_write(run / "completed", lambda file: file.write(b"complete\n"))
    else:
        print(f"Training interrupted at step {progress.step}. Resume from {run}", flush=True)
    print(f"Best validation loss: {progress.best_val:.4f}")


def main():
    args, overrides, prepare = parse_config()
    if prepare:
        prepare_data(args)
        return

    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    with open_run(args, overrides) as (run, settings, checkpoint):
        train(run, settings, checkpoint, lambda: interrupted)


if __name__ == "__main__":
    main()
