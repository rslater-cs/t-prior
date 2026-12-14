"""Evaluate a checkpoint with its learned, randomized, zero, or absent prior."""
from __future__ import annotations

import argparse
from itertools import islice
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from config import make_config
from data import eval_batches, training_data
from generate import choose_device
from model import PriorTransformer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Checkpoint file, for example runs/my-run/best.pt")
    parser.add_argument("--prior", choices=("learned", "random", "zero", "none", "all"),
                        default="learned", help="Prior condition to evaluate")
    parser.add_argument("--device", help="Override checkpoint device setting (auto, cpu, cuda, ...)")
    parser.add_argument("--batch-size", type=int, help="Override evaluation batch size")
    parser.add_argument("--max-eval-samples", type=int,
                        help="Limit evaluation chunks; defaults to checkpoint config")
    parser.add_argument("--max-batches", type=int,
                        help="Evaluate only the first N batches")
    parser.add_argument("--seed", type=int, default=123,
                        help="Seed used to create a random prior")
    parser.add_argument("--random-prior-std", type=float, default=0.02,
                        help="Initialization standard deviation for the random prior")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_eval_samples is not None and args.max_eval_samples < 1:
        parser.error("--max-eval-samples must be at least 1")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be at least 1")
    if args.random_prior_std < 0 or not math.isfinite(args.random_prior_std):
        parser.error("--random-prior-std must be finite and nonnegative")
    return args


def evaluate_condition(model, loader, device, prior_override, max_batches):
    total_nll = 0.0
    total_correct = 0
    total_tokens = 0
    batches = loader if max_batches is None else islice(loader, max_batches)

    with torch.inference_mode():
        for batch in batches:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            logits = model(input_ids, prior_override=prior_override)
            total_nll += F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum"
            ).item()
            total_correct += (logits.argmax(dim=-1) == labels).sum().item()
            total_tokens += labels.numel()

    if total_tokens == 0:
        raise ValueError("The evaluation split contains no tokens to score")
    mean_nll = total_nll / total_tokens
    try:
        ppl = math.exp(mean_nll)
    except OverflowError:
        ppl = math.inf
    return {
        "nll": mean_nll,
        "perplexity": ppl,
        "top1_accuracy": total_correct / total_tokens,
        "tokens": total_tokens,
    }


def main():
    cli = parse_args()
    checkpoint_path = cli.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model" not in checkpoint or "config" not in checkpoint:
        raise ValueError("Checkpoint must contain 'model' and 'config' entries")
    overrides = {}
    for key in ("device", "batch_size", "max_eval_samples"):
        value = getattr(cli, key)
        if value is not None:
            overrides[key] = value
    args = make_config(overrides, checkpoint["config"])

    device = choose_device() if args.device == "auto" else torch.device(args.device)
    data, tokenizer = training_data(args, checkpoint_path.parent)
    model = PriorTransformer(
        vocab_size=len(tokenizer),
        d_model=args.d_model,
        n_blocks=args.n_blocks,
        n_heads=args.n_heads,
        max_seq_len=args.block_size,
        max_prior_len=args.prior_len,
        dropout=args.dropout,
        attn_include_x=args.attn_include_x,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    loader = eval_batches(data["eval"], args, device)

    modes = ("learned", "random", "zero", "none") if cli.prior == "all" else (cli.prior,)
    random_generator = torch.Generator(device="cpu").manual_seed(cli.seed)
    random_prior = (
        torch.randn(
            model.max_prior_len, model.d_model, generator=random_generator,
            dtype=torch.float32,
        ) * cli.random_prior_std
    ).to(device)
    overrides_by_mode = {
        "learned": None,
        "random": random_prior,
        "zero": torch.zeros_like(model.prior_tokens),
        # An empty sequence removes prior slots from attention. X remains
        # available when attn_include_x is enabled in the checkpoint config.
        "none": torch.empty((0, model.d_model), device=device),
    }

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}; attn_include_x: {args.attn_include_x}")
    print(f"Evaluation chunks: {len(data['eval'])}; batch size: {args.batch_size}")
    results = {}
    for mode in modes:
        # Build a fresh deterministic loader for each condition.
        loader = eval_batches(data["eval"], args, device)
        results[mode] = evaluate_condition(
            model, loader, device, overrides_by_mode[mode], cli.max_batches
        )

    baseline = results.get("learned")
    for mode in modes:
        result = results[mode]
        extra = ""
        if baseline is not None and mode != "learned":
            extra = f"  delta_nll={result['nll'] - baseline['nll']:+.4f}"
        print(
            f"prior={mode:7s} nll={result['nll']:.4f} "
            f"ppl={result['perplexity']:.3f} "
            f"top1_accuracy={result['top1_accuracy']:.4f} "
            f"tokens={result['tokens']}{extra}"
        )


if __name__ == "__main__":
    main()
