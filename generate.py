"""Generate text using a trained PriorTransformer and its learned prior."""
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from checkpoints import default_checkpoint, tokenizer_dir
from model import PriorTransformer


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    args = p.parse_args()

    path = args.checkpoint or default_checkpoint(args.runs_dir)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    tokenizer_path = tokenizer_dir(path.parent)
    if not (tokenizer_path / "tokenizer_config.json").is_file():
        tokenizer_path = cfg.get("output_dir", cfg.get("tokenizer", "gpt2"))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    device = choose_device()
    model = PriorTransformer(
        vocab_size=ckpt["vocab_size"], d_model=cfg["d_model"],
        n_blocks=cfg["n_blocks"], n_heads=cfg["n_heads"],
        max_seq_len=cfg["block_size"], max_prior_len=cfg["prior_len"],
        dropout=cfg.get("dropout", 0.0),
        attn_include_x=cfg.get("attn_include_x", True),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ids = tokenizer.encode(args.prompt, return_tensors="pt").to(device)
    for _ in range(args.max_new_tokens):
        context = ids[:, -cfg["block_size"]:]
        logits = model(context)[:, -1, :] / max(args.temperature, 1e-5)
        if args.top_k > 0:
            values, _ = torch.topk(logits, min(args.top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = -float("inf")
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        ids = torch.cat((ids, next_id), dim=1)
        if tokenizer.eos_token_id is not None and next_id.item() == tokenizer.eos_token_id:
            break
    print(tokenizer.decode(ids[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
