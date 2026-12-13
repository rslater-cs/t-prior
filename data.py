"""Download, tokenize, and batch text-only next-token examples."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from datasets.config import HF_DATASETS_CACHE
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


PREPROCESS_FIELDS = (
    "dataset_name", "dataset_config", "dataset_revision", "dataset_files",
    "train_split", "eval_split", "text_column", "tokenizer", "tokenizer_revision", "block_size",
)


def prepare_path(args):
    options = {key: getattr(args, key) for key in PREPROCESS_FIELDS}
    if args.dataset_data_dir is not None:
        options["dataset_data_dir"] = args.dataset_data_dir
    key = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()[:20]
    return Path(args.prepared_data_dir) / key


def load_tokenizer(args, saved_tokenizer=None):
    if saved_tokenizer is not None and (saved_tokenizer / "tokenizer_config.json").is_file():
        tokenizer = AutoTokenizer.from_pretrained(saved_tokenizer)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_source_dataset(args):
    source = Path(args.dataset_data_dir) if args.dataset_data_dir is not None else None
    if source is not None:
        source.mkdir(parents=True, exist_ok=True)
        if (source / "dataset_dict.json").is_file():
            if args.dataset_files is not None:
                raise ValueError("dataset.files is for raw files. The saved dataset already defines its splits")
            return load_from_disk(str(source))
        if (source / "state.json").is_file() and (source / "dataset_info.json").is_file():
            raise ValueError(f"Save train and eval splits together as a DatasetDict: {source}")
        if any(source.iterdir()):
            return load_dataset(str(source), name=args.dataset_config, data_files=args.dataset_files)

    dataset = load_dataset(args.dataset_name, name=args.dataset_config,
                           revision=args.dataset_revision, data_files=args.dataset_files)
    if source is not None:
        staging = Path(tempfile.mkdtemp(prefix=f".{source.name}-", dir=source.parent))
        try:
            saved_dataset = staging / "dataset"
            dataset.save_to_disk(str(saved_dataset))
            source.rmdir()
            saved_dataset.rename(source)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return dataset


def tokenize_dataset(args, tokenizer):
    raw = load_source_dataset(args)
    local_dir = Path(args.dataset_data_dir or args.dataset_name)
    cache = HF_DATASETS_CACHE / "transformer-prior" if (local_dir / "dataset_dict.json").is_file() else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    block_size = args.block_size
    column = args.text_column
    tokenizer_data = (tokenizer.backend_tokenizer.to_str() if tokenizer.is_fast
                      else json.dumps(tokenizer.get_vocab(), sort_keys=True))
    tokenization = hashlib.sha256(tokenizer_data.encode()).hexdigest()

    def tokenize_and_chunk(batch):
        out = {"input_ids": [], "labels": []}
        encoded = tokenizer(batch[column], add_special_tokens=False)["input_ids"]
        for ids in encoded:
            for start in range(0, len(ids) - block_size, block_size):
                x = ids[start:start + block_size]
                y = ids[start + 1:start + block_size + 1]
                out["input_ids"].append(x)
                out["labels"].append(y)
        return out

    result = DatasetDict()
    for name, split in (("train", args.train_split), ("eval", args.eval_split)):
        if split not in raw or args.text_column not in raw[split].column_names:
            raise ValueError(f"Expected column {args.text_column!r} in dataset split {split!r}")
        source = raw[split]
        fingerprint = hashlib.sha256(
            repr((source._fingerprint, column, block_size, tokenization)).encode()
        ).hexdigest()
        result[name] = source.map(
            tokenize_and_chunk, batched=True, remove_columns=source.column_names,
            desc=f"Tokenizing {split}", new_fingerprint=fingerprint,
            cache_file_name=str(cache / f"{fingerprint}.arrow") if cache is not None else None,
        )
        if not len(result[name]):
            raise ValueError(f"Split {split!r} has no chunks of {block_size} tokens plus a target")
    return result


def prepare_data(args):
    path = prepare_path(args) if args.prepared_data_dir else None
    if path is None:
        tokenize_dataset(args, load_tokenizer(args))
        print("Prepared dataset in the Hugging Face cache", flush=True)
        return
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".preparing-", dir=path.parent))
        try:
            tokenizer = load_tokenizer(args)
            tokenize_dataset(args, tokenizer).save_to_disk(str(temporary / "dataset"))
            tokenizer.save_pretrained(temporary / "tokenizer")
            try:
                temporary.rename(path)
            except OSError:
                if not path.is_dir():
                    raise
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
    print(f"Prepared dataset and tokenizer at {path}", flush=True)


def training_data(args, run_dir):
    if args.prepared_data_dir:
        path = prepare_path(args)
        if not path.is_dir():
            prepare_data(args)
        tokenizer = load_tokenizer(args, path / "tokenizer")
        data = load_from_disk(str(path / "dataset"))
    else:
        tokenizer = load_tokenizer(args, run_dir)
        data = tokenize_dataset(args, tokenizer)

    for split, limit in (("train", args.max_train_samples), ("eval", args.max_eval_samples)):
        if limit is not None:
            data[split] = data[split].select(range(min(limit, len(data[split]))))
    return data, tokenizer


def collate(rows):
    return {key: torch.tensor([row[key] for row in rows], dtype=torch.long)
            for key in ("input_ids", "labels")}


def training_batches(dataset, args, epoch, first_batch, device):
    generator = torch.Generator().manual_seed((args.seed + epoch) % (2**64))
    order = torch.randperm(len(dataset), generator=generator).tolist()
    batches = (order[start:start + args.batch_size]
               for start in range(first_batch * args.batch_size, len(order), args.batch_size))
    return DataLoader(dataset, batch_sampler=batches, generator=generator,
                      num_workers=args.num_workers, collate_fn=collate, pin_memory=device.type == "cuda")


def eval_batches(dataset, args, device):
    return DataLoader(dataset, batch_size=args.batch_size, generator=torch.Generator(),
                      num_workers=args.num_workers, collate_fn=collate, pin_memory=device.type == "cuda")
