"""Configuration for transformer-prior loaded from YAML, environment variables, and CLI flags."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from urllib.parse import urlsplit

import yaml


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as file:
        values = yaml.safe_load(file)
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return values


CONFIG_SECTIONS = {
    "runtime": {"device": "device"},
    "project": {
        "run_name": "run_name", "output_dir": "runs_dir", "resume": "resume", "seed": "seed",
    },
    "dataset": {
        "name": "dataset_name", "config": "dataset_config", "revision": "dataset_revision",
        "data_dir": "dataset_data_dir", "files": "dataset_files", "train_split": "train_split",
        "eval_split": "eval_split", "text_column": "text_column",
        "max_train_samples": "max_train_samples", "max_eval_samples": "max_eval_samples",
    },
    "tokenizer": {"name": "tokenizer", "revision": "tokenizer_revision"},
    "cache": {"directory": "prepared_data_dir"},
    "model": {
        "block_size": "block_size", "prior_len": "prior_len", "d_model": "d_model",
        "n_blocks": "n_blocks", "n_heads": "n_heads", "dropout": "dropout",
        "attn_include_x": "attn_include_x",
    },
    "train": {
        "epochs": "epochs", "batch_size": "batch_size", "auto_batch_size": "auto_batch_size",
        "num_workers": "num_workers",
        "precision": "precision",
        "learning_rate": "lr", "prior_lr_multiplier": "prior_lr_multiplier",
        "weight_decay": "weight_decay", "eval_every": "eval_every", "eval_batches": "eval_batches",
    },
    "checkpoint": {"poll_minutes": "poll_minutes"},
}


def read_config(path):
    settings = {}
    for section, values in read_yaml(path).items():
        keys = CONFIG_SECTIONS.get(section)
        if keys is None or (section == "tokenizer" and not isinstance(values, dict)):
            entry = {section: values}
        else:
            if not isinstance(values, dict):
                raise ValueError(f"Config section {section!r} must be a mapping")
            unknown = values.keys() - keys.keys()
            if unknown:
                key = next(iter(unknown))
                raise ValueError(f"Unknown config key: {section}.{key}")
            entry = {keys[key]: value for key, value in values.items()}
        duplicates = entry.keys() & settings.keys()
        if duplicates:
            raise ValueError(f"Config settings specified twice: {', '.join(sorted(duplicates))}")
        settings.update(entry)
    return settings


def grouped_config(args):
    return {
        section: {key: getattr(args, attr) for key, attr in keys.items()}
        for section, keys in CONFIG_SECTIONS.items()
    }


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "default.yaml"
DEFAULTS = read_config(DEFAULT_CONFIG_PATH)
OPTIONAL_INTS = {"max_train_samples", "max_eval_samples", "eval_batches"}
OPTIONAL_STRINGS = {
    "run_name", "dataset_config", "dataset_revision", "tokenizer_revision",
    "dataset_data_dir", "prepared_data_dir",
}
FLOATS = {key for key, value in DEFAULTS.items() if type(value) is float} | {"poll_minutes"}
INTS = {key for key, value in DEFAULTS.items() if type(value) is int} - FLOATS
STRINGS = {key for key, value in DEFAULTS.items() if type(value) is str} | OPTIONAL_STRINGS


def resolve_paths(values, base):
    values = values.copy()

    def absolute(path):
        path = Path(path).expanduser()
        return str((base / path).resolve())

    for key in ("runs_dir", "dataset_data_dir", "prepared_data_dir"):
        if isinstance(values.get(key), str) and values[key].strip():
            values[key] = absolute(values[key])
    for key in ("tokenizer", "dataset_name"):
        path = values.get(key)
        if isinstance(path, str) and (path.startswith(("./", "../", "/", "~/"))
                                     or (base / path).exists()):
            values[key] = absolute(path)
    resume = values.get("resume")
    if isinstance(resume, str) and ("/" in resume or resume.startswith("~")):
        values["resume"] = absolute(resume)

    def data_path(path):
        if not isinstance(path, str):
            raise ValueError("dataset_files entries must be file paths, globs, or URLs")
        return path if urlsplit(path).scheme else absolute(path)

    if isinstance(values.get("dataset_files"), dict):
        values["dataset_files"] = {
            split: [data_path(path) for path in paths] if isinstance(paths, list) else data_path(paths)
            for split, paths in values["dataset_files"].items()
        }
    return values


def make_config(overrides, saved=None):
    unknown = overrides.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown config keys: {', '.join(map(str, unknown))}")
    config = resolve_paths(DEFAULTS, DEFAULT_CONFIG_PATH.parent) | (saved or {}) | overrides
    for key, value in config.items():
        if value is None and key in OPTIONAL_STRINGS | OPTIONAL_INTS | {"dataset_files"}:
            continue
        if key in INTS | OPTIONAL_INTS:
            minimum = 0 if key in {"num_workers", "prior_len"} else 1
            if type(value) is not int or (key != "seed" and value < minimum):
                raise ValueError(f"Invalid integer for {key}: {value!r}")
        elif key in FLOATS:
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")
        elif key in STRINGS and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a nonempty string")
    if type(config["attn_include_x"]) is not bool:
        raise ValueError("attn_include_x must be true or false")
    if type(config["auto_batch_size"]) is not bool:
        raise ValueError("auto_batch_size must be true or false")
    if config["dataset_files"] is not None and not isinstance(config["dataset_files"], dict):
        raise ValueError("dataset_files must map split names to paths, globs, or URLs")
    if not -(2**63) <= config["seed"] < 2**64:
        raise ValueError("seed is outside PyTorch's supported range")
    if config["dropout"] > 1 or config["d_model"] % config["n_heads"]:
        raise ValueError("dropout must be at most 1 and d_model must be divisible by n_heads")
    if config["precision"] not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be one of: fp32, fp16, bf16")
    name = config["run_name"]
    if name is not None and (name in {"auto", "none", ".", ".."} or "/" in name or "\x00" in name):
        raise ValueError("run_name must be a name, with no path separators or reserved resume values")
    return argparse.Namespace(**config)


def parse_config():
    parser = argparse.ArgumentParser(description="Train transformer-prior")
    parser.add_argument("--config", default=os.getenv("TPRIOR_CONFIG"), help="YAML settings file")
    parser.add_argument("--prepare", action="store_true", help="Download and preprocess the data")
    for key in DEFAULTS:
        flag = "--" + key.replace("_", "-")
        if key == "runs_dir":
            parser.add_argument(flag, "--output-dir", dest=key, default=argparse.SUPPRESS)
        else:
            value_type = int if key in INTS | OPTIONAL_INTS else float if key in FLOATS else str
            if key in {"attn_include_x", "auto_batch_size"}:
                value_type = lambda value: yaml.safe_load(value)
            if key == "dataset_files":
                value_type = yaml.safe_load
            parser.add_argument(flag, type=value_type, default=argparse.SUPPRESS)

    cli = vars(parser.parse_args())
    path = cli.pop("config")
    prepare = cli.pop("prepare")
    try:
        env = {}
        for key in DEFAULTS:
            if key == "prepared_data_dir":
                continue
            env_key = "TPRIOR_" + key.upper()
            if env_key in os.environ:
                value = os.environ[env_key]
                if value == "null" and key in OPTIONAL_STRINGS:
                    value = None
                env[key] = value if key in STRINGS else yaml.safe_load(value)
        if "RUN_NAME" in os.environ:
            env["run_name"] = os.environ["RUN_NAME"]
        overrides = resolve_paths(read_config(path), Path(path).resolve().parent) if path else {}
        overrides.update(resolve_paths(env | cli, Path.cwd()))
        return make_config(overrides), overrides, prepare
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
