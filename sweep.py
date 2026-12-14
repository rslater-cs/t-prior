"""Run a Cartesian grid of training configurations sequentially."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import product
import os
from pathlib import Path
import re
import subprocess
import sys

from config import make_config, read_config, resolve_paths


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Other train.py options are forwarded unchanged. For example: "
            "sweep.py --config config/default.yaml --seed 10 11 12 "
            "--prior-len 0 16 64 1024 --epochs 3"
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--config", default=os.getenv("TPRIOR_CONFIG"),
                        help="Training YAML config to pass to train.py")
    parser.add_argument("--run-name", help="Base run name (defaults to the config name or 'sweep')")
    parser.add_argument("--runs-dir", "--output-dir", dest="runs_dir",
                        help="Base output directory from which to create the batch folder")
    parser.add_argument("--batch-dir", type=Path,
                        help="Exact batch folder to create (must not already exist)")
    parser.add_argument("--seed", nargs="+", type=int, help="Seed values for the grid")
    parser.add_argument("--prior-len", "--prior_len", dest="prior_len", nargs="+", type=int,
                        help="Prior lengths for the grid")
    parser.add_argument("--dry-run", action="store_true", help="Print runs without starting training")
    args, train_args = parser.parse_known_args()

    for option, values in (("--seed", args.seed), ("--prior-len", args.prior_len)):
        if values is not None and len(values) != len(set(values)):
            parser.error(f"{option} values must be unique")
    if args.prior_len is not None and any(value < 0 for value in args.prior_len):
        parser.error("--prior-len values cannot be negative")
    if args.config and not Path(args.config).is_file():
        parser.error(f"Config file not found: {args.config}")
    return args, train_args


def safe_run_name(value):
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return name or "sweep"


def get_batch_dir(args, base_name):
    overrides = {}
    if args.config:
        config_path = Path(args.config).expanduser().resolve()
        overrides.update(resolve_paths(read_config(config_path), config_path.parent))
    env_runs_dir = os.getenv("TPRIOR_RUNS_DIR")
    if env_runs_dir:
        overrides.update(resolve_paths({"runs_dir": env_runs_dir}, Path.cwd()))
    if args.runs_dir:
        overrides.update(resolve_paths({"runs_dir": args.runs_dir}, Path.cwd()))
    base_runs_dir = Path(make_config(overrides).runs_dir)
    if args.batch_dir:
        return args.batch_dir.expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return base_runs_dir / f"{base_name}_{stamp}"


def main():
    args, train_args = parse_args()
    configured_name = None
    if args.config:
        configured_name = read_config(args.config).get("run_name")
    base_name = safe_run_name(args.run_name or configured_name or "sweep")
    batch_dir = get_batch_dir(args, base_name)

    seeds = args.seed if args.seed is not None else [None]
    prior_lengths = args.prior_len if args.prior_len is not None else [None]
    combinations = list(product(seeds, prior_lengths))
    train_script = Path(__file__).with_name("train.py").resolve()

    print(f"Batch directory: {batch_dir}", flush=True)
    if not args.dry_run:
        batch_dir.mkdir(parents=True, exist_ok=False)

    for index, (seed, prior_len) in enumerate(combinations, start=1):
        tags = []
        if seed is not None:
            tags.append(f"s{seed}")
        if prior_len is not None:
            tags.append(f"p{prior_len}")
        run_name = safe_run_name(base_name + ("_" + "_".join(tags) if tags else f"_{index:03d}"))
        command = [sys.executable, str(train_script)]
        if args.config:
            command.extend(["--config", args.config])
        command.extend(train_args)
        if seed is not None:
            command.extend(["--seed", str(seed)])
        if prior_len is not None:
            command.extend(["--prior-len", str(prior_len)])
        # A grid cell must start a fresh run, regardless of resume settings in
        # the YAML config or environment.
        command.extend([
            "--run-name", run_name,
            "--resume", "none",
            "--runs-dir", str(batch_dir),
        ])

        print(f"[{index}/{len(combinations)}] run_name={run_name}", flush=True)
        print(" ".join(command), flush=True)
        if args.dry_run:
            continue
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            raise SystemExit(
                f"Training failed for {run_name} with exit code {completed.returncode}; "
                "remaining grid cells were not started."
            )


if __name__ == "__main__":
    main()
