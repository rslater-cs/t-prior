"""Run selection, locking, and atomic checkpoint files."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import torch
import yaml

from config import DEFAULTS, grouped_config, make_config, read_config


RUN_DIRECTORY = re.compile(r"\d{4}:\d{2}:\d{2}_\d{2}:\d{2}:\d{2}")
MUTABLE_ON_RESUME = {"runs_dir", "resume", "epochs", "poll_minutes", "device", "num_workers",
                     "prepared_data_dir", "batch_size", "auto_batch_size", "eval_every", "eval_batches"}


def run_folders(root):
    if not root.is_dir():
        return []
    return sorted((path for path in root.iterdir()
                   if path.is_dir() and RUN_DIRECTORY.fullmatch(path.name)), reverse=True)


def default_checkpoint(runs_dir="runs"):
    for run in run_folders(Path(runs_dir)):
        if (run / "best.pt").is_file():
            return run / "best.pt"
    return Path(runs_dir) / "tiny-stories" / "best.pt"


def tokenizer_dir(run):
    path = run / "tokenizer"
    return path if path.is_dir() else run


@contextmanager
def exclusive(path, *, wait=False):
    import fcntl

    with path.open("a") as lock:
        try:
            mode = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(lock, mode)
        except BlockingIOError as exc:
            raise ValueError(f"Run is already active: {path.parent}") from exc
        yield


def atomic_write(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temporary = Path(file.name)
        try:
            write(file)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_config(run, args):
    config_text = yaml.safe_dump(grouped_config(args), sort_keys=False)
    atomic_write(run / "config.yaml", lambda file: file.write(config_text.encode("utf-8")))


def save_checkpoint(run, kind, state):
    path = run / f"{kind}.pt"
    atomic_write(path, lambda file: torch.save(state, file))
    publish_recent(run, path)
    return path


def publish_recent(run, path):
    def copy(file):
        with path.open("rb") as source:
            shutil.copyfileobj(source, file)
    atomic_write(run / "recent.pt", copy)


def load_checkpoint(run):
    candidates = [run / f"{kind}.pt" for kind in ("recent", "poll", "best")]
    files = [path for path in candidates if path.is_file()]
    if not files:
        return None
    # Recover a newer best/poll file if training stopped before publishing recent.
    latest = max(files, key=lambda path: path.stat().st_mtime_ns)
    if latest.name != "recent.pt" and (run / "config.yaml").is_file():
        publish_recent(run, latest)
    return torch.load(latest, map_location="cpu", weights_only=True)


def run_names(root):
    names = {}
    for folder in root.iterdir():
        snapshot = folder / "config.yaml"
        if snapshot.is_file() and (name := read_config(snapshot).get("run_name")) is not None:
            names[name] = folder
    return names


def select_run(args, root, names):
    if args.resume == "auto":
        folders = (path for path in run_folders(root) if (path / "config.yaml").is_file())
        run = names.get(args.run_name) if args.run_name else next(folders, None)
        if run and (run / "completed").is_file():
            run = None
    elif args.resume == "none":
        run = None
    else:
        target = Path(args.resume)
        run = names.get(args.resume)
        if run is None:
            run = target if target.is_dir() else root / target
        if not run.is_dir():
            raise ValueError(f"Run folder or name not found: {args.resume}")

    return run


def available_run_name(name, names):
    """Return the next unused numbered name in an existing run-name family."""
    family = re.compile(rf"^{re.escape(name)}(?:_(\d+))?$")
    count = sum(family.fullmatch(existing) is not None for existing in names)
    candidate = f"{name}_{count + 1}"
    while candidate in names:
        count += 1
        candidate = f"{name}_{count + 1}"
    return candidate


def create_run(root):
    while True:
        now = datetime.now(timezone.utc)
        run = root / now.strftime("%Y:%m:%d_%H:%M:%S")
        try:
            run.mkdir()
            return run
        except FileExistsError:
            time.sleep(1 - now.microsecond / 1_000_000)


def resume_config(run, checkpoint, overrides):
    path = run / "config.yaml"
    if path.is_file():
        saved = make_config(read_config(path))
    elif checkpoint is not None:
        saved = make_config({key: value for key, value in checkpoint["config"].items() if key in DEFAULTS})
    else:
        raise ValueError(f"No run config or checkpoint in {run}")
    overrides = overrides.copy()
    if overrides.get("run_name") is None:
        overrides.pop("run_name", None)
    settings = make_config(overrides, vars(saved))
    changed = {key for key in DEFAULTS.keys() - MUTABLE_ON_RESUME
               if getattr(settings, key) != getattr(saved, key)}
    if changed:
        raise ValueError(f"Cannot change settings on resume: {', '.join(sorted(changed))}")
    return settings


@contextmanager
def open_run(args, overrides):
    root = Path(args.runs_dir)
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        with exclusive(root / ".runs.lock", wait=True):
            names = run_names(root)
            run = select_run(args, root, names)
            checkpoint = None
            if run is not None:
                locks.enter_context(exclusive(run / ".training.lock"))
                checkpoint = load_checkpoint(run)
                finished = checkpoint is not None and checkpoint.get("finished", False)
                if args.resume == "auto" and finished:
                    snapshot = read_config(run / "config.yaml")
                    finished = checkpoint["progress"]["epoch"] > snapshot["epochs"]
                if args.resume == "auto" and finished:
                    locks.close()
                    run, checkpoint = None, None
            if run is None:
                if args.run_name in names:
                    previous_name = args.run_name
                    args.run_name = available_run_name(previous_name, names)
                    logging.getLogger(__name__).warning(
                        "Run name %r already exists; using %r for the new run",
                        previous_name, args.run_name,
                    )
                run = create_run(root)
                locks.enter_context(exclusive(run / ".training.lock"))
                save_config(run, args)
            else:
                args = resume_config(run, checkpoint, overrides)
                named_run = names.get(args.run_name)
                if named_run is not None and named_run.resolve() != run.resolve():
                    raise ValueError(f"Run name {args.run_name!r} already exists in {named_run}")
                if checkpoint is not None and "progress" in checkpoint:
                    cursor = checkpoint["progress"]
                    if args.epochs < cursor["epoch"] - 1 + bool(cursor["batch"]):
                        raise ValueError("epochs cannot be earlier than the checkpoint's progress")
        yield run, args, checkpoint
