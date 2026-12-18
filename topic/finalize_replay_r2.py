#!/usr/bin/env python3
"""Atomically rebuild and validate SAM-E sequence-replay metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replay_files(task_dir: Path) -> list[Path]:
    indexed = []
    for path in task_dir.glob("*.replay"):
        try:
            index = int(path.stem)
        except ValueError as error:
            raise ValueError(f"non-numeric replay filename: {path}") from error
        indexed.append((index, path))
    indexed.sort()
    indices = [index for index, _ in indexed]
    if indices != list(range(len(indices))):
        raise ValueError(
            f"replay indices must be contiguous from zero in {task_dir}: "
            f"count={len(indices)}, first={indices[:3]}, last={indices[-3:]}"
        )
    return [path for _, path in indexed]


def build_info(files: list[Path]) -> np.ndarray:
    if len(files) < 2:
        raise ValueError(f"sequence replay needs at least two transitions: {files}")
    info = np.zeros((len(files), 2), dtype=np.int8)
    for index, path in enumerate(files):
        with path.open("rb") as stream:
            transition = pickle.load(stream)
        if not isinstance(transition, dict):
            raise ValueError(f"invalid transition payload: {path}")
        terminal = int(transition["terminal"])
        horizon = int(transition["horizon"])
        if terminal not in (0, 1) or not 0 <= horizon <= 127:
            raise ValueError(f"invalid terminal/horizon in {path}: {terminal}/{horizon}")
        info[index] = (terminal, horizon)
    return info


def atomic_save_info(info: np.ndarray, path: Path) -> tuple[bool, str | None]:
    backup = None
    changed = True
    if path.exists():
        try:
            existing = np.load(path, allow_pickle=False)
            changed = existing.shape != info.shape or not np.array_equal(existing, info)
        except (OSError, ValueError):
            changed = True
        if changed:
            old_sha = sha256(path)
            backup = path.with_name(f"replay_info.invalid-{old_sha[:12]}.npy")
            if not backup.exists():
                shutil.copy2(path, backup)
    if changed:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("wb") as stream:
                np.save(stream, info)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
    check = np.load(path, allow_pickle=False)
    if check.shape != info.shape or not np.array_equal(check, info):
        raise RuntimeError(f"metadata verification failed: {path}")
    return changed, str(backup.resolve()) if backup is not None else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--shot", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.shot <= 0 or len(args.tasks) != len(set(args.tasks)):
        parser.error("shot must be positive and tasks unique")
    if not all(task.isidentifier() for task in args.tasks):
        parser.error("Expected RLBench task names")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")

    replay_dir = args.replay_root / f"{args.shot}shot"
    records = []
    for task in args.tasks:
        task_dir = replay_dir / task
        if not task_dir.is_dir():
            raise FileNotFoundError(task_dir)
        files = replay_files(task_dir)
        info = build_info(files)
        info_path = task_dir / "replay_info.npy"
        changed, backup = atomic_save_info(info, info_path)
        records.append(
            {
                "task": task,
                "path": str(task_dir.resolve()),
                "transition_count": len(files),
                "terminal_count": int(info[:, 0].sum()),
                "max_horizon": int(info[:, 1].max()),
                "replay_bytes": sum(path.stat().st_size for path in files),
                "replay_info_sha256": sha256(info_path),
                "metadata_rebuilt": changed,
                "invalid_metadata_backup": backup,
            }
        )

    payload = {
        "schema_version": 2,
        "shot": args.shot,
        "seed": args.seed,
        "replay_root": str(args.replay_root.resolve()),
        "tasks": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, args.output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
