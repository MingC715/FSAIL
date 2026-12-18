#!/usr/bin/env python3
"""Build SAM-E replay buffers from demonstrations."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--shot", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-folder", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.shot <= 0 or args.batch_size <= 0 or args.action_horizon <= 0:
        parser.error("shot, batch size, and action horizon must be positive")
    if args.num_workers < 0:
        parser.error("num-workers cannot be negative")
    if len(args.tasks) != len(set(args.tasks)):
        parser.error("tasks must be unique")
    return args


def main() -> None:
    args = parse_args()
    if not args.data_folder.is_dir():
        raise FileNotFoundError(args.data_folder)
    args.replay_root.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    from samE.utils.get_dataset import get_dataset_sequence

    replay_dir = args.replay_root / f"{args.shot}shot"
    get_dataset_sequence(
        args.tasks,
        args.batch_size,
        None,
        str(replay_dir),
        None,
        str(args.data_folder),
        args.shot,
        None,
        args.refresh,
        str(device),
        num_workers=args.num_workers,
        only_train=True,
        sample_distribution_mode="task_uniform",
        if_chunk=True,
        horizon=args.action_horizon,
    )

    task_records = []
    for task in args.tasks:
        task_dir = replay_dir / task
        files = sorted(path for path in task_dir.rglob("*") if path.is_file())
        task_records.append(
            {
                "task": task,
                "path": str(task_dir.resolve()),
                "file_count": len(files),
                "bytes": sum(path.stat().st_size for path in files),
            }
        )
    manifest = {
        "schema_version": 1,
        "tasks": task_records,
        "shot": args.shot,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "action_horizon": args.action_horizon,
        "data_folder": str(args.data_folder.resolve()),
        "replay_root": str(args.replay_root.resolve()),
    }
    manifest_path = args.replay_root / f"manifest-{args.shot}shot-s{args.seed}.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
