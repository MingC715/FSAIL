#!/usr/bin/env python3
"""Merge independently learned task prompts and heads in session order."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

if __package__:
    from .task_library import add_task, load_library, new_library, save_library
else:
    from task_library import add_task, load_library, new_library, save_library


def task_library(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected TASK=LIBRARY")
    task, path = value.split("=", 1)
    if not task or not path:
        raise argparse.ArgumentTypeError("expected TASK=LIBRARY")
    return task, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--task-library",
        type=task_library,
        action="append",
        required=True,
        help="repeat in desired session order: TASK=ONE_TASK_LIBRARY",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")

    checkpoint = torch.load(args.base_checkpoint, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("base checkpoint must contain a dictionary")
    state = checkpoint.get("model_state", checkpoint)
    if not isinstance(state, dict):
        raise ValueError("base checkpoint model state must contain a dictionary")
    merged = new_library(
        implementation_version="topic-prompt-cosine",
        base_checkpoint=args.base_checkpoint,
        base_state=state,
    )

    for session, (task, path) in enumerate(args.task_library):
        source = load_library(path)
        if source["task_order"] != [task]:
            raise ValueError(f"expected one-task library for {task}, got {source['task_order']}")
        if source["base_checkpoint"]["sha256"] != merged["base_checkpoint"]["sha256"]:
            raise ValueError(f"base checkpoint mismatch for {task}")
        entry = source["tasks"][task]
        source_checkpoint = Path(entry["source_checkpoint"]["path"])
        add_task(
            merged,
            task=task,
            session=session,
            learned_prompt=entry["learned_prompt"],
            ces_representation=entry["ces_representation"],
            raw_state=entry["raw_action_head"],
            source_checkpoint=source_checkpoint,
            training_metadata=entry["training_metadata"],
        )

    save_library(merged, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
