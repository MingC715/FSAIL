#!/usr/bin/env python3
"""Create a validated empty R2 task library from a base checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

if __package__:
    from .task_library import new_library, save_library
else:
    from task_library import new_library, save_library


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.base_checkpoint.is_file():
        parser.error(f"base checkpoint not found: {args.base_checkpoint}")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")

    checkpoint = torch.load(args.base_checkpoint, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("base checkpoint must contain a dictionary")
    state = checkpoint.get("model_state", checkpoint)
    if not isinstance(state, dict):
        raise ValueError("base checkpoint model state must contain a dictionary")
    library = new_library(
        implementation_version="topic-prompt-cosine",
        base_checkpoint=args.base_checkpoint,
        base_state=state,
    )
    save_library(library, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
