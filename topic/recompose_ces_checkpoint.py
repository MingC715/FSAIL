#!/usr/bin/env python3
"""Recompose a CES action head from a saved policy under alternative edge selections."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

if __package__:
    from .ces import cosine_similarities, mix_action_heads
    from .task_library import add_task, load_library, save_library, sha256
else:
    from ces import cosine_similarities, mix_action_heads
    from task_library import add_task, load_library, save_library, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-checkpoint", type=Path, required=True)
    parser.add_argument("--previous-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library-output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("paper_eq10", "no_relation"),
        default="paper_eq10",
    )
    parser.add_argument(
        "--intervention",
        choices=(
            "none",
            "drop_top_edge",
            "replace_top_with_bottom_edge",
            "shuffled_edges",
        ),
        default="none",
    )
    parser.add_argument("--lambda-relation", type=float, default=0.2)
    parser.add_argument("--lambda-base", type=float, default=0.8)
    parser.add_argument("--seed", type=int, help="Required for shuffled edges")
    args = parser.parse_args()
    if args.intervention == "shuffled_edges" and args.seed is None:
        parser.error("--seed is required for shuffled edges")
    if args.output.exists() or args.library_output.exists():
        raise SystemExit("refusing to overwrite output checkpoint/library")

    checkpoint = torch.load(args.raw_checkpoint, map_location="cpu")
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state"), dict):
        raise ValueError("raw checkpoint has no model_state")
    representation = checkpoint.get("prompt_representation")
    if not isinstance(representation, torch.Tensor):
        raise ValueError("raw checkpoint has no prompt_representation tensor")
    library = load_library(args.previous_library)
    similarities = cosine_similarities(
        representation,
        {task: entry["ces_representation"] for task, entry in library["tasks"].items()},
    )
    mixed, metadata = mix_action_heads(
        current_state=checkpoint["model_state"],
        base_state=library["base_action_head"],
        previous_states={task: entry["raw_action_head"] for task, entry in library["tasks"].items()},
        similarities=similarities,
        lambda_relation=args.lambda_relation,
        lambda_base=args.lambda_base,
        top_k=None,
        mode=args.mode,
        intervention=args.intervention,
        intervention_seed=args.seed,
    )
    task = checkpoint.get("task")
    learned_prompt = checkpoint.get("learned_prompt")
    if not isinstance(task, str) or not task:
        raise ValueError("raw checkpoint has no task name")
    if not isinstance(learned_prompt, torch.Tensor):
        raise ValueError("raw checkpoint has no learned_prompt tensor")
    add_task(
        library,
        task=task,
        session=len(library["task_order"]),
        learned_prompt=learned_prompt,
        ces_representation=representation,
        raw_state=checkpoint["model_state"],
        source_checkpoint=args.raw_checkpoint,
        training_metadata={
            "source": "posthoc_ces_intervention",
            "mode": args.mode,
            "intervention": args.intervention,
            "seed": args.seed,
        },
    )
    save_library(library, args.library_output)

    payload = {
        **checkpoint,
        "model_state": mixed,
        "ces": metadata,
        "posthoc_intervention": True,
        "previous_library": str(args.previous_library.resolve()),
        "raw_checkpoint": str(args.raw_checkpoint.resolve()),
        "library": {
            "path": str(args.library_output.resolve()),
            "sha256": sha256(args.library_output),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, args.output)
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    main()
