#!/usr/bin/env python3
"""Measure TOPIC routing latency, CES latency and tensor storage as the task library grows."""

from __future__ import annotations

import argparse
import io
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

if __package__:
    from .ces import mix_action_heads
    from .task_library import load_library
else:
    from ces import mix_action_heads
    from task_library import load_library


def tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def serialized_bytes(value: Any) -> int:
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.tell()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latency_summary(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    p95_index = max(0, min(len(ordered) - 1, round(0.95 * len(ordered)) - 1))
    q25, _, q75 = statistics.quantiles(ordered, n=4, method="inclusive")
    return {
        "mean_ms": statistics.fmean(samples_ms),
        "median_ms": statistics.median(samples_ms),
        "q25_ms": q25,
        "q75_ms": q75,
        "iqr_ms": q75 - q25,
        "p95_ms": ordered[p95_index],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", nargs="+", type=int, default=[10, 20, 50, 100, 500])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if not args.counts or min(args.counts) <= 0:
        parser.error("counts must be positive")
    if args.warmup < 0 or args.repetitions <= 0:
        parser.error("invalid warmup/repetitions")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")

    library = load_library(args.library)
    if not library["task_order"]:
        raise SystemExit("task library needs at least one real task as a template")
    template = library["tasks"][library["task_order"][0]]
    device = torch.device(args.device)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    prototype_dim = int(template["ces_representation"].numel())
    query = F.normalize(torch.randn(1, prototype_dim, generator=generator), dim=1).to(device)

    fixed_tensor_bytes = tensor_bytes(library["base_action_head"])
    task_tensors = {
        key: template[key] for key in ("learned_prompt", "ces_representation", "raw_action_head")
    }
    per_task_tensor_bytes = tensor_bytes(task_tensors)
    fixed_serialized_bytes = serialized_bytes(
        {
            "schema_version": library["schema_version"],
            "implementation_version": library["implementation_version"],
            "base_action_head": library["base_action_head"],
        }
    )
    per_task_serialized_bytes = serialized_bytes(task_tensors)
    base_head = library["base_action_head"]
    current_head = template["raw_action_head"]

    rows = []
    for count in args.counts:
        prototypes = F.normalize(torch.randn(count, prototype_dim, generator=generator), dim=1).to(
            device
        )
        task_names = [f"synthetic_task_{index:04d}" for index in range(count)]
        similarities_cpu = {
            task: float(value)
            for task, value in zip(task_names, (query.cpu() @ prototypes.cpu().T).reshape(-1))
        }
        previous_heads = {task: current_head for task in task_names}

        route_samples = []
        ces_samples = []
        for iteration in range(args.warmup + args.repetitions):
            synchronize(device)
            started = time.perf_counter_ns()
            _ = (query @ prototypes.T).argmax(dim=1)
            synchronize(device)
            elapsed = (time.perf_counter_ns() - started) / 1e6
            if iteration >= args.warmup:
                route_samples.append(elapsed)

            started = time.perf_counter_ns()
            mix_action_heads(
                current_state=current_head,
                base_state=base_head,
                previous_states=previous_heads,
                similarities=similarities_cpu,
                top_k=None,
                mode="paper_eq10",
            )
            elapsed = (time.perf_counter_ns() - started) / 1e6
            if iteration >= args.warmup:
                ces_samples.append(elapsed)

        rows.append(
            {
                "stored_task_count": count,
                "routing": latency_summary(route_samples),
                "ces_update": latency_summary(ces_samples),
                "projected_tensor_bytes": fixed_tensor_bytes + count * per_task_tensor_bytes,
                "projected_checkpoint_bytes": fixed_serialized_bytes + count * per_task_serialized_bytes,
            }
        )

    payload = {
        "schema_version": 1,
        "library": str(args.library.resolve()),
        "device": str(device),
        "seed": args.seed,
        "warmup": args.warmup,
        "repetitions": args.repetitions,
        "prototype_dim": prototype_dim,
        "fixed_tensor_bytes": fixed_tensor_bytes,
        "per_task_tensor_bytes": per_task_tensor_bytes,
        "fixed_serialized_bytes": fixed_serialized_bytes,
        "per_task_serialized_bytes": per_task_serialized_bytes,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
