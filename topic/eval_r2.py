#!/usr/bin/env python3
"""Evaluate a SAM-E or TOPIC policy on RLBench tasks."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import statistics
import time
from pathlib import Path


VALID_CAMERAS = ("front", "left_shoulder", "right_shoulder", "wrist")


def latency_summary(samples_ms: list[float]) -> dict[str, float | int]:
    """Summarize per-call latencies in milliseconds."""
    if not samples_ms:
        raise ValueError("latency summary requires at least one sample")
    ordered = sorted(float(value) for value in samples_ms)
    if not all(math.isfinite(value) and value >= 0.0 for value in ordered):
        raise ValueError("latency samples must be finite and non-negative")
    if len(ordered) == 1:
        q25 = q75 = ordered[0]
    else:
        q25, _, q75 = statistics.quantiles(ordered, n=4, method="inclusive")
    p95_index = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return {
        "samples": len(ordered),
        "mean_ms": statistics.fmean(ordered),
        "median_ms": statistics.median(ordered),
        "q25_ms": q25,
        "q75_ms": q75,
        "iqr_ms": q75 - q25,
        "p95_ms": ordered[p95_index],
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_r2_method(requested: str | None, saved: str | None) -> str:
    if saved is None or saved == "sam_e":
        return requested or "topic"
    if requested is not None and requested != saved:
        raise ValueError(f"Requested {requested} evaluation for a {saved} checkpoint")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("standard", "prompt", "r2"), required=True)
    parser.add_argument(
        "--method",
        choices=("topic", "tsp"),
        help="R2 inference method. Defaults to the checkpoint method or TOPIC for a base policy.",
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--exp-cfg-path", type=Path, required=True)
    parser.add_argument("--mvt-cfg-path", type=Path, required=True)
    parser.add_argument("--eval-datafolder", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--eval-episodes", type=int, default=25)
    parser.add_argument("--episode-length", type=int, default=25)
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--cameras",
        nargs="+",
        choices=VALID_CAMERAS,
        default=list(VALID_CAMERAS),
        help="RLBench camera views passed to the policy.",
    )
    parser.add_argument(
        "--measure-act-latency",
        action="store_true",
        help="Measure synchronized agent.act latency after the warmup calls.",
    )
    parser.add_argument("--timing-warmup-calls", type=int, default=5)
    parser.add_argument(
        "--scaling-counts",
        nargs="+",
        type=int,
        default=[],
        help=(
            "Measure routing and combined policy latency at these synthetic library sizes. Requires R2 active_task mode."
        ),
    )
    parser.add_argument(
        "--routing-mode",
        choices=("task_free", "active_task"),
        default="task_free",
        help=(
            "For R2, task_free retrieves the task from the observation and instruction. active_task uses the supplied task."
        ),
    )
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--task-library", type=Path)
    parser.add_argument(
        "--seed", type=int, required=True, help="Evaluation RNG seed. Episode indices remain fixed."
    )
    args = parser.parse_args()

    if args.start_episode < 0 or args.device < 0:
        parser.error("--start-episode and --device must be nonnegative")

    import random
    import numpy as np
    import torch

    limits = np.iinfo(np.uint32)
    if not limits.min <= args.seed <= limits.max:
        parser.error("--seed is outside the NumPy seed range")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if "all" in args.tasks:
        parser.error("Pass task names explicitly with --tasks.")
    if len(args.tasks) != len(set(args.tasks)):
        parser.error("tasks must not contain duplicates")
    if args.eval_episodes <= 0 or args.episode_length <= 0:
        parser.error("episode counts and lengths must be positive")
    if len(args.cameras) != len(set(args.cameras)):
        parser.error("cameras must not contain duplicates")
    if args.timing_warmup_calls < 0:
        parser.error("--timing-warmup-calls must be non-negative")
    if any(count <= 0 for count in args.scaling_counts):
        parser.error("--scaling-counts must be positive")
    if len(args.scaling_counts) != len(set(args.scaling_counts)):
        parser.error("--scaling-counts must not contain duplicates")
    if args.scaling_counts and not args.measure_act_latency:
        parser.error("--scaling-counts requires --measure-act-latency")
    if args.scaling_counts and (args.variant != "r2" or args.routing_mode != "active_task"):
        parser.error("--scaling-counts requires --variant r2 --routing-mode active_task")
    for path in (args.model_path, args.exp_cfg_path, args.mvt_cfg_path):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    if not args.eval_datafolder.is_dir():
        parser.error(f"evaluation data folder not found: {args.eval_datafolder}")
    if args.output_json.exists():
        raise SystemExit(f"refusing to overwrite result: {args.output_json}")
    if args.variant == "r2" and (args.task_library is None or not args.task_library.is_file()):
        parser.error("--variant r2 requires an existing --task-library")
    if args.variant == "r2" and len(args.tasks) != 1:
        parser.error("R2 evaluation requires exactly one task per invocation.")
    if args.variant != "r2" and args.method is not None:
        parser.error("--method is valid only with --variant r2")
    if args.variant != "r2" and args.task_library is not None:
        parser.error("--task-library is valid only with --variant r2")

    library_digest = None
    if args.variant == "r2":
        if __package__:
            from .task_library import RLBENCH, check_policy_library, check_rlbench_tasks, load_library
        else:
            from task_library import RLBENCH, check_policy_library, check_rlbench_tasks, load_library

        library = load_library(args.task_library)
        if not library["task_order"]:
            raise ValueError("R2 evaluation requires a nonempty task library.")
        if args.routing_mode == "task_free" and (
            args.tasks[0] in RLBENCH["base_tasks"]
            or any(args.tasks[0] in seq for seq in RLBENCH["task_orders"].values())
        ):
            check_rlbench_tasks(library["task_order"])
            if args.tasks[0] not in library["tasks"]:
                raise ValueError("The evaluation task is absent from the session library")
        library_digest = sha256(args.task_library)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    module_name = "samE.eval" if args.variant == "standard" else "samE.eval_prompt"
    evaluator = importlib.import_module(module_name)
    # Both load_agent() and eval() read the module-level camera list.
    evaluator.CAMERAS = list(args.cameras)
    loader_options = {}
    if args.variant == "r2":
        if __package__:
            from .r2_model import RoutedMVTC_Sam
        else:
            from r2_model import RoutedMVTC_Sam

        def r2_network(checkpoint, **options):
            method = resolve_r2_method(args.method, checkpoint.get("method"))
            return RoutedMVTC_Sam(method=method, **options)

        loader_options["network_factory"] = r2_network

    started = time.time()
    agent = evaluator.load_agent(
        model_path=str(args.model_path),
        exp_cfg_path=str(args.exp_cfg_path),
        mvt_cfg_path=str(args.mvt_cfg_path),
        eval_log_dir=str(args.log_dir),
        device=args.device,
        use_input_place_with_mean=True,
        **loader_options,
    )
    model_digest = sha256(args.model_path)
    if args.variant == "r2":
        network = agent._network.module if hasattr(agent._network, "module") else agent._network
        if not isinstance(network, RoutedMVTC_Sam):
            raise RuntimeError(f"unexpected R2 network type: {type(network)}")
        check_policy_library(
            library,
            policy_sha256=model_digest,
            expected_library_sha256=agent.library_sha256,
            library_sha256=library_digest,
        )
        network.set_task_library(library)
        network.set_active_task(args.tasks[0] if args.routing_mode == "active_task" else None)
        network.reset_route_statistics()

    timing = None
    if args.measure_act_latency:
        import torch
        import torch.nn.functional as F

        device = torch.device(f"cuda:{args.device}")
        policy_samples_ms: list[float] = []
        route_samples_ms = {count: [] for count in args.scaling_counts}
        combined_samples_ms = {count: [] for count in args.scaling_counts}
        synthetic_query = None
        synthetic_prototypes = {}
        if args.scaling_counts:
            template = library["tasks"][library["task_order"][0]]
            prototype_dim = int(template["ces_representation"].numel())
            generator = torch.Generator(device="cpu").manual_seed(args.seed)
            synthetic_query = F.normalize(torch.randn(1, prototype_dim, generator=generator), dim=1).to(
                device
            )
            synthetic_prototypes = {
                count: F.normalize(torch.randn(count, prototype_dim, generator=generator), dim=1).to(
                    device
                )
                for count in args.scaling_counts
            }

        original_act = agent.act
        timing_calls = 0

        def timed_act(*act_args, **act_kwargs):
            nonlocal timing_calls
            timing_calls += 1
            current_routes = {}
            for count, prototypes in synthetic_prototypes.items():
                torch.cuda.synchronize(device)
                route_started = time.perf_counter_ns()
                selected = (synthetic_query @ prototypes.T).argmax(dim=1)
                torch.cuda.synchronize(device)
                # Include the device-to-host transfer in route selection latency.
                _ = int(selected.cpu()[0])
                current_routes[count] = (time.perf_counter_ns() - route_started) / 1e6

            torch.cuda.synchronize(device)
            policy_started = time.perf_counter_ns()
            result = original_act(*act_args, **act_kwargs)
            torch.cuda.synchronize(device)
            policy_ms = (time.perf_counter_ns() - policy_started) / 1e6
            if timing_calls > args.timing_warmup_calls:
                policy_samples_ms.append(policy_ms)
                for count, route_ms in current_routes.items():
                    route_samples_ms[count].append(route_ms)
                    combined_samples_ms[count].append(route_ms + policy_ms)
            return result

        agent.act = timed_act
    episodes = {task: [] for task in args.tasks}

    def record_episode(task, index, reward, length):
        if reward not in (0.0, 100.0):
            raise ValueError(f"Expected binary RLBench reward (0/100), received {reward}")
        episodes[task].append({"episode": index, "success": int(reward == 100.0), "length": length})

    raw_scores = evaluator.eval(
        agent=agent,
        tasks=list(args.tasks),
        eval_datafolder=str(args.eval_datafolder),
        start_episode=args.start_episode,
        eval_episodes=args.eval_episodes,
        episode_length=args.episode_length,
        replay_ground_truth=False,
        device=args.device,
        headless=True,
        logging=True,
        log_dir=str(args.log_dir),
        verbose=True,
        save_video=False,
        record_enabled=False,
        on_episode=record_episode,
    )
    if len(raw_scores) != len(args.tasks):
        raise RuntimeError(f"evaluator returned {len(raw_scores)} scores for {len(args.tasks)} tasks")

    if args.measure_act_latency:
        if not policy_samples_ms:
            raise RuntimeError("no latency samples remained after --timing-warmup-calls")
        timing = {
            "schema_version": 1,
            "synchronization": "torch.cuda.synchronize before and after each operation",
            "policy_scope": (
                "agent.act: sensor preprocessing, language encoding, policy forward, and action decoding"
            ),
            "warmup_calls": args.timing_warmup_calls,
            "policy_forward": latency_summary(policy_samples_ms),
            "cached_matrix_routing": {
                str(count): latency_summary(route_samples_ms[count]) for count in args.scaling_counts
            },
            "policy_plus_cached_matrix_routing": {
                str(count): latency_summary(combined_samples_ms[count]) for count in args.scaling_counts
            },
            "routing_complexity": "O(Nd)",
            "combined_complexity_boundary": (
                "Per-step latency covers policy inference and routing. CES runs when adding a task."
            ),
        }

    success = {}
    raw_percent = {}
    for task, value in zip(args.tasks, raw_scores):
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 100.0:
            raise RuntimeError(f"invalid evaluator score for {task}: {value!r}")
        rows = episodes[task]
        expected = list(range(args.start_episode, args.start_episode + args.eval_episodes))
        if [row["episode"] for row in rows] != expected:
            raise RuntimeError(f"Incomplete episode coverage for {task}")
        measured = 100 * sum(row["success"] for row in rows) / len(rows)
        if not math.isclose(value, measured, abs_tol=1e-4):
            raise RuntimeError(
                f"Episode outcomes differ from evaluator summary: {task} {value} {measured}"
            )
        raw_percent[task] = value
        success[task] = value / 100.0

    routing = None
    if args.variant == "r2":
        routing = network.route_statistics()
        routing["implementation_version"] = network.implementation_version
        routing["mode"] = args.routing_mode
        routing["ground_truth_task"] = args.tasks[0]
        if args.routing_mode == "task_free":
            total_routes = int(routing["total"])
            routing["agreement"] = (
                int(routing["counts"].get(args.tasks[0], 0)) / total_routes if total_routes else None
            )
        else:
            routing["agreement"] = None
            routing["diagnostic_only"] = True

    payload = {
        "schema_version": 1,
        "variant": args.variant,
        "tasks": args.tasks,
        "success": success,
        "raw_success_percent": raw_percent,
        "seed": args.seed,
        "episodes": episodes,
        "eval_episodes": args.eval_episodes,
        "episode_length": args.episode_length,
        "start_episode": args.start_episode,
        "device": args.device,
        "cameras": list(args.cameras),
        "single_view_diagnostic": len(args.cameras) == 1,
        "inference_timing": timing,
        "wall_time_seconds": time.time() - started,
        "model": {
            "path": args.model_path.name,
            "bytes": args.model_path.stat().st_size,
            "sha256": model_digest,
        },
        "configs": {
            "experiment": {
                "path": args.exp_cfg_path.name,
                "sha256": sha256(args.exp_cfg_path),
            },
            "mvt": {
                "path": args.mvt_cfg_path.name,
                "sha256": sha256(args.mvt_cfg_path),
            },
        },
        "task_library": (
            {
                "path": args.task_library.name,
                "bytes": args.task_library.stat().st_size,
                "sha256": library_digest,
            }
            if args.task_library is not None
            else None
        ),
        "routing": routing,
        "task_id_free_routing": (
            routing if args.variant == "r2" and args.routing_mode == "task_free" else None
        ),
        "evaluation_protocol": {
            "method": network.method if args.variant == "r2" else args.variant,
            "action_head_mode": network.action_head_mode if args.variant == "r2" else None,
            "place_with_mean": bool(agent._place_with_mean),
            "routing_key": "prompt"
            if args.variant == "r2" and args.routing_mode == "task_free"
            else None,
            "routing_mode": (args.routing_mode if args.variant == "r2" else "not_applicable"),
            "plasticity_diagnostic_only": (args.variant == "r2" and args.routing_mode == "active_task"),
        },
        "runtime": {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(args.device),
        },
    }
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
