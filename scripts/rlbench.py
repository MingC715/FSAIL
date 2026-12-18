"""Train a base library, run the incremental stream, or evaluate its saved sessions."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from topic.task_library import RLBENCH as PROTOCOL, check_rlbench_tasks, load_library, sha256

TOPIC = ROOT / "topic"


def invoke(script, args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(TOPIC), env.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, str(TOPIC / script)] + [str(x) for x in args], env=env, check=True)


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def new_dir(path):
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"Choose an empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def settings(args, *, standard=False):
    return [
        "--seed",
        args.seed,
        "--device",
        "cuda:0",
        "--action-horizon",
        5,
        "--trainability",
        "sam_e_default" if standard else "frozen",
        "--num-workers",
        args.workers,
        "--replay-root",
        args.replay.resolve(),
        "--exp-cfg-path",
        args.config.resolve() / "exp_cfg.yaml",
        "--mvt-cfg-path",
        args.config.resolve() / "mvt_cfg.yaml",
    ]


def base_variant(checkpoint):
    import torch

    payload = torch.load(checkpoint, map_location="cpu")
    weights = payload.get("model_state", payload)
    keys = ("mvt1.mutimodel_prompt", "module.mvt1.mutimodel_prompt")
    return "prompt" if any(k in weights for k in keys) else "standard"


def check_session(path, base_digest, order, session):
    library = load_library(Path(path))
    if library["base_checkpoint"]["sha256"] != base_digest:
        raise ValueError(f"S{session} task library was built from a different base policy")
    check_rlbench_tasks(library["task_order"], order=order, session=session)


def base_library(args):
    out = args.output.resolve()
    new_dir(out)
    base = args.base_checkpoint.resolve()
    variant = base_variant(base)
    empty = out / "empty.pth"
    invoke("create_empty_library.py", ["--base-checkpoint", base, "--output", empty])
    common = settings(args) + [
        "--method",
        "tsp",
        "--shot",
        args.base_demos,
        "--data-folder",
        args.data.resolve(),
        "--library-in",
        empty,
        "--batch-size",
        1,
        "--warmup-steps",
        0,
    ]
    merge = ["--base-checkpoint", base, "--output", out / "base_task_library.pth"]
    for task in PROTOCOL["base_tasks"]:
        task_dir = out / task
        task_lib = task_dir / "task_library.pth"
        invoke(
            "train_one_r2.py",
            common
            + [
                "--task",
                task,
                "--init-checkpoint",
                base,
                "--prompt-init",
                "random" if variant == "standard" else "checkpoint",
                "--learning-rate",
                0.001,
                "--training-iterations",
                args.learn_steps,
                "--output-dir",
                task_dir / "model",
                "--library-out",
                task_lib,
            ],
        )
        merge.extend(["--task-library", f"{task}={task_lib}"])
    invoke("merge_single_task_libraries.py", merge)
    check_session(out / "base_task_library.pth", sha256(base), None, 0)


def train(args):
    out = args.output.resolve()
    base = args.base_checkpoint.resolve()
    standard = args.method == "sam_e"
    variant = base_variant(base)
    if standard and variant != "standard":
        raise ValueError("SAM-E requires a standard Base10 policy")
    library = args.base_library.resolve() if args.base_library else None
    if not standard:
        base_digest = sha256(base)
        check_session(library, base_digest, args.order, 0)
    new_dir(out)
    checkpoint = base
    schedule = {
        "base_variant": variant,
        "order": args.order,
        "method": args.method,
        "steps_per_increment": args.steps,
        "shot": args.shot,
        "training_seed": args.seed,
        "sessions": [{"task": None, "checkpoint": str(base), "library": str(library) if library else None}],
    }
    common = settings(args, standard=standard) + [
        "--method",
        args.method,
        "--shot",
        args.shot,
        "--batch-size",
        args.batch_size,
        "--warmup-steps",
        args.warmup_steps,
        "--learning-rate",
        0.0001,
        "--training-iterations",
        args.steps,
    ]
    if args.method == "topic":
        common += [
            "--ces-mode", "paper_eq10",
            "--lambda-relation", PROTOCOL["lambda_relation"],
            "--lambda-base", PROTOCOL["lambda_base"],
        ]
    for index, task in enumerate(PROTOCOL["task_orders"][args.order], 1):
        data = (
            args.extension_data
            if index > len(PROTOCOL["incremental_tasks"]) and args.extension_data
            else args.data
        )
        directory = out / f"S{index}-{task}"
        next_lib = None if standard else directory / "task_library.pth"
        task_files = [] if standard else ["--library-in", library, "--library-out", next_lib]
        invoke(
            "train_one_r2.py",
            common
            + [
                "--task",
                task,
                "--data-folder",
                data.resolve(),
                "--init-checkpoint",
                checkpoint,
                *task_files,
                "--output-dir",
                directory / "model",
            ],
        )
        checkpoint = directory / "model/checkpoint_final.pth"
        library = next_lib
        if not standard:
            check_session(library, base_digest, args.order, index)
        schedule["sessions"].append(
            {"task": task, "checkpoint": str(checkpoint), "library": str(library) if library else None}
        )
        save(out / "stream.json", schedule)


def evaluate(args):
    stream = json.loads(args.stream.read_text())
    method = stream.get("method", "topic")
    if method not in ("sam_e", "topic", "tsp"):
        raise ValueError(f"Unknown stream method: {method}")
    sessions = stream["sessions"]
    variant = stream.get("base_variant", "prompt")
    if variant not in ("standard", "prompt"):
        raise ValueError(f"Unknown base variant: {variant}")
    if method == "sam_e" and variant != "standard":
        raise ValueError("SAM-E evaluation requires a standard base policy")
    order = stream.get("order", "A")
    if order not in PROTOCOL["task_orders"]:
        raise ValueError(f"Unknown RLBench order: {order}")
    if [s["task"] for s in sessions] != [None] + PROTOCOL["task_orders"][order]:
        raise ValueError("Stream must contain S0 and every saved session in the selected order")
    required_files = ("checkpoint",) if method == "sam_e" else ("checkpoint", "library")
    for row in sessions:
        for key in required_files:
            if not row.get(key) or not Path(row[key]).is_file():
                raise FileNotFoundError(f"Missing {key} for {row['task'] or 'Base10'}")
    if method != "sam_e":
        base_digest = sha256(Path(sessions[0]["checkpoint"]))
        for index, row in enumerate(sessions):
            check_session(row["library"], base_digest, order, index)
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Evaluation seeds must be unique")
    out = args.output.resolve()
    new_dir(out)
    for seed in args.seeds:
        matrix = {"base_tasks": PROTOCOL["base_tasks"], "sessions": []}
        seen = PROTOCOL["base_tasks"].copy()
        for index, s in enumerate(sessions):
            if index:
                seen.append(s["task"])
            rates = {}
            for task in seen:
                directory = out / f"seed-{seed}" / f"S{index}" / task
                dataset = args.base_test if task in PROTOCOL["base_tasks"] else args.incremental_test
                if (
                    task not in PROTOCOL["incremental_tasks"] + PROTOCOL["base_tasks"]
                    and args.extension_test
                ):
                    dataset = args.extension_test
                result = directory / "result.json"
                if method == "sam_e" or (index == 0 and variant == "standard"):
                    policy = ["--variant", "standard"]
                else:
                    policy = [
                        "--variant", "r2",
                        "--method", method,
                        "--task-library", s["library"],
                    ]
                invoke(
                    "eval_r2.py",
                    [
                        *policy,
                        "--model-path",
                        s["checkpoint"],
                        "--exp-cfg-path",
                        args.config / "exp_cfg.yaml",
                        "--mvt-cfg-path",
                        args.config / "mvt_cfg.yaml",
                        "--tasks",
                        task,
                        "--eval-datafolder",
                        dataset,
                        "--eval-episodes",
                        args.episodes,
                        "--seed",
                        seed,
                        "--log-dir",
                        directory / "logs",
                        "--output-json",
                        result,
                    ],
                )
                rates[task] = json.loads(result.read_text())["success"][task]
            matrix["sessions"].append({"session": index, "learned_task": s["task"], "success": rates})
        sd = out / f"seed-{seed}"
        save(sd / "matrix.json", matrix)
        invoke("summarize_continual.py", [sd / "matrix.json", "--output-json", sd / "summary.json"])
    reports = [json.loads((out / f"seed-{s}" / "summary.json").read_text()) for s in args.seeds]

    def stats(values):
        return {
            "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            "population_sd": statistics.pstdev(values) if len(values) > 1 else None,
        }

    save(
        out / "summary.json",
        {
            "seeds": args.seeds,
            "episodes_per_task": args.episodes,
            "method": method,
            "action_head_mode": "task" if method == "tsp" else "session",
            "base_variant": variant,
            "routing_key": None if method == "sam_e" else "prompt",
            "task_order": order,
            "sessions": [
                stats([r["session_average_success"][i] for r in reports]) for i in range(len(sessions))
            ],
            "average_success": stats([r["average_success_over_sessions"] for r in reports]),
            "signed_nbt": stats([r["negative_backward_transfer"] for r in reports]),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, func in [("base-library", base_library), ("train", train), ("evaluate", evaluate)]:
        p = modes.add_parser(name)
        p.set_defaults(run=func)
        p.add_argument(
            "--config", type=Path, required=True, help="Directory with the experiment and MVT YAML files"
        )
        p.add_argument("--output", type=Path, required=True)
        if name == "evaluate":
            p.add_argument("--stream", type=Path, required=True)
            p.add_argument("--base-test", type=Path, required=True)
            p.add_argument("--incremental-test", type=Path, required=True)
            p.add_argument(
                "--extension-test",
                type=Path,
                help="Test split for the five additional tasks if stored separately",
            )
            p.add_argument(
                "--episodes",
                type=int,
                default=PROTOCOL["test_episodes_per_task"],
                help="Number of held-out episodes per task",
            )
            p.add_argument("--seeds", type=int, nargs="+", required=True)
        else:
            p.add_argument("--base-checkpoint", type=Path, required=True)
            p.add_argument("--data", type=Path, required=True, help="Parent of train/ for this stage")
            p.add_argument("--replay", type=Path, required=True)
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--workers", type=int, default=2)
        if name == "base-library":
            p.add_argument("--base-demos", type=int, default=100)
            p.add_argument("--learn-steps", type=int, default=400)
        if name == "train":
            p.add_argument("--order", choices=list(PROTOCOL["task_orders"]), default="A")
            p.add_argument(
                "--extension-data",
                type=Path,
                help="Parent of train/ for the five extension tasks if stored separately",
            )
            p.add_argument("--base-library", type=Path, help="Base10 task library for TOPIC or TSP")
            p.add_argument("--method", choices=["sam_e", "topic", "tsp"], default="topic")
            p.add_argument("--shot", choices=[1, 5], type=int, required=True)
            p.add_argument(
                "--steps", type=int, required=True, help="Optimizer steps per incremental session"
            )
            p.add_argument("--batch-size", type=int, default=3)
            p.add_argument("--warmup-steps", type=int, default=2000)
    args = parser.parse_args()
    if args.run is train:
        if args.method == "sam_e" and args.base_library is not None:
            parser.error("Omit --base-library for SAM-E")
        if args.method != "sam_e" and args.base_library is None:
            parser.error("--base-library is required for TOPIC and TSP")
    args.run(args)


if __name__ == "__main__":
    main()
