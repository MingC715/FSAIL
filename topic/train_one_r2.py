#!/usr/bin/env python3
"""Train one SAM-E, TSP or TOPIC session."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

if __package__:
    from .ces import cosine_similarities, mix_action_heads
    from .r2_model import RoutedMVTC_Sam, configure_trainability
    from .task_library import (
        add_task, check_next_task, check_policy_library, load_library, save_library, sha256,
    )
else:
    from ces import cosine_similarities, mix_action_heads
    from r2_model import RoutedMVTC_Sam, configure_trainability
    from task_library import (
        add_task, check_next_task, check_policy_library, load_library, save_library, sha256,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("sam_e", "tsp", "topic"), required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--shot", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--training-iterations", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-folder", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--exp-cfg-path", type=Path, required=True)
    parser.add_argument("--mvt-cfg-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--library-in", type=Path)
    parser.add_argument("--library-out", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--action-horizon", type=int, default=5)
    parser.add_argument(
        "--trainability",
        choices=(
            "sam_e_default",
            "prompt_only",
            "frozen",
            "lora",
            "unfreeze_last2",
        ),
        default="frozen",
    )
    parser.add_argument(
        "--prompt-init",
        choices=("random", "checkpoint"),
        default="random",
        help="Initialize a new prompt or continue training a prompt from the policy.",
    )
    parser.add_argument(
        "--ces-mode",
        choices=("paper_eq10", "no_relation"),
        default="paper_eq10",
    )
    parser.add_argument(
        "--ces-intervention",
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
    parser.add_argument("--refresh-replay", action="store_true")
    args = parser.parse_args()

    if args.shot <= 0 or args.training_iterations <= 0 or args.batch_size <= 0:
        parser.error("shot, training iterations, and batch size must be positive")
    if not args.task.isidentifier():
        parser.error("Expected an RLBench task name")
    if args.action_horizon <= 0:
        parser.error("action-horizon must be positive")
    limits = np.iinfo(np.uint32)
    if not limits.min <= args.seed <= limits.max:
        parser.error("--seed is outside the NumPy seed range")
    if not math.isfinite(args.learning_rate) or args.learning_rate < 0:
        parser.error("learning-rate must be finite and nonnegative")
    if args.num_workers < 0 or args.warmup_steps < 0:
        parser.error("num-workers/warmup-steps cannot be negative")
    if args.method in {"tsp", "topic"}:
        if args.library_in is None or args.library_out is None:
            parser.error("TSP/TOPIC require --library-in and --library-out")
        if args.trainability == "sam_e_default":
            parser.error("TSP/TOPIC trainability must be prompt_only, frozen, lora, or unfreeze_last2")
    if args.method == "sam_e" and (args.library_in or args.library_out):
        parser.error("Task libraries are only used by the TSP and TOPIC policies")
    if args.method == "sam_e" and args.trainability != "sam_e_default":
        parser.error("SAM-E baseline must use --trainability sam_e_default")
    if args.method == "sam_e" and args.prompt_init != "random":
        parser.error("--prompt-init is only valid for TSP/TOPIC")
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def checkpoint_state(path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"checkpoint is not a dictionary: {path}")
    state = checkpoint.get("model_state", checkpoint)
    if not isinstance(state, dict):
        raise ValueError(f"model state is not a dictionary: {path}")
    normalized = {}
    for key, value in state.items():
        normalized[key[7:] if key.startswith("module.") else key] = value
    return checkpoint, normalized


def load_training_state(model, state, *, initialize_prompt: bool) -> None:
    """A standard SAM-E base policy supplies every tensor except the new prompt."""
    if initialize_prompt:
        state = {**state, "mvt1.mutimodel_prompt": model.mvt1.mutimodel_prompt.detach()}
    model.load_state_dict(state, strict=True)


def atomic_torch_save(payload: object, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def json_safe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def main() -> None:
    args = parse_args()
    for path in (args.init_checkpoint, args.exp_cfg_path, args.mvt_cfg_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.data_folder.is_dir():
        raise FileNotFoundError(args.data_folder)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"refusing to use non-empty output directory: {args.output_dir}")
    if args.library_out is not None and args.library_out.exists():
        raise SystemExit(f"refusing to overwrite library: {args.library_out}")
    library = load_library(args.library_in) if args.library_in else None
    if library is not None:
        check_next_task(library, args.task)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.replay_root.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    import samE.config as exp_cfg_mod
    import samE.mvt.config as mvt_cfg_mod
    import samE.models.samE_agent as standard_agent_mod
    import samE.models.samE_agent_tu as prompt_agent_mod
    from samE.mvt.mvtc_sam import MVTC_Sam as StandardMVTC
    from samE.utils.get_dataset import get_dataset_sequence
    from samE.utils.peract_utils import CAMERAS, IMAGE_SIZE, SCENE_BOUNDS
    from samE.utils.rvt_utils import get_num_feat

    exp_cfg = exp_cfg_mod.get_cfg_defaults()
    exp_cfg.merge_from_file(str(args.exp_cfg_path))
    mvt_cfg = mvt_cfg_mod.get_cfg_defaults()
    mvt_cfg.merge_from_file(str(args.mvt_cfg_path))
    mvt_cfg.feat_dim = get_num_feat(exp_cfg.peract)
    mvt_cfg.freeze()

    source_checkpoint, source_state = checkpoint_state(args.init_checkpoint)
    source_epoch = source_checkpoint.get("epoch")
    source_digest = sha256(args.init_checkpoint)
    library_reference = (source_checkpoint.get("library") or {}).get("sha256")
    if library is not None:
        check_policy_library(
            library,
            policy_sha256=source_digest,
            expected_library_sha256=library_reference,
            library_sha256=sha256(args.library_in),
        )
    replay_dir = args.replay_root / f"{args.shot}shot"
    dataset, _ = get_dataset_sequence(
        [args.task],
        args.batch_size,
        None,
        str(replay_dir),
        None,
        str(args.data_folder),
        args.shot,
        None,
        args.refresh_replay,
        str(device),
        num_workers=args.num_workers,
        only_train=True,
        sample_distribution_mode="task_uniform",
        if_chunk=True,
        horizon=args.action_horizon,
    )

    if args.method == "sam_e":
        model = StandardMVTC(
            action_horizon=args.action_horizon,
            renderer_device=str(device),
            **mvt_cfg,
        ).to(device)
        agent_module = standard_agent_mod
        library = None
    else:
        model = RoutedMVTC_Sam(
            action_horizon=args.action_horizon,
            renderer_device=str(device),
            task_now=args.task,
            task_prompt={
                task: entry["ces_representation"].clone() for task, entry in library["tasks"].items()
            },
            **mvt_cfg,
        ).to(device)
        model.set_task_library(library)
        model.set_active_task(
            args.task,
            load_stored_prompt=False,
            load_stored_head=False,
        )
        model.reset_prompt_representation()
        agent_module = prompt_agent_mod

    initialize_prompt = (
        library is not None
        and args.prompt_init == "random"
        and not library_reference
        and "mvt1.mutimodel_prompt" not in source_state
    )
    load_training_state(model, source_state, initialize_prompt=initialize_prompt)
    del source_checkpoint, source_state

    if args.method == "sam_e":
        # SAM-E leaves the LoRA adapters trainable and freezes the original SAM weights.
        parameter_counts = {
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
    else:
        if args.prompt_init == "random":
            torch.nn.init.kaiming_normal_(model.mvt1.mutimodel_prompt, nonlinearity="relu")
        parameter_counts = configure_trainability(model, args.trainability)

    peract = dict(exp_cfg.peract)
    peract["lr"] = args.learning_rate * args.batch_size
    peract["warmup_steps"] = args.warmup_steps
    rvt = dict(exp_cfg.rvt)
    agent = agent_module.samEAgent(
        network=model,
        action_horizon=args.action_horizon,
        image_resolution=[IMAGE_SIZE, IMAGE_SIZE],
        add_lang=mvt_cfg.add_lang,
        scene_bounds=SCENE_BOUNDS,
        cameras=CAMERAS,
        log_dir=str(args.output_dir / "images"),
        cos_dec_max_step=args.training_iterations,
        **peract,
        **rvt,
    )
    agent.build(training=True, device=str(device))

    started = time.time()
    data_iterator = iter(dataset)
    last_log: dict[str, Any] = {}
    model.train()
    for iteration in range(args.training_iterations):
        try:
            raw_batch = next(data_iterator)
        except StopIteration:
            data_iterator = iter(dataset)
            raw_batch = next(data_iterator)
        batch = {
            key: value.to(device) for key, value in raw_batch.items() if isinstance(value, torch.Tensor)
        }
        batch["tasks"] = raw_batch["tasks"]
        batch["lang_goal"] = raw_batch["lang_goal"]
        result = agent.update(
            step=iteration,
            replay_sample=batch,
            backprop=True,
            reset_log=(iteration == 0),
            eval_log=False,
        )
        if isinstance(result, tuple):
            result = result[0]
        last_log = result
        if iteration % 100 == 0 or iteration + 1 == args.training_iterations:
            print(
                json.dumps(
                    {"iteration": iteration, "log": json_safe(result)},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )

    wall_time = time.time() - started
    raw_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    representation = None
    learned_prompt = None
    if args.method in {"tsp", "topic"}:
        representation = model.prompt_representation()
        learned_prompt = model.mvt1.mutimodel_prompt.detach().cpu().clone()
    raw_path = args.output_dir / "checkpoint_raw.pth"
    raw_payload = {
        "schema_version": 1,
        "implementation_version": getattr(model, "implementation_version", "sam-e"),
        "method": args.method,
        "task": args.task,
        "shot": args.shot,
        "seed": args.seed,
        "epoch": args.training_iterations,
        "model_state": raw_state,
        "optimizer_state": agent._optimizer.state_dict(),
        "lr_sched_state": agent._lr_sched.state_dict(),
        "source_checkpoint": str(args.init_checkpoint.resolve()),
        "prompt_representation": representation,
        "learned_prompt": learned_prompt,
    }
    atomic_torch_save(raw_payload, raw_path)

    ces_metadata = None
    final_state = raw_state
    if args.method in {"tsp", "topic"}:
        assert library is not None and args.library_out is not None
        assert representation is not None and learned_prompt is not None
        if args.method == "topic":
            previous_representations = {
                task: entry["ces_representation"] for task, entry in library["tasks"].items()
            }
            similarities = cosine_similarities(representation, previous_representations)
            final_state, ces_metadata = mix_action_heads(
                current_state=raw_state,
                base_state=library["base_action_head"],
                previous_states={
                    task: entry["raw_action_head"] for task, entry in library["tasks"].items()
                },
                similarities=similarities,
                lambda_relation=args.lambda_relation,
                lambda_base=args.lambda_base,
                top_k=None,
                mode=args.ces_mode,
                intervention=args.ces_intervention,
                intervention_seed=args.seed,
            )
        add_task(
            library,
            task=args.task,
            session=len(library["task_order"]),
            learned_prompt=learned_prompt,
            ces_representation=representation,
            raw_state=raw_state,
            source_checkpoint=raw_path,
            training_metadata={
                "method": args.method,
                "shot": args.shot,
                "seed": args.seed,
                "training_iterations": args.training_iterations,
                "trainability": args.trainability,
                "wall_time_seconds": wall_time,
            },
        )
        save_library(library, args.library_out)

    final_path = args.output_dir / "checkpoint_final.pth"
    final_payload = {
        **raw_payload,
        "model_state": final_state,
        "ces": ces_metadata,
        "library": (
            {
                "path": str(args.library_out.resolve()),
                "sha256": sha256(args.library_out),
            }
            if args.library_out is not None
            else None
        ),
    }
    atomic_torch_save(final_payload, final_path)

    metadata = {
        "schema_version": 1,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
        "parameter_counts": parameter_counts,
        "wall_time_seconds": wall_time,
        "last_training_log": json_safe(last_log),
        "source_checkpoint_epoch": source_epoch,
        "source_checkpoint_sha256": source_digest,
        "raw_checkpoint_sha256": sha256(raw_path),
        "final_checkpoint_sha256": sha256(final_path),
        "ces": ces_metadata,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
    }
    (args.output_dir / "training.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
