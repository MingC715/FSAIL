"""Store learned prompt tokens, their refined representations and per-task action heads."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

if __package__:
    from .ces import DEFAULT_ACTION_HEAD_KEYS
else:
    from ces import DEFAULT_ACTION_HEAD_KEYS


SCHEMA_VERSION = 5
RLBENCH = json.loads((Path(__file__).resolve().parents[1] / "protocol/rlbench.json").read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_policy_library(library, *, policy_sha256, expected_library_sha256, library_sha256):
    if expected_library_sha256:
        if expected_library_sha256 != library_sha256:
            raise ValueError("Input checkpoint and task library belong to different sessions.")
    elif library["base_checkpoint"]["sha256"] != policy_sha256:
        raise ValueError("The task library was built with a different base policy.")


def check_rlbench_tasks(tasks, *, order=None, session=None):
    """Match the ordered Base10 tasks and the incremental prefix for a session."""
    base = RLBENCH["base_tasks"]
    orders = RLBENCH["task_orders"]
    if session is None:
        session = len(tasks) - len(base)
    if list(tasks[:len(base)]) != base:
        raise ValueError("Expected all Base10 tasks in protocol order. Use base_task_library.pth for S0.")
    if order is not None and order not in orders:
        raise ValueError(f"Unknown RLBench order: {order}")
    choices = [orders[order]] if order is not None else orders.values()
    if not any(
        0 <= session <= len(seq) and list(tasks) == base + seq[:session] for seq in choices
    ):
        raise ValueError(f"Task count or order does not match the RLBench protocol for S{session}")


def check_next_task(library, task):
    previous = library["task_order"]
    if task in library["tasks"]:
        raise ValueError(f"Task already in the input library: {task}")
    if task in RLBENCH["base_tasks"]:
        if previous:
            raise ValueError("Learn each base task separately from the empty library")
    elif any(task in seq for seq in RLBENCH["task_orders"].values()):
        check_rlbench_tasks([*previous, task])


def _state_tensor(state: Mapping[str, torch.Tensor], canonical: str) -> torch.Tensor:
    candidates = (canonical, f"module.{canonical}")
    matched = [key for key in candidates if key in state]
    if len(matched) != 1:
        raise KeyError(f"expected one tensor for {canonical!r}; found {matched}")
    value = state[matched[0]]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"state value for {matched[0]!r} is not a tensor")
    return value.detach().cpu().clone()


def extract_action_head(
    state: Mapping[str, torch.Tensor],
    action_head_keys: tuple[str, ...] = DEFAULT_ACTION_HEAD_KEYS,
) -> dict[str, torch.Tensor]:
    return {key: _state_tensor(state, key) for key in action_head_keys}


def new_library(
    *,
    implementation_version: str,
    base_checkpoint: Path,
    base_state: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    base_checkpoint = base_checkpoint.resolve()
    if not base_checkpoint.is_file():
        raise FileNotFoundError(base_checkpoint)
    return {
        "schema_version": SCHEMA_VERSION,
        "implementation_version": implementation_version,
        "created_unix": time.time(),
        "base_checkpoint": {
            "path": str(base_checkpoint),
            "bytes": base_checkpoint.stat().st_size,
            "sha256": sha256(base_checkpoint),
        },
        "base_action_head": extract_action_head(base_state),
        "task_order": [],
        "tasks": {},
    }


def add_task(
    library: dict[str, Any],
    *,
    task: str,
    session: int,
    learned_prompt: torch.Tensor,
    ces_representation: torch.Tensor,
    raw_state: Mapping[str, torch.Tensor],
    source_checkpoint: Path,
    training_metadata: Mapping[str, Any],
) -> None:
    validate_library(library)
    if not task or "/" in task:
        raise ValueError(f"invalid task name: {task!r}")
    if task in library["tasks"]:
        raise ValueError(f"task already exists: {task}")
    if session != len(library["task_order"]):
        raise ValueError(
            f"session must equal next task index {len(library['task_order'])}; got {session}"
        )
    source_checkpoint = source_checkpoint.resolve()
    if not source_checkpoint.is_file():
        raise FileNotFoundError(source_checkpoint)

    for label, tensor in (
        ("learned_prompt", learned_prompt),
        ("ces_representation", ces_representation),
    ):
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            raise ValueError(f"{label} must be a non-empty tensor")
        if not torch.isfinite(tensor.detach()).all():
            raise ValueError(f"{label} contains non-finite values")

    entry = {
        "session": session,
        "learned_prompt": learned_prompt.detach().cpu().clone(),
        "ces_representation": ces_representation.detach().cpu().reshape(-1).clone(),
        "raw_action_head": extract_action_head(raw_state),
        "source_checkpoint": {
            "path": str(source_checkpoint),
            "bytes": source_checkpoint.stat().st_size,
            "sha256": sha256(source_checkpoint),
        },
        "training_metadata": dict(training_metadata),
    }
    updated = dict(library)
    updated["task_order"] = [*library["task_order"], task]
    updated["tasks"] = {**library["tasks"], task: entry}
    validate_library(updated)
    library["task_order"].append(task)
    library["tasks"][task] = entry


def validate_library(library: Mapping[str, Any]) -> None:
    if library.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported task-library schema: {library.get('schema_version')}")
    if not isinstance(library.get("implementation_version"), str):
        raise ValueError("implementation_version is missing")
    base = library.get("base_checkpoint")
    if not isinstance(base, Mapping) or not isinstance(base.get("sha256"), str) or not base["sha256"]:
        raise ValueError("Missing base checkpoint hash")
    task_order = library.get("task_order")
    tasks = library.get("tasks")
    if not isinstance(task_order, list) or not isinstance(tasks, Mapping):
        raise ValueError("task_order/tasks have invalid types")
    if len(task_order) != len(set(task_order)) or set(task_order) != set(tasks):
        raise ValueError("task_order and tasks disagree")
    base_head = library.get("base_action_head")
    if not isinstance(base_head, Mapping):
        raise ValueError("base_action_head is missing")

    expected_shapes = {}
    for key in DEFAULT_ACTION_HEAD_KEYS:
        value = base_head.get(key)
        if not isinstance(value, torch.Tensor) or not value.numel() or not torch.isfinite(value).all():
            raise ValueError(f"Invalid base action-head tensor: {key}")
        expected_shapes[key] = value.shape

    prompt_shape = None
    for index, task in enumerate(task_order):
        entry = tasks[task]
        if not isinstance(entry, Mapping):
            raise ValueError(f"Invalid task entry: {task}")
        if entry.get("session") != index:
            raise ValueError(f"non-contiguous session for {task}")
        for label in ("learned_prompt", "ces_representation"):
            tensor = entry.get(label)
            if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
                raise ValueError(f"invalid {label} for {task}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"non-finite {label} for {task}")
        if entry["learned_prompt"].ndim != 2:
            raise ValueError(f"Expected a matrix of prompt tokens for {task}")
        if entry["ces_representation"].shape != entry["learned_prompt"].shape[-1:]:
            raise ValueError(f"CES representation shape mismatch for {task}")
        prompt_shape = prompt_shape or entry["learned_prompt"].shape
        if entry["learned_prompt"].shape != prompt_shape:
            raise ValueError(f"prompt shape mismatch for {task}")
        action_head = entry.get("raw_action_head")
        if not isinstance(action_head, Mapping):
            raise ValueError(f"Missing task action head for {task}")
        for key, shape in expected_shapes.items():
            tensor = action_head.get(key)
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != shape
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError(f"action-head mismatch for {task}/{key}")


def save_library(library: Mapping[str, Any], path: Path) -> None:
    validate_library(library)
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite task library: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(dict(library), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_library(path: Path) -> dict[str, Any]:
    library = torch.load(path, map_location="cpu")
    if not isinstance(library, dict):
        raise ValueError("task library must contain a dictionary")
    validate_library(library)
    return library


def route_queries(
    queries: torch.Tensor,
    library: Mapping[str, Any],
    *,
    already_validated: bool = False,
) -> tuple[list[str], torch.Tensor]:
    """Choose the most similar refined prompt for each input query."""
    if not already_validated:
        validate_library(library)
    if queries.ndim != 2 or not queries.shape[0] or not queries.shape[1]:
        raise ValueError(f"queries must have shape [batch, dim]; got {queries.shape}")
    task_order = list(library["task_order"])
    if not task_order:
        raise ValueError("cannot route with an empty task library")
    prototypes = torch.stack(
        [library["tasks"][task]["ces_representation"] for task in task_order],
        dim=0,
    ).to(device=queries.device, dtype=queries.dtype)
    if queries.shape[1] != prototypes.shape[1]:
        raise ValueError(
            f"query/prototype dimension mismatch: {queries.shape[1]} != {prototypes.shape[1]}"
        )
    similarities = F.normalize(queries, dim=1) @ F.normalize(prototypes, dim=1).T
    if not torch.isfinite(similarities).all():
        raise ValueError("Non-finite routing similarities")
    selected_indices = similarities.argmax(dim=1)
    selected_tasks = [task_order[int(index)] for index in selected_indices.cpu()]
    return selected_tasks, similarities
