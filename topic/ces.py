"""CES action-head mixing and edge ablations."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

import torch


DEFAULT_ACTION_HEAD_KEYS = (
    "mvt1.trans_decoder.conv2d.weight",
    "mvt1.trans_decoder.conv2d.bias",
    "mvt1.feat_fc.0.weight",
    "mvt1.feat_fc.0.bias",
    "mvt1.feat_fc.2.weight",
    "mvt1.feat_fc.2.bias",
    "mvt1.feat_fc.4.weight",
    "mvt1.feat_fc.4.bias",
)


def _resolve_key(state: Mapping[str, torch.Tensor], canonical: str) -> str:
    candidates = (canonical, f"module.{canonical}")
    matches = [candidate for candidate in candidates if candidate in state]
    if len(matches) != 1:
        raise KeyError(
            f"expected exactly one state key for {canonical!r}; found {matches}"
        )
    return matches[0]


def cosine_similarities(
    current_prompt: torch.Tensor,
    previous_prompts: Mapping[str, torch.Tensor],
    eps: float = 1e-8,
) -> dict[str, float]:
    current = current_prompt.detach().float().reshape(-1).cpu()
    current_norm = torch.linalg.vector_norm(current).clamp_min(eps)
    output: dict[str, float] = {}
    for task, prompt in previous_prompts.items():
        prior = prompt.detach().float().reshape(-1).cpu()
        if prior.shape != current.shape:
            raise ValueError(
                f"prompt shape mismatch for {task}: {tuple(prior.shape)} "
                f"!= {tuple(current.shape)}"
            )
        denom = current_norm * torch.linalg.vector_norm(prior).clamp_min(eps)
        output[task] = float(torch.dot(current, prior) / denom)
    return output


def _selected_tasks(
    similarities: Mapping[str, float], top_k: int | None
) -> list[str]:
    tasks = sorted(similarities, key=lambda task: (similarities[task], task))
    if top_k is None:
        return tasks
    if top_k <= 0:
        raise ValueError("top_k must be positive or null")
    return tasks[-min(top_k, len(tasks)) :]


def build_similarity_edges(
    similarities: Mapping[str, float],
    *,
    top_k: int | None,
    intervention: str = "none",
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Build weighted CES edges. edge_task supplies the similarity weight and source_task supplies the action head."""
    allowed = {
        "none",
        "drop_top_edge",
        "replace_top_with_bottom_edge",
        "shuffled_edges",
    }
    if intervention not in allowed:
        raise ValueError(f"unknown CES intervention: {intervention}")
    if intervention == "shuffled_edges" and seed is None:
        raise ValueError("Shuffling CES edges requires a seed")
    if not similarities:
        return []

    selected = _selected_tasks(similarities, top_k)
    edges = [
        {
            "edge_task": task,
            "source_task": task,
            "weight": float(similarities[task]),
        }
        for task in selected
    ]
    if intervention == "none":
        return edges

    top_task = max(similarities, key=lambda task: (similarities[task], task))
    bottom_task = min(similarities, key=lambda task: (similarities[task], task))
    if intervention == "drop_top_edge":
        return [edge for edge in edges if edge["edge_task"] != top_task]
    if intervention == "replace_top_with_bottom_edge":
        for edge in edges:
            if edge["edge_task"] == top_task:
                edge["source_task"] = bottom_task
        return edges

    source_tasks = [str(edge["source_task"]) for edge in edges]
    random.Random(seed).shuffle(source_tasks)
    for edge, source_task in zip(edges, source_tasks):
        edge["source_task"] = source_task
    return edges


def mix_action_heads(
    *,
    current_state: Mapping[str, torch.Tensor],
    base_state: Mapping[str, torch.Tensor],
    previous_states: Mapping[str, Mapping[str, torch.Tensor]],
    similarities: Mapping[str, float],
    lambda_relation: float = 0.2,
    lambda_base: float = 0.8,
    action_head_keys: Sequence[str] = DEFAULT_ACTION_HEAD_KEYS,
    top_k: int | None = None,
    mode: str = "paper_eq10",
    intervention: str = "none",
    intervention_seed: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Fuse the new head with the base head and the mean of weighted per-task heads (Eq. 10)."""
    if mode not in {"paper_eq10", "no_relation"}:
        raise ValueError(f"unknown CES mode: {mode}")
    if lambda_relation < 0.0 or lambda_base < 0.0:
        raise ValueError("CES lambdas must be non-negative")
    if not abs(lambda_relation + lambda_base - 1.0) < 1e-8:
        raise ValueError("lambda_relation + lambda_base must equal 1")

    unknown = set(similarities).difference(previous_states)
    missing = set(previous_states).difference(similarities)
    if unknown or missing:
        raise ValueError(
            f"previous state/similarity mismatch: unknown={sorted(unknown)}, "
            f"missing={sorted(missing)}"
        )

    edges = build_similarity_edges(
        similarities,
        top_k=top_k,
        intervention=intervention,
        seed=intervention_seed,
    )
    output = dict(current_state)

    for canonical in action_head_keys:
        current_key = _resolve_key(current_state, canonical)
        base_key = _resolve_key(base_state, canonical)
        current = current_state[current_key]
        base = base_state[base_key].to(device=current.device, dtype=current.dtype)
        if current.shape != base.shape:
            raise ValueError(f"base/current shape mismatch for {canonical}")

        relation = torch.zeros_like(current)
        for edge in edges:
            source_task = str(edge["source_task"])
            prior_state = previous_states[source_task]
            prior_key = _resolve_key(prior_state, canonical)
            prior = prior_state[prior_key].to(
                device=current.device, dtype=current.dtype
            )
            if prior.shape != current.shape:
                raise ValueError(
                    f"prior/current shape mismatch for {source_task}/{canonical}"
                )
            relation.add_(prior, alpha=float(edge["weight"]))

        if mode == "no_relation":
            mixed = lambda_relation * current + lambda_base * base
        else:
            if edges:
                relation.div_(len(edges))
            mixed = lambda_relation * (current + relation) + lambda_base * base
        output[current_key] = mixed

    metadata = {
        "mode": mode,
        "lambda_relation": lambda_relation,
        "lambda_base": lambda_base,
        "top_k": top_k,
        "intervention": intervention,
        "intervention_seed": intervention_seed,
        "raw_similarities": dict(similarities),
        "selected_tasks": [edge["edge_task"] for edge in edges],
        "edges": edges,
        "action_head_keys": list(action_head_keys),
    }
    return output, metadata
