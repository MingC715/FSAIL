"""Action-head updates for the graph-based incremental trainers."""

from pathlib import Path

import torch

from topic.ces import cosine_similarities, mix_action_heads
from topic.task_library import extract_action_head


def graph_action_head(state, graph, directory, *, base_checkpoint, previous_directory=None):
    """Apply Eq. (10) to all stored task heads in graph order."""
    if not graph:
        raise ValueError("The graph must contain the current task.")
    tasks = list(graph)
    scores = cosine_similarities(graph[tasks[-1]], {name: graph[name] for name in tasks[:-1]})
    previous = {}
    for index, name in enumerate(tasks[:-1]):
        path = Path(directory) / f"model_{index}.pth"
        if not path.is_file() and previous_directory is not None:
            path = Path(previous_directory) / path.name
        saved = torch.load(path, map_location="cpu")
        previous[name] = (
            saved["raw_action_head"] if "raw_action_head" in saved
            else extract_action_head(saved["model_state"])
        )
    base = torch.load(base_checkpoint, map_location="cpu")
    mixed, _ = mix_action_heads(
        current_state=extract_action_head(state),
        previous_states=previous,
        similarities=scores,
        base_state=extract_action_head(base.get("model_state", base)),
    )
    return mixed


def resume_graph(graph, tasks, directory, first_index):
    path = Path(directory) / "model_last.pth"
    if not path.is_file():
        return 0
    checkpoint = torch.load(path, map_location="cpu")
    completed = checkpoint["epoch"] - first_index + 1
    stored = checkpoint["graph"]
    if not 0 <= completed <= len(tasks) or any(task not in stored for task in tasks[:completed]):
        raise ValueError(f"Saved tasks do not match the requested graph in {path}")
    if list(stored) != list(dict.fromkeys([*graph, *tasks[:completed]])):
        raise ValueError(f"Saved graph order differs in {path}")
    graph.update(stored)
    return completed
