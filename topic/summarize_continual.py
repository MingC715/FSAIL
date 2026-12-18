#!/usr/bin/env python3
"""Summarize continual-learning success and backward transfer.

Each session lists its learned_task and a success fraction in [0, 1] for every task seen so far. base_tasks gives the initial task list and scratch_success supplies the single-task reference rates.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any


def _require_fraction(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{label}={value!r} is outside [0, 1]")
    return value


def validate(payload: dict[str, Any]) -> None:
    base_tasks = payload.get("base_tasks")
    sessions = payload.get("sessions")
    if not isinstance(base_tasks, list) or not base_tasks:
        raise ValueError("base_tasks must be a non-empty list")
    if len(base_tasks) != len(set(base_tasks)):
        raise ValueError("base_tasks contains duplicates")
    if not isinstance(sessions, list) or not sessions:
        raise ValueError("sessions must be a non-empty list")

    seen = set(base_tasks)
    learned_at = {task: 0 for task in base_tasks}
    for expected_index, session in enumerate(sessions):
        if session.get("session") != expected_index:
            raise ValueError("sessions must be contiguous and zero-indexed")
        learned_task = session.get("learned_task")
        if expected_index == 0:
            if learned_task is not None:
                raise ValueError("session 0 learned_task must be null")
        else:
            if not isinstance(learned_task, str) or not learned_task:
                raise ValueError(f"session {expected_index} requires learned_task")
            if learned_task in seen:
                raise ValueError(f"task {learned_task!r} is introduced more than once")
            seen.add(learned_task)
            learned_at[learned_task] = expected_index

        success = session.get("success")
        if not isinstance(success, dict):
            raise ValueError(f"session {expected_index} success must be an object")
        missing = seen.difference(success)
        extra = set(success).difference(seen)
        if missing or extra:
            raise ValueError(
                f"session {expected_index} task mismatch: "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        for task, value in success.items():
            _require_fraction(value, f"session {expected_index}/{task}")

    scratch = payload.get("scratch_success", {})
    if not isinstance(scratch, dict):
        raise ValueError("scratch_success must be an object when supplied")
    for task, value in scratch.items():
        if task not in learned_at:
            raise ValueError(f"scratch_success contains unknown task {task!r}")
        _require_fraction(value, f"scratch_success/{task}")


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    validate(payload)
    sessions = payload["sessions"]
    base_tasks = payload["base_tasks"]
    scratch = payload.get("scratch_success", {})

    learned_at = {task: 0 for task in base_tasks}
    for session in sessions[1:]:
        learned_at[session["learned_task"]] = session["session"]

    session_average = [fmean(s["success"].values()) for s in sessions]
    immediate_new = {
        s["learned_task"]: s["success"][s["learned_task"]]
        for s in sessions[1:]
    }

    final_success = sessions[-1]["success"]
    final_base_success = fmean(final_success[t] for t in base_tasks)
    initial_base_success = fmean(sessions[0]["success"][t] for t in base_tasks)

    per_task_mean_drop: dict[str, float] = {}
    per_task_final_bwt: dict[str, float] = {}
    for task, start in learned_at.items():
        reference = sessions[start]["success"][task]
        later = [s["success"][task] for s in sessions[start + 1 :]]
        if later:
            per_task_mean_drop[task] = fmean(reference - value for value in later)
        per_task_final_bwt[task] = final_success[task] - reference

    mean_drop = fmean(per_task_mean_drop.values()) if per_task_mean_drop else 0.0
    # Section IV-A(4) averages signed drops over tasks with a later session.
    nbt = mean_drop if per_task_mean_drop else None
    final_bwt = fmean(per_task_final_bwt.values())

    fwt_by_task = {
        task: immediate_new[task] - scratch[task]
        for task in immediate_new.keys() & scratch.keys()
    }

    return {
        "n_sessions": len(sessions),
        "n_tasks_final": len(final_success),
        "session_average_success": session_average,
        "average_success_over_sessions": fmean(session_average),
        "immediate_new_task_success": immediate_new,
        "mean_immediate_new_task_success": (
            fmean(immediate_new.values()) if immediate_new else None
        ),
        "initial_base_success": initial_base_success,
        "final_base_success": final_base_success,
        "final_base_retention_ratio": (
            final_base_success / initial_base_success
            if initial_base_success > 0.0
            else None
        ),
        "mean_backward_drop": mean_drop,
        "negative_backward_transfer": nbt,
        "final_backward_transfer": final_bwt,
        "per_task_mean_drop": per_task_mean_drop,
        "per_task_final_backward_transfer": per_task_final_bwt,
        "forward_transfer": (
            fmean(fwt_by_task.values()) if fwt_by_task else None
        ),
        "per_task_forward_transfer": fwt_by_task,
    }


def write_session_csv(payload: dict[str, Any], path: Path) -> None:
    task_order = list(payload["base_tasks"])
    task_order.extend(s["learned_task"] for s in payload["sessions"][1:])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["session", "learned_task", "average_success", *task_order],
        )
        writer.writeheader()
        for session in payload["sessions"]:
            success = session["success"]
            row = {
                "session": session["session"],
                "learned_task": session["learned_task"] or "",
                "average_success": fmean(success.values()),
            }
            row.update(success)
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--session-csv", type=Path)
    args = parser.parse_args()

    with args.input_json.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    result = summarize(payload)
    rendered = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output_json:
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    if args.session_csv:
        write_session_csv(payload, args.session_csv)


if __name__ == "__main__":
    main()
