#!/usr/bin/env python3
"""Summarize a completed official LIBERO success confusion matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


EXPECTED_TASKS = 10


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(result_path: Path, method: str) -> dict:
    if not result_path.is_file() or result_path.stat().st_size <= 0:
        raise ValueError(f"missing or empty LIBERO result: {result_path}")
    payload = torch.load(result_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("LIBERO result must be a dictionary")
    matrix = np.asarray(payload["S_conf_mat"], dtype=np.float64)
    forward = np.asarray(payload["S_fwd"], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("success confusion matrix must be square")
    n_tasks = matrix.shape[0]
    if n_tasks != EXPECTED_TASKS:
        raise ValueError(
            f"incomplete LIBERO result: expected {EXPECTED_TASKS} tasks, got {n_tasks}"
        )
    if forward.shape != (n_tasks,):
        raise ValueError("S_fwd shape mismatch")
    if not np.isfinite(matrix).all() or not ((0.0 <= matrix) & (matrix <= 1.0)).all():
        raise ValueError("invalid success confusion matrix")
    if not np.isfinite(forward).all() or not ((0.0 <= forward) & (forward <= 1.0)).all():
        raise ValueError("invalid forward-success vector")
    diagonal = np.diag(matrix)
    final = matrix[-1]
    session_average = np.asarray(
        [matrix[index, : index + 1].mean() for index in range(n_tasks)]
    )
    signed_drops = [float(np.mean(diagonal[i] - matrix[i + 1:, i])) for i in range(n_tasks - 1)]
    if n_tasks > 1:
        bwt_by_task = final[:-1] - diagonal[:-1]
        forgetting_by_task = np.asarray(
            [matrix[index:, index].max() - final[index] for index in range(n_tasks - 1)]
        )
    else:
        bwt_by_task = np.zeros((0,), dtype=np.float64)
        forgetting_by_task = np.zeros((0,), dtype=np.float64)
    return {
        "method": method,
        "negative_backward_transfer": float(np.mean(signed_drops)),
        "per_task_signed_mean_drop": signed_drops,
        "result": str(result_path.resolve()),
        "result_bytes": result_path.stat().st_size,
        "result_sha256": sha256(result_path),
        "n_tasks": n_tasks,
        "final_average_success": float(final.mean()),
        "average_success_over_sessions": float(session_average.mean()),
        "mean_immediate_success": float(diagonal.mean()),
        "mean_forward_success_auc": float(forward.mean()),
        "backward_transfer": float(bwt_by_task.mean()) if bwt_by_task.size else 0.0,
        "mean_forgetting": (
            float(forgetting_by_task.mean()) if forgetting_by_task.size else 0.0
        ),
        "session_average_success": session_average.tolist(),
        "immediate_success": diagonal.tolist(),
        "final_success": final.tolist(),
        "forward_success_auc": forward.tolist(),
        "success_confusion_matrix": matrix.tolist(),
    }


def summarize_many(results: list[tuple[str, Path]]) -> list[dict]:
    if not results:
        raise ValueError("at least one LIBERO method is required")
    seen = set()
    rows = []
    for method, path in results:
        if not method or method in seen:
            raise ValueError(f"empty or duplicate LIBERO method: {method!r}")
        seen.add(method)
        rows.append(summarize(path, method))
    return rows


def labelled_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected METHOD=RESULT.PT")
    method, path = value.split("=", 1)
    return method, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=labelled_path, action="append", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    if args.output_json.exists() or args.output_csv.exists():
        raise SystemExit("refusing to overwrite summary output")
    rows = summarize_many(args.result)
    payload = {"schema_version": 1, "methods": rows}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    scalar_fields = (
        "method",
        "n_tasks",
        "final_average_success",
        "average_success_over_sessions",
        "mean_immediate_success",
        "mean_forward_success_auc",
        "backward_transfer",
        "negative_backward_transfer",
        "mean_forgetting",
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=scalar_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in scalar_fields} for row in rows)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
