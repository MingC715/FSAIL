#!/usr/bin/env python3
"""Validate a LIBERO stream with a full base task and few-shot incremental tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"invalid SHA-256: {label}")
    int(value, 16)
    return value


def safe_relative(value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("empty relative_path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe relative_path: {value}")
    return path


def validate(
    manifest_path: Path,
    dataset_root: Path,
    *,
    expected_task_count: int = 10,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shots = manifest.get("shots")
    seed = manifest.get("seed")
    files = manifest.get("files")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("protocol") != "session0_full_then_q_shot"
        or type(seed) is not int
        or type(shots) is not int
        or shots <= 0
        or not isinstance(files, list)
        or len(files) != expected_task_count
    ):
        raise ValueError("manifest protocol mismatch")

    modes = [row.get("mode") for row in files]
    full_modes = {"full_hardlink", "full_copy"}
    if not modes or modes.count("few_shot_copy") != expected_task_count - 1:
        raise ValueError("manifest full/few-shot mode count mismatch")
    if modes[0] not in full_modes:
        raise ValueError("the complete task is not session 0")

    seen: set[Path] = set()
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(files):
        relative = safe_relative(item.get("relative_path"))
        if relative in seen:
            raise ValueError(f"duplicate relative_path: {relative}")
        seen.add(relative)
        path = dataset_root / relative
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"missing/empty HDF5 payload: {path}")
        expected_hash = require_sha(item.get("destination_sha256"), f"destination/{relative}")
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(f"destination hash mismatch: {relative}")

        with h5py.File(path, "r") as handle:
            if "data" not in handle or not isinstance(handle["data"], h5py.Group):
                raise ValueError(f"missing data group: {relative}")
            data = handle["data"]
            demos = sorted(data.keys(), key=lambda name: int(name.split("_")[-1]))
            if not demos or any(not name.startswith("demo_") for name in demos):
                raise ValueError(f"invalid demo keys: {relative}")
            sample_counts = []
            for demo in demos:
                value = int(data[demo].attrs.get("num_samples", -1))
                if value < 0:
                    raise ValueError(f"invalid num_samples: {relative}/{demo}")
                sample_counts.append(value)
            total_samples = sum(sample_counts)
            stored_total = int(data.attrs.get("total", -1))
            if stored_total != total_samples:
                raise ValueError(f"data total mismatch: {relative}")

        mode = item.get("mode")
        selected = item.get("selected_demos")
        if mode in full_modes:
            if "full_task" in manifest and relative.name != f"{manifest['full_task']}_demo.hdf5":
                raise ValueError("complete first task differs from the declared task")
            if index != 0 or selected != "all" or item.get("seed") is not None:
                raise ValueError("invalid complete first-task metadata")
            if require_sha(item.get("source_sha256"), f"source/{relative}") != expected_hash:
                raise ValueError("complete first-task source/destination hash mismatch")
        elif mode == "few_shot_copy":
            if not isinstance(selected, list) or len(selected) != shots or len(set(selected)) != shots:
                raise ValueError(f"invalid selected demo list: {relative}")
            if demos != sorted(selected, key=lambda name: int(name.split("_")[-1])):
                raise ValueError(f"HDF5 demos do not match the manifest selection: {relative}")
            if not isinstance(item.get("seed"), int):
                raise ValueError(f"missing deterministic subset seed: {relative}")
            if int(item.get("total_samples", -1)) != total_samples:
                raise ValueError(f"manifest total_samples mismatch: {relative}")
        else:
            raise ValueError(f"unsupported mode: {mode}")

        rows.append(
            {
                "relative_path": str(relative),
                "mode": mode,
                "demo_count": len(demos),
                "total_samples": total_samples,
                "bytes": path.stat().st_size,
                "sha256": actual_hash,
            }
        )

    return {
        "schema_version": 1,
        "status": "PASS",
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "dataset_root": str(dataset_root.resolve()),
        "seed": seed,
        "shots": shots,
        "task_count": len(rows),
        "full_first_task_count": 1,
        "few_shot_later_task_count": len(rows) - 1,
        "files": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--expected-task-count", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate(
        args.manifest,
        args.dataset_root,
        expected_task_count=args.expected_task_count,
    )
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        if args.output.exists():
            raise SystemExit(f"refusing to overwrite report: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
