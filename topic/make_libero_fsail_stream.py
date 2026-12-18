#!/usr/bin/env python3
"""Build a LIBERO FSAIL stream: session 0 full, later tasks q-shot."""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import tempfile
from pathlib import Path

if __package__:
    from .make_libero_fewshot import FILE_STRIDE, sha256, subset_file
else:
    from make_libero_fewshot import FILE_STRIDE, sha256, subset_file


def build_stream(
    source_root: Path,
    destination_root: Path,
    full_task: str,
    shots: int,
    seed: int,
) -> list[dict]:
    if shots <= 0:
        raise ValueError("shots must be positive")
    source_files = sorted(source_root.glob("*.hdf5"))
    if not source_files:
        raise ValueError(f"no HDF5 files found under {source_root}")
    full_name = f"{full_task}_demo.hdf5"
    if full_name not in {path.name for path in source_files}:
        raise ValueError(f"full-session task is missing: {full_name}")

    if destination_root.exists():
        raise FileExistsError(destination_root)
    source_files.sort(key=lambda path: (path.name != full_name, path.name))
    destination_root.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(dir=destination_root.parent) as temporary:
        staged = Path(temporary) / "stream"
        staged.mkdir()
        for index, source_path in enumerate(source_files):
            destination_path = staged / source_path.name
            source_digest = sha256(source_path)
            if source_path.name == full_name:
                try:
                    os.link(source_path, destination_path)
                    mode = "full_hardlink"
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    shutil.copyfile(source_path, destination_path)
                    mode = "full_copy"
                record = {
                    "relative_path": source_path.name,
                    "mode": mode,
                    "source_path": str(source_path.resolve()),
                    "source_sha256": source_digest,
                    "destination_path": str((destination_root / source_path.name).resolve()),
                    "destination_sha256": sha256(destination_path),
                    "selected_demos": "all",
                    "seed": None,
                }
            else:
                file_seed = seed + index * FILE_STRIDE
                subset = subset_file(source_path, destination_path, shots, file_seed)
                record = {
                    "relative_path": source_path.name,
                    "mode": "few_shot_copy",
                    "source_path": str(source_path.resolve()),
                    "source_sha256": source_digest,
                    "destination_path": str((destination_root / source_path.name).resolve()),
                    "destination_sha256": sha256(destination_path),
                    "seed": file_seed,
                    **subset,
                }
            records.append(record)
        staged.rename(destination_root)
    return records


def read_protocol(path: Path, source_root: Path) -> tuple[str, int]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError("Invalid LIBERO split protocol")
    full = spec.get("full_task")
    later = spec.get("incremental_tasks")
    shots = spec.get("shots")
    if (
        spec.get("schema_version") != 1
        or spec.get("protocol") != "session0_full_then_q_shot"
        or not isinstance(full, str)
        or not isinstance(later, list)
        or not later
        or not all(isinstance(task, str) for task in later)
        or type(shots) is not int
        or shots <= 0
    ):
        raise ValueError("Invalid LIBERO split protocol")
    names = [f"{task}_demo.hdf5" for task in [full, *later]]
    sources = sorted(p.name for p in source_root.glob("*.hdf5"))
    if names[0] not in sources or [name for name in sources if name != names[0]] != names[1:]:
        raise ValueError("Source tasks differ from the LIBERO protocol")
    return full, shots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--destination-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, help="LIBERO suite definition")
    parser.add_argument("--full-task")
    parser.add_argument("--shots", type=int)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    destination_root = args.destination_root.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if args.protocol is not None:
        if args.full_task is not None or args.shots is not None:
            parser.error("Use either --protocol or the pair --full-task and --shots")
        args.full_task, args.shots = read_protocol(args.protocol, source_root)
    elif not args.full_task or args.shots is None:
        parser.error("Provide --protocol or both --full-task and --shots")
    if destination_root.exists():
        raise SystemExit(f"refusing to reuse destination: {destination_root}")
    if args.output_manifest.exists():
        raise SystemExit(f"refusing to overwrite manifest: {args.output_manifest}")

    records = build_stream(
        source_root,
        destination_root,
        args.full_task,
        args.shots,
        args.seed,
    )
    payload = {
        "schema_version": 1,
        "protocol": "session0_full_then_q_shot",
        "source_root": str(source_root),
        "destination_root": str(destination_root),
        "full_task": args.full_task,
        "shots": args.shots,
        "seed": args.seed,
        "files": records,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"created {len(records)}-task stream at {destination_root}; "
        f"full={args.full_task}, later={args.shots}-shot"
    )


if __name__ == "__main__":
    main()
