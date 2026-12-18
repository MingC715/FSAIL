#!/usr/bin/env python3
"""Create deterministic LIBERO HDF5 subsets with exactly q demonstrations."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import h5py


FILE_STRIDE = 1_000_003


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def demo_sort_key(name: str) -> tuple[int, str]:
    suffix = name.rsplit("_", 1)[-1]
    return (int(suffix), name) if suffix.isdigit() else (10**12, name)


def copy_attrs(source, destination) -> None:
    for key, value in source.attrs.items():
        destination.attrs[key] = value


def subset_file(source_path: Path, destination_path: Path, shots: int, seed: int):
    with h5py.File(source_path, "r") as source:
        if "data" not in source:
            raise ValueError(f"HDF5 file has no /data group: {source_path}")
        demos = sorted(source["data"].keys(), key=demo_sort_key)
        if len(demos) < shots:
            raise ValueError(
                f"{source_path} contains {len(demos)} demos, fewer than {shots}"
            )
        rng = random.Random(seed)
        selected = sorted(rng.sample(demos, shots), key=demo_sort_key)
        selected_set = set(selected)

        destination_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(destination_path, "x") as destination:
            copy_attrs(source, destination)
            for name, item in source.items():
                if name not in {"data", "mask"}:
                    source.copy(item, destination, name=name)

            data = destination.create_group("data")
            copy_attrs(source["data"], data)
            total_samples = 0
            for demo in selected:
                source.copy(source["data"][demo], data, name=demo)
                total_samples += int(source["data"][demo].attrs.get("num_samples", 0))
            if "total" in data.attrs:
                data.attrs["total"] = total_samples

            if "mask" in source:
                mask = destination.create_group("mask")
                copy_attrs(source["mask"], mask)
                for key, dataset in source["mask"].items():
                    values = dataset[()]
                    filtered = []
                    for value in values:
                        decoded = value.decode() if isinstance(value, bytes) else str(value)
                        if decoded in selected_set:
                            filtered.append(value)
                    mask.create_dataset(key, data=filtered, dtype=dataset.dtype)

    with h5py.File(destination_path, "r") as check:
        written = sorted(check["data"].keys(), key=demo_sort_key)
        if written != selected:
            raise RuntimeError(f"verification failed for {destination_path}")
    return {"selected_demos": selected, "total_samples": total_samples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--destination-root", type=Path, required=True)
    parser.add_argument("--shots", type=int, choices=(1, 5), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pattern", default="**/*.hdf5")
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    destination_root = args.destination_root.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if destination_root.exists() and any(destination_root.iterdir()):
        raise SystemExit(f"refusing to use non-empty destination: {destination_root}")
    if args.output_manifest.exists():
        raise SystemExit(f"refusing to overwrite manifest: {args.output_manifest}")

    source_files = sorted(source_root.glob(args.pattern))
    if not source_files:
        raise SystemExit(f"no HDF5 files matched {args.pattern!r} under {source_root}")
    destination_root.mkdir(parents=True, exist_ok=True)
    records = []
    for index, source_path in enumerate(source_files):
        relative = source_path.relative_to(source_root)
        destination_path = destination_root / relative
        file_seed = args.seed + index * FILE_STRIDE
        subset = subset_file(source_path, destination_path, args.shots, file_seed)
        records.append(
            {
                "relative_path": str(relative),
                "source_path": str(source_path.resolve()),
                "source_sha256": sha256(source_path),
                "destination_path": str(destination_path),
                "destination_sha256": sha256(destination_path),
                "seed": file_seed,
                **subset,
            }
        )
        print(f"[{index + 1}/{len(source_files)}] {relative}: {subset['selected_demos']}")

    payload = {
        "schema_version": 1,
        "source_root": str(source_root),
        "destination_root": str(destination_root),
        "shots": args.shots,
        "seed": args.seed,
        "files": records,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
