"""Identify the RLBench demonstration splits by the episode metadata read by the simulator."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "protocol/rlbench.json").read_text())
METADATA = ("low_dim_obs.pkl", "variation_descriptions.pkl", "variation_number.pkl")


def fingerprint(task_dir, required):
    directory = task_dir / "all_variations/episodes"
    available = {int(p.name[7:]) for p in directory.iterdir()
                 if p.is_dir() and p.name.startswith("episode") and p.name[7:].isdigit()}
    missing = set(range(required)) - available
    if missing:
        raise ValueError(f"Missing demonstration indices in {task_dir}: {sorted(missing)}")
    selected = []
    for index in range(required):
        episode = directory / f"episode{index}"
        h = hashlib.sha256()
        for name in METADATA:
            raw = (episode/name).read_bytes()
            if not raw:
                raise ValueError(f"Empty metadata in {episode}: {name}")
            h.update(name.encode() + b"\0" + hashlib.sha256(raw).digest())
        for camera in PROTOCOL["cameras"]:
            for modality in ("rgb", "depth"):
                if not (episode / f"{camera}_{modality}" / "0.png").is_file():
                    raise ValueError(f"Missing first frame of {camera} {modality} in {episode}")
        selected.append(h.hexdigest())
    return {"total_available": len(available), "used": required, "episode_metadata_sha256": selected}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-data", type=Path, required=True, help="Parent of train/ and test/")
    p.add_argument("--incremental-data", type=Path, required=True, help="Parent of train/ and test/")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    results = {}
    for tasks, data, demos in [(PROTOCOL["base_tasks"], args.base_data, PROTOCOL["base_demonstrations_per_task"]),
                              (PROTOCOL["incremental_tasks"], args.incremental_data, max(PROTOCOL["incremental_demonstration_counts"]))]:
        for task in tasks:
            train = fingerprint(data / "train" / task, demos)
            test = fingerprint(data / "test" / task, PROTOCOL["test_episodes_per_task"])
            overlap = sorted(set(train["episode_metadata_sha256"]) & set(test["episode_metadata_sha256"]))
            results[task] = {"train": train, "test": test, "identical_train_test_metadata": overlap}
    report = {"schema": 1, "metadata_files_in_hash_order": METADATA, "episode_order": "zero-based consecutive indices",
              "image_check": "first RGB and depth frame present for each of the four input cameras", "tasks": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
