"""Verify Base10 rollout records and aggregate results across tasks, episodes and seeds."""

import argparse
import csv
import json
from pathlib import Path
import statistics

if __package__:
    from . import evaluate_base as base
else:
    import evaluate_base as base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=base.CONFIGS, required=True)
    p.add_argument(
        "--model-path", type=Path, required=True, help="Local checkpoint used for these rollouts"
    )
    p.add_argument(
        "--config", type=Path, help="Directory with the matching experiment and MVT YAML files"
    )
    p.add_argument("--work", type=Path, required=True, help="Work directory passed to evaluate_base.py")
    p.add_argument("--output", type=Path, required=True)
    base.add_seed_arguments(p)
    args = p.parse_args()
    model_sha = base.digest(args.model_path)
    config = args.config or base.ROOT / "configs" / base.CONFIGS[args.variant]
    configs = base.config_hashes(config)
    frame = base.configured_centering(config)
    records, rates, splits = [], {}, set()
    for task, seed in base.cells(args.seeds):
        directory = base.cell_dir(args.work, args.variant, task, seed)
        run, result = base.verified_cell(
            directory, args.variant, task, seed, model_sha, configs, place_with_mean=frame
        )
        records.append({"run": run, "evaluation": result})
        splits.add(run["base_test"])
        rates[task, seed] = 100 * sum(e["success"] for e in result["episodes"][task]) / base.EPISODES
    if len(splits) != 1:
        raise ValueError("All cells must use the same Base10 test split")
    tasks, seeds = base.PROTOCOL["base_tasks"], args.seeds
    means = [statistics.mean(rates[t, s] for t in tasks) for s in seeds]
    report = {
        "variant": args.variant,
        "model_sha256": model_sha,
        "configs_sha256": configs,
        "cells": len(records),
        "episodes": base.EPISODES * len(records),
        "seeds": seeds,
        "success_percent_by_seed": means,
        "mean_percent": statistics.mean(means),
        "sample_sd_pp": statistics.stdev(means) if len(means) > 1 else None,
        "population_sd_pp": statistics.pstdev(means) if len(means) > 1 else None,
        "by_task_mean_percent": {t: statistics.mean(rates[t, s] for s in seeds) for t in tasks},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.output / "cells.jsonl").open("w") as f:
        for row in records:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    with (args.output / "episodes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "task", "seed", "physical_gpu", "episode", "success", "length"])
        for row in records:
            run = row["run"]
            for episode in row["evaluation"]["episodes"][run["task"]]:
                writer.writerow(
                    [
                        args.variant,
                        run["task"],
                        run["seed"],
                        run["gpu_index"],
                        episode["episode"],
                        episode["success"],
                        episode["length"],
                    ]
                )
    print(f"Verified {report['cells']} cells and {report['episodes']} episodes")


if __name__ == "__main__":
    main()
