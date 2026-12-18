"""Evaluate a locally trained SAM-E policy on the Base10 tasks and evaluation seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "protocol/rlbench.json").read_text())
EPISODES = PROTOCOL["test_episodes_per_task"]
CONFIGS = {"standard": "sam_10task", "prompt": "sam_10task_muti5prompt"}


def add_seed_arguments(parser):
    parser.add_argument("--seeds", "--seed", type=int, nargs="+", required=True)


def cells(seeds):
    if len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation seeds must be unique")
    for seed in seeds:
        for task in PROTOCOL["base_tasks"]:
            yield task, seed


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hashes(config):
    return {
        key: digest(config / name)
        for key, name in (("experiment", "exp_cfg.yaml"), ("mvt", "mvt_cfg.yaml"))
    }


def configured_centering(config):
    import yaml

    experiment = yaml.safe_load((config / "exp_cfg.yaml").read_text())
    return experiment.get("rvt", {}).get("place_with_mean", True)


def cell_dir(work, variant, task, seed):
    return work / variant / f"seed-{seed}" / task


def verified_cell(
    directory, variant, task, seed, model_sha, configs, result_path=None, *, place_with_mean=None
):
    run = json.loads((directory / "run.json").read_text())
    result = json.loads((result_path or directory / "result.json").read_text())
    if (run["variant"], run["task"], run["seed"]) != (variant, task, seed):
        raise ValueError(f"Unexpected run identity in {directory}")
    if (
        result["tasks"] != [task]
        or result["seed"] != seed
        or result["variant"] != variant
        or result["eval_episodes"] != EPISODES
        or result["start_episode"] != 0
        or result["episode_length"] != 25
        or result["cameras"] != PROTOCOL["cameras"]
    ):
        raise ValueError(f"Evaluation settings differ in {directory}")
    if result["model"]["sha256"] != model_sha or any(
        result["configs"][key]["sha256"] != value for key, value in configs.items()
    ):
        raise ValueError(f"Model or configuration differs in {directory}")
    if place_with_mean is not None:
        stored = result.get("evaluation_protocol", {}).get("place_with_mean", True)
        if stored is not place_with_mean:
            raise ValueError(
                f"Point-cloud frame differs in {directory}. Use a new evaluation directory."
            )
    episodes = result["episodes"][task]
    if [e["episode"] for e in episodes] != list(range(EPISODES)) or any(
        e["success"] not in (0, 1) or not 1 <= e["length"] <= 25 for e in episodes
    ):
        raise ValueError(f"Incomplete or invalid episode records in {directory}")
    rate = sum(e["success"] for e in episodes) / EPISODES
    if not math.isclose(result["success"][task], rate, abs_tol=1e-6) or not math.isclose(
        result["raw_success_percent"][task], 100 * rate, abs_tol=1e-4
    ):
        raise ValueError(f"Per-episode returns differ from the summary in {directory}")
    return run, result


def wait_for_memory(gpu, threshold):
    while True:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        device_uuid, free_mib = (value.strip() for value in output.strip().split(","))
        free = int(free_mib)
        if free >= threshold:
            return device_uuid, free
        time.sleep(20)


def execute(args, selected):
    work, checkpoint, data = args.work.resolve(), args.model_path.resolve(), args.base_test.resolve()
    config = (args.config or ROOT / "configs" / CONFIGS[args.variant]).resolve()
    model_sha, configs = digest(checkpoint), config_hashes(config)
    place_with_mean = configured_centering(config)
    jobs = Queue()
    for job in selected:
        jobs.put(job)

    def run_cell(task, seed, gpu):
        directory = cell_dir(work, args.variant, task, seed)
        directory.mkdir(parents=True, exist_ok=True)
        result_path = directory / "result.json"
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if result_path.exists():
                run, _ = verified_cell(
                    directory,
                    args.variant,
                    task,
                    seed,
                    model_sha,
                    configs,
                    place_with_mean=place_with_mean,
                )
                if run["base_test"] != str(data):
                    raise ValueError(f"Test directory differs for the saved run in {directory}")
                return
            device_uuid, free = wait_for_memory(gpu, args.min_free_mib)
            run = dict(
                variant=args.variant,
                task=task,
                seed=seed,
                base_test=str(data),
                gpu_index=gpu,
                gpu_uuid=device_uuid,
                free_mib_before=free,
            )
            (directory / "run.json").write_text(json.dumps(run, indent=2) + "\n")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device_uuid)
            env["PYTHONPATH"] = os.pathsep.join(
                [str(ROOT), str(ROOT / "topic"), env.get("PYTHONPATH", "")]
            )
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                env[key] = "1"
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                result = Path(tmp) / "result.json"
                command = [
                    sys.executable,
                    str(ROOT / "scripts/with_display.py"),
                    sys.executable,
                    str(ROOT / "topic/eval_r2.py"),
                    "--variant",
                    args.variant,
                    "--tasks",
                    task,
                    "--model-path",
                    str(checkpoint),
                    "--exp-cfg-path",
                    str(config / "exp_cfg.yaml"),
                    "--mvt-cfg-path",
                    str(config / "mvt_cfg.yaml"),
                    "--eval-datafolder",
                    str(data),
                    "--eval-episodes",
                    str(EPISODES),
                    "--seed",
                    str(seed),
                    "--log-dir",
                    str(directory / "logs"),
                    "--output-json",
                    str(result),
                ]
                with (directory / "log.txt").open("a") as log:
                    subprocess.run(
                        command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
                    )
                verified_cell(
                    directory,
                    args.variant,
                    task,
                    seed,
                    model_sha,
                    configs,
                    result_path=result,
                    place_with_mean=place_with_mean,
                )
                result.replace(result_path)
            print(f"GPU {gpu} completed {task} at seed {seed}", flush=True)

    def worker(gpu):
        while True:
            try:
                task, seed = jobs.get_nowait()
            except Empty:
                return
            run_cell(task, seed, gpu)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(worker, args.gpus))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=CONFIGS, required=True)
    p.add_argument(
        "--model-path", type=Path, help="Local checkpoint produced by the matching base trainer"
    )
    p.add_argument("--config", type=Path, help="Directory with exp_cfg.yaml and mvt_cfg.yaml")
    p.add_argument("--base-test", type=Path, help="Directory containing the ten base test tasks")
    p.add_argument("--work", type=Path, help="Local directory for logs and episode records")
    p.add_argument("--task", choices=PROTOCOL["base_tasks"])
    add_seed_arguments(p)
    p.add_argument("--list", action="store_true", help="Print selected tasks and seeds")
    p.add_argument("--gpus", type=int, nargs="+", default=[0], help="Allocated physical GPU indices")
    p.add_argument("--min-free-mib", type=int, default=12288)
    args = p.parse_args()
    selected = [(t, s) for t, s in cells(args.seeds) if args.task is None or t == args.task]
    if args.list:
        for task, seed in selected:
            print(args.variant, task, seed, sep="\t")
        return
    if not (args.model_path and args.model_path.is_file()):
        p.error("Specify an existing local --model-path")
    if not (args.base_test and args.base_test.is_dir() and args.work):
        p.error("Specify an existing --base-test directory and an output --work directory")
    if min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus) or args.min_free_mib < 0:
        p.error("Specify unique nonnegative GPU indices and a nonnegative memory threshold")
    execute(args, selected)


if __name__ == "__main__":
    main()
