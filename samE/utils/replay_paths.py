"""Coordinate creation and reuse of per-task RLBench replay buffers."""

import fcntl
import hashlib
import json
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path


MANIFEST = ".fsail-replay.json"


def replay_source(episodes, count, *, cameras, **settings):
    """Hash the selected episode metadata and index the camera files without decoding frames."""
    if count < 1:
        raise ValueError("Replay needs at least one demonstration")
    root = Path(episodes).resolve(strict=True)
    digest = hashlib.sha256()

    def update(value):
        digest.update(json.dumps(value, sort_keys=True).encode() + b"\n")

    update([str(root), count, cameras, settings])
    weights = os.environ.get("FSAIL_CLIP_RN50")
    if weights:
        path = Path(weights).expanduser().resolve(strict=True)
        stat = path.stat()
        update([str(path), stat.st_size, stat.st_mtime_ns])
    for index in range(count):
        episode = root / f"episode{index}"
        for name in ("low_dim_obs.pkl", "variation_descriptions.pkl", "variation_number.pkl"):
            data = (episode / name).read_bytes()
            if not data:
                raise ValueError(f"Empty demonstration metadata: {episode / name}")
            digest.update(hashlib.sha256(data).digest())
        for camera in cameras:
            for modality in ("rgb", "depth"):
                folder = episode / f"{camera}_{modality}"
                if not (folder / "0.png").is_file():
                    raise FileNotFoundError(folder / "0.png")
                with os.scandir(folder) as entries:
                    frames = sorted((f for f in entries if f.name.endswith(".png")), key=lambda f: f.name)
                    for frame in frames:
                        stat = frame.stat()
                        update([
                            index, folder.name, frame.name, stat.st_size,
                            stat.st_mtime_ns, stat.st_ctime_ns,
                        ])
    return digest.hexdigest()


def _manifest(folder, source):
    transitions = list(folder.glob("*.replay"))
    expected = {f"{i}.replay" for i in range(len(transitions))}
    if not transitions or {f.name for f in transitions} != expected or any(
        f.is_symlink() or not f.is_file() or not f.stat().st_size for f in transitions
    ):
        raise ValueError(f"Incomplete replay buffer: {folder}. Rebuild it with the refresh option.")
    return {"schema_version": 1, "source_sha256": source, "transitions": len(transitions)}


def task_folder(root, task):
    if not task or not task.isidentifier():
        raise ValueError(f"Invalid RLBench task name: {task!r}")
    return Path(root) / task


@contextmanager
def replay_folder(root, task, refresh, *, source):
    folder = task_folder(root, task)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with (folder.parent / f".{task}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if folder.is_symlink() and (refresh or not folder.exists()):
            raise ValueError(f"Cannot refresh a symbolic link: {folder}")
        previous = folder.with_name(f".{task}.previous")
        if previous.exists() or previous.is_symlink():
            raise FileExistsError(f"Previous replay buffer requires recovery: {previous}")
        if folder.exists() and not refresh:
            manifest = folder / MANIFEST
            try:
                if manifest.is_symlink():
                    raise ValueError(f"Unexpected symbolic link: {manifest}")
                saved = json.loads(manifest.read_text())
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"Missing or invalid replay metadata for {task}. Use a new replay root or refresh."
                ) from error
            if saved != _manifest(folder, source):
                raise ValueError(
                    f"Replay source, settings or transition count changed for {task}. "
                    "Use a new replay root or refresh."
                )
            yield str(folder)
            return

        if folder.exists():
            for entry in folder.iterdir():
                if (
                    entry.is_symlink()
                    or not entry.is_file()
                    or (
                        entry.name != MANIFEST and not re.fullmatch(
                            r"\d+\.replay|replay_info(?:\.invalid-[a-f0-9]+)?\.npy", entry.name
                        )
                    )
                ):
                    raise ValueError(f"Unexpected file in replay buffer: {entry}")
            folder.rename(previous)
        try:
            yield str(folder)
            metadata = _manifest(folder, source)
            with (folder / MANIFEST).open("x") as stream:
                json.dump(metadata, stream, sort_keys=True)
        except BaseException:
            if folder.is_dir():
                shutil.rmtree(folder)
            if previous.exists():
                previous.rename(folder)
            raise
        if previous.exists():
            shutil.rmtree(previous)
