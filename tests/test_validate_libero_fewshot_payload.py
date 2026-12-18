from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zlib import crc32

import h5py

from topic.validate_libero_fewshot_payload import validate


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_file(path: Path, demos: list[str], samples: list[int]) -> None:
    with h5py.File(path, "w") as handle:
        data = handle.create_group("data")
        data.attrs["total"] = sum(samples)
        for name, count in zip(demos, samples):
            group = data.create_group(name)
            group.attrs["num_samples"] = count


class ValidateLiberoFewshotPayloadTest(unittest.TestCase):
    def fixture(self, root: Path) -> tuple[Path, Path]:
        dataset = root / "data"
        dataset.mkdir()
        full = dataset / "task0.hdf5"
        few = dataset / "task1.hdf5"
        make_file(
            full,
            ["demo_0", "demo_1", "demo_2", "demo_3", "demo_4", "demo_5"],
            [2, 3, 4, 5, 6, 7],
        )
        make_file(few, ["demo_0", "demo_2", "demo_4", "demo_6", "demo_8"], [1, 2, 3, 4, 5])
        manifest = {
            "schema_version": 1,
            "protocol": "session0_full_then_q_shot",
            "seed": crc32(self.id().encode()),
            "shots": 5,
            "files": [
                {
                    "relative_path": full.name,
                    "mode": "full_hardlink",
                    "seed": None,
                    "selected_demos": "all",
                    "source_sha256": digest(full),
                    "destination_sha256": digest(full),
                },
                {
                    "relative_path": few.name,
                    "mode": "few_shot_copy",
                    "seed": crc32(few.name.encode()),
                    "selected_demos": ["demo_0", "demo_2", "demo_4", "demo_6", "demo_8"],
                    "source_sha256": "a" * 64,
                    "destination_sha256": digest(few),
                    "total_samples": 15,
                },
            ],
        }
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest))
        return path, dataset

    def test_valid_payload_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, dataset = self.fixture(Path(directory))
            report = validate(manifest, dataset, expected_task_count=2)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual([row["demo_count"] for row in report["files"]], [6, 5])

    def test_selected_demo_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, dataset = self.fixture(Path(directory))
            payload = json.loads(manifest.read_text())
            payload["files"][1]["selected_demos"] = ["demo_0", "demo_1", "demo_4", "demo_6", "demo_8"]
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "manifest selection"):
                validate(manifest, dataset, expected_task_count=2)


if __name__ == "__main__":
    unittest.main()
