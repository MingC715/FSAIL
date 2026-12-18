import errno
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zlib import crc32

import h5py
import numpy as np

from topic.make_libero_fsail_stream import build_stream, read_protocol
from topic.validate_libero_fewshot_payload import validate


def make_demo_file(path: Path, demos: int = 6) -> None:
    with h5py.File(path, "w") as output:
        data = output.create_group("data")
        data.attrs["total"] = demos * 2
        for index in range(demos):
            demo = data.create_group(f"demo_{index}")
            demo.attrs["num_samples"] = 2
            demo.create_dataset("actions", data=np.ones((2, 2)) * index)


class LiberoFsailStreamTest(unittest.TestCase):
    def setUp(self):
        self.seed = crc32(self.id().encode())

    def test_suite_protocols_match_the_source_tasks(self):
        protocols = Path(__file__).resolve().parents[1] / "protocol"
        for suite in ("spatial", "object"):
            path = protocols / f"libero_{suite}.json"
            spec = json.loads(path.read_text())
            with self.subTest(suite=suite), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for task in [spec["full_task"], *spec["incremental_tasks"]]:
                    (root / f"{task}_demo.hdf5").touch()
                self.assertEqual(read_protocol(path, root), (spec["full_task"], spec["shots"]))
                (root / "unlisted_demo.hdf5").touch()
                with self.assertRaisesRegex(ValueError, "Source tasks"):
                    read_protocol(path, root)

    def test_first_task_is_full_hardlink_and_later_tasks_are_few_shot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            make_demo_file(source / "task_zero_demo.hdf5")
            make_demo_file(source / "task_one_demo.hdf5")
            destination = root / "destination"

            records = build_stream(source, destination, "task_zero", 2, self.seed)

            self.assertEqual(len(records), 2)
            self.assertEqual(
                (source / "task_zero_demo.hdf5").stat().st_ino,
                (destination / "task_zero_demo.hdf5").stat().st_ino,
            )
            with h5py.File(destination / "task_zero_demo.hdf5", "r") as full:
                self.assertEqual(len(full["data"]), 6)
            with h5py.File(destination / "task_one_demo.hdf5", "r") as few:
                self.assertEqual(len(few["data"]), 2)

    def test_non_alphabetical_session_zero_round_trips_across_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            for task in ("alpha", "zulu"):
                make_demo_file(source / f"{task}_demo.hdf5")
            destination = root / "stream"
            with patch(
                "topic.make_libero_fsail_stream.os.link",
                side_effect=OSError(errno.EXDEV, "different devices"),
            ):
                records = build_stream(source, destination, "zulu", 1, self.seed)
            self.assertEqual([r["mode"] for r in records], ["full_copy", "few_shot_copy"])
            self.assertEqual(records[0]["relative_path"], "zulu_demo.hdf5")
            self.assertTrue(all(Path(r["destination_path"]).is_file() for r in records))
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "protocol": "session0_full_then_q_shot",
                        "seed": self.seed,
                        "shots": 1,
                        "full_task": "zulu",
                        "files": records,
                    }
                )
            )
            report = validate(manifest, destination, expected_task_count=2)
            self.assertEqual(report["seed"], self.seed)
            self.assertEqual([row["demo_count"] for row in report["files"]], [6, 1])

    def test_failed_build_leaves_destination_reusable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            make_demo_file(source / "base_demo.hdf5")
            make_demo_file(source / "next_demo.hdf5", demos=1)
            destination = root / "stream"
            with self.assertRaises(ValueError):
                build_stream(source, destination, "base", 5, self.seed)
            self.assertFalse(destination.exists())
            self.assertEqual(len(build_stream(source, destination, "base", 1, self.seed)), 2)


if __name__ == "__main__":
    unittest.main()
