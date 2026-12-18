import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from topic import summarize_libero_official as subject


class LiberoOfficialSummaryTest(unittest.TestCase):
    def save(self, path: Path, tasks: int = 10, forward=None) -> None:
        matrix = np.zeros((tasks, tasks), dtype=np.float64)
        for index in range(tasks):
            matrix[index, : index + 1] = 0.5
        if forward is None:
            forward = np.full((tasks,), 0.25, dtype=np.float64)
        torch.save({"S_conf_mat": matrix, "S_fwd": forward}, path)

    def test_complete_ten_task_result_is_summarized_and_hashed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.pt"
            self.save(path)
            row = subject.summarize(path, "Sequential")
        self.assertEqual(row["n_tasks"], 10)
        self.assertEqual(row["final_average_success"], 0.5)
        self.assertEqual(len(row["result_sha256"]), 64)
        self.assertGreater(row["result_bytes"], 0)

    def test_signed_nbt_uses_all_later_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.pt"
            matrix = np.full((10, 10), 0.5)
            matrix[0, 0] = 0.0
            matrix[-1, -1] = 1.0
            torch.save({"S_conf_mat": matrix, "S_fwd": np.zeros(10)}, path)
            row = subject.summarize(path, "example")
        self.assertAlmostEqual(row["negative_backward_transfer"], -0.5 / 9)
        self.assertEqual(len(row["per_task_signed_mean_drop"]), 9)

    def test_partial_one_task_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.pt"
            self.save(path, tasks=1)
            with self.assertRaisesRegex(ValueError, "expected 10 tasks"):
                subject.summarize(path, "Sequential")

    def test_nonfinite_forward_vector_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.pt"
            forward = np.full((10,), 0.25, dtype=np.float64)
            forward[3] = np.nan
            self.save(path, forward=forward)
            with self.assertRaisesRegex(ValueError, "forward-success"):
                subject.summarize(path, "ER")

    def test_duplicate_method_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.pt"
            self.save(path)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                subject.summarize_many([("PackNet", path), ("PackNet", path)])


if __name__ == "__main__":
    unittest.main()
