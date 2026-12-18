import tempfile
import unittest
from pathlib import Path
from zlib import crc32

import h5py
import numpy as np

from topic.make_libero_fewshot import subset_file


class LiberoFewshotTest(unittest.TestCase):
    def test_subset_preserves_only_selected_demos_and_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.hdf5"
            destination = root / "destination.hdf5"
            with h5py.File(source, "w") as output:
                data = output.create_group("data")
                data.attrs["total"] = 12
                for index in range(4):
                    demo = data.create_group(f"demo_{index}")
                    demo.attrs["num_samples"] = 3
                    demo.create_dataset("actions", data=np.ones((3, 2)) * index)
                mask = output.create_group("mask")
                mask.create_dataset("train", data=np.asarray([f"demo_{i}".encode() for i in range(4)]))
            result = subset_file(source, destination, shots=2, seed=crc32(self.id().encode()))
            with h5py.File(destination, "r") as check:
                self.assertEqual(len(check["data"]), 2)
                self.assertEqual(int(check["data"].attrs["total"]), 6)
                selected = [value.decode() for value in check["mask/train"][()]]
                self.assertEqual(selected, result["selected_demos"])


if __name__ == "__main__":
    unittest.main()
