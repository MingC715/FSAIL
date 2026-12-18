#!/usr/bin/env python3
"""Seed the RLBench generator from RLBENCH_DATASET_SEED.

Successive NumPy seed calls without an explicit value use consecutive seeds starting at that value.
"""

from __future__ import annotations

import os
import random
import runpy
import sys
from itertools import count
from pathlib import Path

import numpy as np


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(f"usage: {sys.argv[0]} GENERATOR.py [generator flags ...]")
    generator = Path(sys.argv[1]).resolve()
    if not generator.is_file():
        raise FileNotFoundError(generator)

    try:
        seed = int(os.environ["RLBENCH_DATASET_SEED"])
    except KeyError as error:
        raise SystemExit("RLBENCH_DATASET_SEED is required") from error
    except ValueError as error:
        raise SystemExit("RLBENCH_DATASET_SEED must be an integer") from error
    limits = np.iinfo(np.uint32)
    if not limits.min <= seed <= limits.max:
        raise SystemExit("RLBENCH_DATASET_SEED is outside the NumPy seed range")

    original_seed = np.random.seed
    sequence = count(seed)

    def registered_seed(value=None):  # type: ignore[no-untyped-def]
        if value is None:
            value = next(sequence) & limits.max
        return original_seed(value)

    np.random.seed = registered_seed  # type: ignore[assignment]
    original_seed(seed)
    random.seed(seed)
    # Keep scripts/rlbench.py from shadowing the installed RLBench package.
    scripts_dir = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != scripts_dir]
    sys.argv = [str(generator), *sys.argv[2:]]
    runpy.run_path(str(generator), run_name="__main__")


if __name__ == "__main__":
    main()
