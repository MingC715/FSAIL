"""Locate the pinned external PerAct checkout used by the SAM-E imports."""
import os
from importlib.util import find_spec
from pathlib import Path
import sys

specified = os.environ.get("FSAIL_ROBOTICS_LIBS")
if specified:
    libs = Path(specified)
else:
    rlbench = find_spec("rlbench")
    if rlbench is None or not rlbench.origin:
        raise ImportError("Set FSAIL_ROBOTICS_LIBS to samE/libs in the pinned SAM-E checkout")
    # The editable RLBench installation is a sibling of the PerAct source tree.
    libs = Path(rlbench.origin).resolve().parents[2]

peract = libs.resolve() / "peract"
if not (peract / "helpers/utils.py").is_file():
    raise ImportError(f"PerAct was not found under {libs}. Set FSAIL_ROBOTICS_LIBS to the pinned samE/libs directory.")
__path__.insert(0, str(peract.parent))
# Upstream PerAct also imports its helpers package by its unqualified name.
if str(peract) not in sys.path:
    sys.path.append(str(peract))
