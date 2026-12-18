"""Load the CLIP text encoder used by replay preparation and policy evaluation."""
import os
from pathlib import Path

import clip


def load_rn50(device):
    local_file = os.environ.get("FSAIL_CLIP_RN50")
    if local_file:
        weights = Path(local_file).expanduser()
        if not weights.is_file():
            raise FileNotFoundError(f"FSAIL_CLIP_RN50 points to a missing file: {weights}")
        return clip.load(str(weights.resolve()), device=device)
    return clip.load("RN50", device=device)
