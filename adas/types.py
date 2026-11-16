"""Plain data passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    box: np.ndarray            # x1, y1, x2, y2 in source-frame pixels.
    score: float
    group: str | None = None   # Sign family from the detector, if it predicts one.
