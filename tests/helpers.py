import numpy as np

from adas.types import Detection


def probs(top: int, confidence: float) -> np.ndarray:
    p = np.full(43, (1 - confidence) / 42)
    p[top] = confidence
    return p


def det(side: float = 40, x: float = 100, y: float = 100, group: str | None = None) -> Detection:
    return Detection(np.array([x, y, x + side, y + side], dtype=np.float32), 0.9, group)
