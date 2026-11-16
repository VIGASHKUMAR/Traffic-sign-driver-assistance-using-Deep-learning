"""The serving code must match the training notebook exactly, or accuracy silently drops."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from adas.models import OnnxClassifier


def notebook_functions():
    nb = json.loads((Path(__file__).parent.parent / "notebooks" / "train_and_export.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    finish = next(c for c in cells if "def finish(rgb)" in c)
    resize = next(c for c in cells if "def resize_sign(rgb)" in c)
    scope = {"cv2": cv2, "np": np, "IMG": 64}
    exec(finish[finish.index("def finish"):finish.index("def distort")], scope)
    exec(resize[resize.index("def resize_sign"):resize.index("def load(path)")], scope)
    return scope["resize_sign"], scope["finish"]


def serving_classifier():
    classifier = OnnxClassifier.__new__(OnnxClassifier)
    classifier.size, classifier.use_clahe, classifier.color, classifier.scale = 64, True, "rgb", 1 / 255
    classifier.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return classifier


@pytest.mark.parametrize("side", [24, 64, 150])
def test_classifier_preprocessing_matches_training(side):
    resize_sign, finish = notebook_functions()
    rgb = np.random.default_rng(side).integers(0, 255, (side, side + 7, 3), np.uint8)
    served = serving_classifier()._prepare(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert np.allclose(served, finish(resize_sign(rgb)), atol=1e-6)
