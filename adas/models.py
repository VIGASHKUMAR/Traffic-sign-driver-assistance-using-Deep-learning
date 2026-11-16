"""ONNX inference for the detector and the classifier.

`models/manifest.json` is written by the training notebook and travels with the weights.
All preprocessing facts live there, so serving cannot drift from training.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .signs import KNOWN_GROUPS
from .types import Detection


class ModelsMissing(RuntimeError):
    """The model files are absent or incomplete. The app reports this instead of crashing."""


def _session(path: Path):
    import onnxruntime as ort

    wanted = ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
    available = ort.get_available_providers()
    return ort.InferenceSession(str(path), providers=[p for p in wanted if p in available])


class OnnxDetector:
    """YOLOv8 exported without embedded NMS: output shape (1, 4 + classes, N)."""

    def __init__(self, path: Path, classes: list[str], input_size: int = 640,
                 confidence: float = 0.35, iou: float = 0.5):
        self.session = _session(path)
        self.input_name = self.session.get_inputs()[0].name
        self.classes = classes
        self.size = input_size
        self.confidence = confidence
        self.iou = iou

    def _letterbox(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        nw, nh = round(w * scale), round(h * scale)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        left, top = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, scale, left, top

    def detect(self, frame: np.ndarray) -> list[Detection]:
        canvas, scale, left, top = self._letterbox(frame)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self.session.run(None, {self.input_name: blob})[0][0].T   # N x (4 + classes)
        class_scores = output[:, 4:]
        labels = class_scores.argmax(axis=1)
        scores = class_scores[np.arange(len(labels)), labels]
        keep = scores >= self.confidence
        if not keep.any():
            return []
        xywh, scores, labels = output[keep, :4], scores[keep], labels[keep]
        top_left = xywh[:, :2] - xywh[:, 2:] / 2
        # Class-agnostic NMS: one physical sign must not produce two families.
        rects = np.hstack([top_left, xywh[:, 2:]]).tolist()
        chosen = cv2.dnn.NMSBoxes(rects, scores.tolist(), self.confidence, self.iou)
        h, w = frame.shape[:2]
        detections = []
        for i in np.array(chosen).reshape(-1):
            x, y, bw, bh = rects[i]
            box = (np.array([x, y, x + bw, y + bh], dtype=np.float32) - [left, top, left, top]) / scale
            box = np.clip(box, 0, [w, h, w, h])
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            name = self.classes[labels[i]] if labels[i] < len(self.classes) else None
            group = name if name in KNOWN_GROUPS else None
            detections.append(Detection(box, float(scores[i]), group))
        return detections


class OnnxClassifier:
    """Sign classifier with temperature-calibrated probabilities."""

    def __init__(self, path: Path, input_size: int = 64, temperature: float = 1.0,
                 use_clahe: bool = True, color: str = "rgb", scale: float = 1 / 255):
        self.session = _session(path)
        self.input_name = self.session.get_inputs()[0].name
        self.size = input_size
        self.temperature = temperature
        self.use_clahe = use_clahe
        self.color = color
        self.scale = scale
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def _prepare(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        shrinking = max(rgb.shape[:2]) > self.size
        rgb = cv2.resize(rgb, (self.size, self.size),
                         interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)
        if self.use_clahe:   # Same order as training: resize first, then CLAHE on L.
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        if self.color == "gray":
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[:, :, None].astype(np.float32) * self.scale
        return rgb.astype(np.float32) * self.scale

    def classify(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return one calibrated probability row per crop."""
        if not crops:
            return np.zeros((0, 43), dtype=np.float32)
        batch = np.stack([self._prepare(c) for c in crops])
        # Run one at a time: exported graphs do not always accept a variable batch size.
        probs = np.vstack([self.session.run(None, {self.input_name: x[None]})[0] for x in batch])
        logits = np.log(np.clip(probs, 1e-9, 1.0)) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)


@dataclass
class ModelBundle:
    detector: OnnxDetector
    classifier: OnnxClassifier
    manifest: dict


def load_manifest(models_dir: Path) -> dict:
    path = models_dir / "manifest.json"
    if not path.exists():
        raise ModelsMissing(f"No manifest.json in {models_dir}. Run the training notebook and "
                            "unzip its models.zip into this folder.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for part in ("detector", "classifier"):
        file = models_dir / manifest[part]["file"]
        if not file.exists():
            raise ModelsMissing(f"{file.name} is listed in manifest.json but missing from {models_dir}.")
    return manifest


def load_models(models_dir: Path) -> ModelBundle:
    manifest = load_manifest(models_dir)
    d, c = manifest["detector"], manifest["classifier"]
    return ModelBundle(
        OnnxDetector(models_dir / d["file"], d["classes"], d.get("input_size", 640),
                     d.get("confidence", 0.35), d.get("iou", 0.5)),
        OnnxClassifier(models_dir / c["file"], c.get("input_size", 64), c.get("temperature", 1.0),
                       c.get("clahe", True), c.get("color", "rgb"), c.get("scale", 1 / 255)),
        manifest,
    )
