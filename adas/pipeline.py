"""One video in, one annotated video and an event log out."""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from . import overlay
from .config import Settings
from .decision import DecisionEngine, Event
from .signs import SIGNS
from .tracker import Tracker
from .types import Detection
from .video import VideoReader, VideoWriter, output_size


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class Classifier(Protocol):
    def classify(self, crops: list[np.ndarray]) -> np.ndarray: ...


Progress = Callable[[float, np.ndarray | None], None]


def pad_crop(frame: np.ndarray, box: np.ndarray, padding: float) -> np.ndarray:
    """Cut out a sign with the margin the classifier saw in GTSRB."""
    h, w = frame.shape[:2]
    pad_x = (box[2] - box[0]) * padding
    pad_y = (box[3] - box[1]) * padding
    x1, y1 = max(0, int(box[0] - pad_x)), max(0, int(box[1] - pad_y))
    x2, y2 = min(w, int(box[2] + pad_x) + 1), min(h, int(box[3] + pad_y) + 1)
    return frame[y1:y2, x1:x2].copy()


def visible_tracks(tracks: list, labels: dict, min_hits: int) -> list:
    """Tracks worth drawing: confirmed signs, or ones seen often enough not to be a flicker."""
    return [t for t in tracks if t.id in labels and (labels[t.id][2] or t.hits >= min_hits)]


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"p50_ms": None, "p95_ms": None}
    return {"p50_ms": round(float(np.percentile(values, 50)), 1),
            "p95_ms": round(float(np.percentile(values, 95)), 1)}


def process_video(source: Path, out_dir: Path, detector: Detector, classifier: Classifier,
                  settings: Settings, on_progress: Progress | None = None) -> dict:
    vcfg = settings.video
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    reader = VideoReader(source)
    stride = max(1, round(reader.fps / vcfg.process_fps))
    tracker = Tracker(settings.tracker)
    decisions = DecisionEngine(settings.decision)
    writer: VideoWriter | None = None
    detect_ms: list[float] = []
    classify_ms: list[float] = []
    banner: tuple[Event, float] | None = None
    frames = 0
    last_preview = 0.0
    started = time.perf_counter()
    labels: dict[int, tuple[str, str | None, bool]] = {}

    def save_crop(event: Event) -> None:
        belief = decisions.beliefs.get(event.track_id)
        if belief is not None and belief.best_crop is not None:
            name = f"{len(decisions.events):04d}_{event.kind}.jpg"
            cv2.imwrite(str(crops_dir / name), belief.best_crop)
            event.crop = name

    log_file = (out_dir / "detections.csv").open("w", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    log.writerow(["time_s", "frame", "track_id", "sign", "frame_confidence", "fused_confidence",
                  "x1", "y1", "x2", "y2", "detector_score", "detector_family"])
    try:
        for frame in reader:
            t = frames / reader.fps
            if writer is None:
                h, w = frame.shape[:2]
                out_w, out_h = output_size(w, h, vcfg.output_height)
                writer = VideoWriter(out_dir / "annotated.mp4", out_w, out_h, reader.fps)
                box_scale = out_w / w
                unit = out_h / 720 * 1.1

            if frames % stride == 0:
                tick = time.perf_counter()
                detections = detector.detect(frame)
                detect_ms.append((time.perf_counter() - tick) * 1000)

                live, ended = tracker.update(detections, t)
                matched = [tr for tr in live if tr.detection is not None]
                crops = [pad_crop(frame, tr.detection.box, vcfg.crop_padding) for tr in matched]
                crops_ok = [(tr, c) for tr, c in zip(matched, crops) if c.size]
                tick = time.perf_counter()
                probabilities = classifier.classify([c for _, c in crops_ok])
                if crops_ok:
                    classify_ms.append((time.perf_counter() - tick) * 1000 / len(crops_ok))

                for (track, crop), probs in zip(crops_ok, probabilities):
                    det = track.detection
                    event = decisions.observe(track.id, track.first_seen, probs, det, crop, t, frames)
                    if event is not None:
                        save_crop(event)
                        if event.kind in ("alert", "correction"):
                            banner = (event, t + vcfg.banner_hold_s)
                    belief = decisions.beliefs[track.id]
                    cls, confidence = belief.top()
                    shown = belief.confirmed if belief.confirmed is not None else cls
                    labels[track.id] = (f"{SIGNS[shown].name} {confidence:.0%}"
                                        if belief.confirmed is not None else "Checking sign",
                                        SIGNS[shown].group, belief.confirmed is not None)
                    log.writerow([round(t, 3), frames, track.id, SIGNS[int(probs.argmax())].name,
                                  round(float(probs.max()), 4), round(confidence, 4),
                                  *(round(float(v), 1) for v in det.box), round(det.score, 3), det.group or ""])

                for track in ended:
                    _finish_track(decisions, track.id, frames, crops_dir)
                    labels.pop(track.id, None)

            canvas = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            for track in visible_tracks(tracker.tracks, labels, vcfg.min_hits_to_draw):
                box = np.clip(track.box, 0, [w, h, w, h]) * box_scale
                text, group, confirmed = labels[track.id]
                overlay.draw_track(canvas, box, text, group, confirmed, unit)
            overlay.draw_limit(canvas, decisions.current_limit, unit)
            if banner is not None:
                if t <= banner[1]:
                    overlay.draw_banner(canvas, banner[0].message, banner[0].severity, unit)
                else:
                    banner = None
            writer.write(canvas)
            frames += 1

            if on_progress is not None:
                now = time.perf_counter()
                if now - last_preview >= vcfg.preview_interval_s:
                    last_preview = now
                    fraction = frames / reader.frame_count if reader.frame_count > 0 else 0.0
                    on_progress(min(fraction, 0.99), canvas)

        if frames == 0:
            raise ValueError("This video has no readable frames.")
        for track in tracker.flush():
            _finish_track(decisions, track.id, frames, crops_dir)
        writer.close()
        writer = None
    finally:
        reader.close()
        log_file.close()
        if writer is not None:
            writer.abort()

    elapsed = time.perf_counter() - started
    duration = frames / reader.fps
    events = [asdict(e) for e in decisions.events]
    _write_events(out_dir, events)
    return {"duration_s": round(duration, 2), "source_fps": round(reader.fps, 2),
            "processed_every_nth_frame": stride,
            "metrics": _metrics(decisions.events, detect_ms, classify_ms, duration, elapsed)}


def _finish_track(decisions: DecisionEngine, track_id: int, frame: int, crops_dir: Path) -> None:
    belief = decisions.beliefs.get(track_id)
    crop = belief.best_crop if belief is not None else None
    event = decisions.track_ended(track_id, frame)
    if event is not None and crop is not None:
        event.crop = f"{len(decisions.events):04d}_review.jpg"
        cv2.imwrite(str(crops_dir / event.crop), crop)


def _metrics(events: list[Event], detect_ms: list[float], classify_ms: list[float],
             duration: float, elapsed: float) -> dict:
    alerts = [e for e in events if e.kind in ("alert", "repeat")]
    decide = [e.time - e.first_seen for e in alerts]
    warning = [e.last_seen - e.time for e in alerts if e.last_seen >= e.time]
    return {
        "alerts": sum(e.kind == "alert" for e in events),
        "corrections": sum(e.kind == "correction" for e in events),
        "repeats_suppressed": sum(e.kind == "repeat" for e in events),
        "unconfirmed": sum(e.kind == "review" for e in events),
        "detector": _percentiles(detect_ms),
        "classifier_per_crop": _percentiles(classify_ms),
        "processed_frames": len(detect_ms),
        "pipeline_fps": round(len(detect_ms) / elapsed, 1) if elapsed else None,
        "speed_vs_realtime": round(duration / elapsed, 2) if elapsed else None,
        "mean_time_to_confirm_s": round(float(np.mean(decide)), 2) if decide else None,
        "mean_warning_before_passing_s": round(float(np.mean(warning)), 2) if warning else None,
    }


def _write_events(out_dir: Path, events: list[dict]) -> None:
    (out_dir / "events.json").write_text(json.dumps(events, indent=1), encoding="utf-8")
    with (out_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["kind", "time", "frame", "track_id", "sign", "message", "severity", "confidence",
                  "first_seen", "last_seen", "limit_after", "votes"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(events)
