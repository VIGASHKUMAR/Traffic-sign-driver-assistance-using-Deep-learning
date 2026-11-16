"""Follow each physical sign across frames.

A sign grows and slides towards the image edge as the car approaches, and at the processed
frame rate consecutive boxes may barely overlap. So each track keeps a constant-velocity
estimate (an alpha-beta filter), and matching scores overlap plus distance to the predicted box.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .config import TrackerConfig
from .types import Detection


def _to_state(box: np.ndarray) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2,
                     box[2] - box[0], box[3] - box[1]], dtype=np.float64)


def _to_box(s: np.ndarray) -> np.ndarray:
    return np.array([s[0] - s[2] / 2, s[1] - s[3] / 2, s[0] + s[2] / 2, s[1] + s[3] / 2])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def match_score(predicted: np.ndarray, detected: np.ndarray) -> float:
    pc = (predicted[:2] + predicted[2:]) / 2
    dc = (detected[:2] + detected[2:]) / 2
    side = max(predicted[2] - predicted[0], predicted[3] - predicted[1],
               detected[2] - detected[0], detected[3] - detected[1])
    gate = 1.5 * side
    distance = float(np.hypot(*(pc - dc)))
    if distance > gate:
        return 0.0
    return iou(predicted, detected) + 0.5 * (1 - distance / gate)


@dataclass
class Track:
    id: int
    state: np.ndarray
    last_time: float
    first_seen: float
    last_seen: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    hits: int = 1
    detection: Detection | None = None     # The match from this frame, or None if coasting.
    families: Counter = field(default_factory=Counter)

    @property
    def family(self) -> str | None:
        return self.families.most_common(1)[0][0] if self.families else None

    @property
    def box(self) -> np.ndarray:
        return _to_box(self.state)

    def predicted(self, t: float) -> np.ndarray:
        return self.state + self.velocity * (t - self.last_time)


class Tracker:
    def __init__(self, config: TrackerConfig):
        self.config = config
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, detections: list[Detection], t: float) -> tuple[list[Track], list[Track]]:
        """Advance to time `t`. Returns (live tracks, tracks that just ended)."""
        predictions = [_to_box(tr.predicted(t)) for tr in self.tracks]
        # Same-family pairs go first: stacked signs sit so close that position alone can swap them.
        # Other pairs still match afterwards, so one flickering family label cannot break a track.
        pairs = sorted(((self._same_family(self.tracks[ti], d), match_score(p, d.box), ti, di)
                        for ti, p in enumerate(predictions) for di, d in enumerate(detections)),
                       reverse=True)
        used_tracks, used_dets = set(), set()
        for tr in self.tracks:
            tr.detection = None
        for _, score, ti, di in pairs:
            if score < self.config.min_match_score or ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            self._correct(self.tracks[ti], detections[di], t)
        for di, det in enumerate(detections):
            if di not in used_dets:
                self.tracks.append(Track(self._next_id, _to_state(det.box), t, t, t, detection=det,
                                         families=Counter([det.group] if det.group else [])))
                self._next_id += 1

        live, ended = [], []
        for tr in self.tracks:
            (ended if t - tr.last_seen > self.config.max_missed_s else live).append(tr)
        self.tracks = live
        return live, ended

    @staticmethod
    def _same_family(track: Track, detection: Detection) -> bool:
        return bool(track.family and detection.group) and track.family == detection.group

    def flush(self) -> list[Track]:
        ended, self.tracks = self.tracks, []
        return ended

    def _correct(self, track: Track, detection: Detection, t: float) -> None:
        dt = max(t - track.last_time, 1e-3)
        predicted = track.state + track.velocity * dt
        residual = _to_state(detection.box) - predicted
        track.state = predicted + self.config.alpha * residual
        track.velocity = track.velocity + self.config.beta * residual / dt
        track.last_time = track.last_seen = t
        track.hits += 1
        track.detection = detection
        if detection.group:
            track.families[detection.group] += 1
