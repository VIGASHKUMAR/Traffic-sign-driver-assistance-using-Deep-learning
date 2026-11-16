"""Turn noisy per-frame predictions into a small number of alerts a driver can trust.

A frame votes with its calibrated log-probabilities, weighted by crop size because near signs
are more legible. The weighted *mean* is used rather than the sum: consecutive frames of one sign
are highly correlated, and summing would treat them as independent evidence and overstate certainty.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DecisionConfig
from .signs import SIGNS, Effect, Sign
from .types import Detection


@dataclass
class Belief:
    """Everything known about the sign behind one track."""
    track_id: int
    first_seen: float
    log_sum: np.ndarray = field(default_factory=lambda: np.zeros(43))
    class_weight: np.ndarray = field(default_factory=lambda: np.zeros(43))
    weight: float = 0.0
    votes: int = 0
    group_votes: int = 0
    group_matches: int = 0
    max_side: float = 0.0
    last_seen: float = 0.0
    best_crop: np.ndarray | None = None
    confirmed: int | None = None
    confirmed_at_votes: int = 0

    def add(self, probs: np.ndarray, detection: Detection, crop: np.ndarray, t: float,
            full_side: int) -> None:
        side = float(min(detection.box[2] - detection.box[0], detection.box[3] - detection.box[1]))
        w = float(np.clip(side / full_side, 0.2, 1.0))
        top = int(probs.argmax())
        self.log_sum += w * np.log(np.clip(probs, 1e-9, 1.0))
        self.class_weight[top] += w
        self.weight += w
        self.votes += 1
        self.last_seen = t
        if detection.group is not None:
            self.group_votes += 1
            self.group_matches += SIGNS[top].group == detection.group
        if side >= self.max_side:
            self.max_side = side
            self.best_crop = crop

    def posterior(self) -> np.ndarray:
        if self.weight == 0:
            return np.full(43, 1 / 43)
        mean = self.log_sum / self.weight
        mean -= mean.max()
        p = np.exp(mean)
        return p / p.sum()

    def group_agreement(self) -> float:
        return self.group_matches / self.group_votes if self.group_votes else 1.0

    def top(self) -> tuple[int, float]:
        p = self.posterior()
        i = int(p.argmax())
        return i, float(p[i])

    def qualifies(self, cfg: DecisionConfig) -> bool:
        cls, confidence = self.top()
        speed = SIGNS[cls].effect is Effect.SET_LIMIT
        return (self.votes >= cfg.min_votes
                and self.max_side >= (cfg.speed_min_side_px if speed else cfg.min_side_px)
                and confidence >= (cfg.speed_min_confidence if speed else cfg.min_confidence)
                and self.class_weight[cls] / self.weight >= cfg.min_agreement
                and self.group_agreement() >= cfg.min_group_agreement)


@dataclass
class Event:
    kind: str                   # alert | correction | repeat | review
    time: float
    frame: int
    track_id: int
    sign_id: int
    sign: str
    message: str
    speech: str
    severity: str
    confidence: float
    first_seen: float
    last_seen: float
    limit_after: int | None
    votes: int
    crop: str | None = None
    alternatives: list[dict] = field(default_factory=list)


class DecisionEngine:
    def __init__(self, config: DecisionConfig):
        self.cfg = config
        self.beliefs: dict[int, Belief] = {}
        self.current_limit: int | None = None
        self.events: list[Event] = []
        self._last_alert: dict[int, float] = {}

    def observe(self, track_id: int, first_seen: float, probs: np.ndarray, detection: Detection,
                crop: np.ndarray, t: float, frame: int) -> Event | None:
        belief = self.beliefs.setdefault(track_id, Belief(track_id, first_seen))
        belief.add(probs, detection, crop, t, self.cfg.weight_full_side_px)
        if belief.confirmed is None:
            if not belief.qualifies(self.cfg):
                return None
            return self._confirm(belief, t, frame)
        return self._maybe_correct(belief, t, frame)

    def track_ended(self, track_id: int, frame: int) -> Event | None:
        """Tracks that never qualified are the most useful samples to send for review."""
        belief = self.beliefs.pop(track_id, None)
        if belief is None:
            return None
        for event in self.events:
            if event.track_id == track_id and event.kind != "review":
                event.last_seen = belief.last_seen
        if belief.confirmed is not None or belief.votes < self.cfg.review_min_votes:
            return None
        cls, confidence = belief.top()
        posterior = belief.posterior()
        best = np.argsort(posterior)[::-1][:3]
        event = self._event("review", belief, SIGNS[cls], confidence, belief.last_seen, frame)
        event.message = f"Unconfirmed, possibly {SIGNS[cls].name}"
        event.speech = ""
        event.alternatives = [{"sign": SIGNS[int(i)].name, "confidence": round(float(posterior[i]), 3)}
                              for i in best]
        self.events.append(event)
        return event

    def _confirm(self, belief: Belief, t: float, frame: int) -> Event:
        cls, confidence = belief.top()
        belief.confirmed = cls
        belief.confirmed_at_votes = belief.votes
        sign = SIGNS[cls]
        last = self._last_alert.get(cls)
        duplicate = last is not None and t - last < self.cfg.repeat_cooldown_s
        unchanged_limit = sign.effect is Effect.SET_LIMIT and sign.limit == self.current_limit
        self._apply(sign)
        self._last_alert[cls] = t
        event = self._event("repeat" if duplicate or unchanged_limit else "alert",
                            belief, sign, confidence, t, frame)
        if event.kind == "repeat":
            event.speech = ""
        self.events.append(event)
        return event

    def _maybe_correct(self, belief: Belief, t: float, frame: int) -> Event | None:
        cls, confidence = belief.top()
        enough_new_votes = belief.votes - belief.confirmed_at_votes >= self.cfg.correction_margin_votes
        if cls == belief.confirmed or not enough_new_votes or confidence < self.cfg.correction_confidence:
            return None
        previous = SIGNS[belief.confirmed]
        sign = SIGNS[cls]
        belief.confirmed = cls
        belief.confirmed_at_votes = belief.votes
        self._apply(sign)
        self._last_alert[cls] = t
        event = self._event("correction", belief, sign, confidence, t, frame)
        event.message = f"Correction: {sign.message}"
        event.speech = f"Correction. {sign.speech or sign.message}"
        event.alternatives = [{"sign": previous.name, "confidence": None}]
        self.events.append(event)
        return event

    def _apply(self, sign: Sign) -> None:
        if sign.effect is Effect.SET_LIMIT:
            self.current_limit = sign.limit
        elif sign.effect is Effect.CLEAR_LIMIT:
            self.current_limit = None

    def _event(self, kind: str, belief: Belief, sign: Sign, confidence: float, t: float,
               frame: int) -> Event:
        return Event(kind, round(t, 3), frame, belief.track_id, sign.id, sign.name, sign.message,
                     sign.speech, sign.severity, round(confidence, 4), round(belief.first_seen, 3),
                     round(belief.last_seen, 3), self.current_limit, belief.votes)
