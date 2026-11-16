"""Every tunable of the system, in one place, with the reason it exists."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class TrackerConfig:
    max_missed_s: float = 0.5        # Bridges short detector dropouts (blur, a passing car).
    min_match_score: float = 0.05    # Below this, a detection starts a new track.
    alpha: float = 0.65              # Trust in the new measurement over the prediction.
    beta: float = 0.25               # How quickly the velocity estimate adapts.


@dataclass(frozen=True)
class DecisionConfig:
    min_votes: int = 3                     # Single-frame detections never reach the driver.
    min_side_px: int = 16                  # Crops smaller than this hold no readable detail.
    min_confidence: float = 0.80           # Fused, calibrated confidence needed to alert.
    speed_min_confidence: float = 0.90     # 30 vs 80 is the costliest confusion, so ask for more.
    speed_min_side_px: int = 24            # Digits need more pixels than a pictogram.
    min_agreement: float = 0.60            # Share of evidence that must back the winning class.
    min_group_agreement: float = 0.50      # Detector and classifier must agree on sign family.
    correction_margin_votes: int = 4       # New votes required before a confirmed sign may change.
    correction_confidence: float = 0.90    # Confidence the replacement class must reach.
    repeat_cooldown_s: float = 12.0        # Repeated signs on both road sides make one alert.
    review_min_votes: int = 3              # Shorter unconfirmed tracks are treated as noise.
    weight_full_side_px: int = 64          # Crops this large get full weight in the vote.


@dataclass(frozen=True)
class VideoConfig:
    process_fps: float = 15.0              # Signs change slowly; detector work above this is waste.
    output_height: int = 720               # The annotated video is capped, detection is not.
    crop_padding: float = 0.10             # GTSRB crops keep a margin, so detector boxes need one.
    min_hits_to_draw: int = 3              # One-frame detections are mostly noise, so hide them.
    preview_interval_s: float = 0.5
    banner_hold_s: float = 4.0


@dataclass(frozen=True)
class Settings:
    models_dir: Path = field(default_factory=lambda: Path(os.environ.get("ADAS_MODELS", ROOT / "models")))
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("ADAS_DATA", ROOT / "data")))
    max_upload_mb: int = 2048
    allowed_extensions: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
