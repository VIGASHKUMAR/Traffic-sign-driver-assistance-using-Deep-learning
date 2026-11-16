"""What each of the 43 GTSRB classes means to a driver.

`group` uses the four GTSDB families, which is what the detector predicts. Comparing the
detector's family with the classifier's answer is a cheap independent check on both.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Effect(str, Enum):
    NONE = "none"
    SET_LIMIT = "set_limit"
    CLEAR_LIMIT = "clear_limit"


@dataclass(frozen=True)
class Sign:
    id: int
    name: str
    group: str          # prohibitory | danger | mandatory | other
    severity: str       # critical | warning | info
    message: str        # Shown to the driver.
    speech: str = ""    # Spoken aloud. Empty keeps the sign silent.
    effect: Effect = Effect.NONE
    limit: int | None = None


def _limit(i: int, kmh: int) -> Sign:
    return Sign(i, f"Speed limit {kmh} km/h", "prohibitory", "warning",
                f"Speed limit {kmh} km/h from now on",
                f"Speed limit {kmh} from now on.", Effect.SET_LIMIT, kmh)


def _hazard(i: int, name: str, message: str) -> Sign:
    return Sign(i, name, "danger", "warning", message, message + ".")


SIGNS: dict[int, Sign] = {s.id: s for s in [
    _limit(0, 20), _limit(1, 30), _limit(2, 50), _limit(3, 60), _limit(4, 70), _limit(5, 80),
    Sign(6, "End of 80 km/h limit", "other", "info", "80 km/h limit ended",
         "Speed limit ended.", Effect.CLEAR_LIMIT),
    _limit(7, 100), _limit(8, 120),
    Sign(9, "No overtaking", "prohibitory", "warning", "No overtaking", "No overtaking."),
    Sign(10, "No overtaking for trucks", "prohibitory", "info", "No overtaking for trucks over 3.5 t"),
    _hazard(11, "Junction with right of way", "Junction ahead, you have right of way"),
    Sign(12, "Priority road", "other", "info", "You are on a priority road"),
    Sign(13, "Give way", "other", "critical", "Give way ahead", "Give way ahead."),
    Sign(14, "Stop", "other", "critical", "Stop sign ahead", "Stop sign ahead. Prepare to stop."),
    Sign(15, "No vehicles", "prohibitory", "critical", "No vehicles allowed", "No vehicles allowed."),
    Sign(16, "No trucks", "prohibitory", "info", "No trucks over 3.5 t"),
    Sign(17, "No entry", "other", "critical", "No entry", "No entry. Do not proceed."),
    _hazard(18, "General danger", "Caution, danger ahead"),
    _hazard(19, "Bend to the left", "Dangerous bend to the left ahead"),
    _hazard(20, "Bend to the right", "Dangerous bend to the right ahead"),
    _hazard(21, "Double bend", "Double bend ahead"),
    _hazard(22, "Bumpy road", "Bumpy road ahead"),
    _hazard(23, "Slippery road", "Slippery road ahead"),
    _hazard(24, "Road narrows", "Road narrows ahead"),
    _hazard(25, "Road works", "Road works ahead"),
    _hazard(26, "Traffic signals", "Traffic signals ahead"),
    _hazard(27, "Pedestrians", "Pedestrians ahead"),
    _hazard(28, "Children", "Children ahead, slow down"),
    _hazard(29, "Cyclists", "Cyclists crossing ahead"),
    _hazard(30, "Ice or snow", "Risk of ice or snow ahead"),
    _hazard(31, "Wild animals", "Wild animals may cross ahead"),
    Sign(32, "End of all restrictions", "other", "info", "All restrictions ended",
         "All restrictions ended.", Effect.CLEAR_LIMIT),
    Sign(33, "Turn right ahead", "mandatory", "warning", "Turn right ahead", "Turn right ahead."),
    Sign(34, "Turn left ahead", "mandatory", "warning", "Turn left ahead", "Turn left ahead."),
    Sign(35, "Ahead only", "mandatory", "warning", "Ahead only", "Ahead only."),
    Sign(36, "Straight or right", "mandatory", "info", "Go straight or turn right"),
    Sign(37, "Straight or left", "mandatory", "info", "Go straight or turn left"),
    Sign(38, "Keep right", "mandatory", "info", "Keep right"),
    Sign(39, "Keep left", "mandatory", "info", "Keep left"),
    Sign(40, "Roundabout", "mandatory", "warning", "Roundabout ahead", "Roundabout ahead."),
    Sign(41, "End of no overtaking", "other", "info", "No overtaking ended"),
    Sign(42, "End of no overtaking for trucks", "other", "info", "No overtaking for trucks ended"),
]}

KNOWN_GROUPS = {"prohibitory", "danger", "mandatory", "other"}
