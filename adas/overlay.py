"""Burn boxes, the limit and the active alert into the video, so a downloaded file stands alone."""
from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_DUPLEX
RED, BLUE, AMBER, WHITE, GREY, BLACK = (28, 18, 193), (162, 78, 11), (0, 181, 247), (255, 255, 255), (170, 170, 170), (20, 20, 20)
GROUP_COLOR = {"prohibitory": RED, "danger": AMBER, "mandatory": BLUE, "other": WHITE}


def draw_track(frame: np.ndarray, box: np.ndarray, label: str, group: str | None,
               confirmed: bool, unit: float) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    color = GROUP_COLOR.get(group, GREY) if confirmed else GREY
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, round(2 * unit)), cv2.LINE_AA)
    scale, thickness = 0.5 * unit, max(1, round(unit))
    (tw, th), base = cv2.getTextSize(label, FONT, scale, thickness)
    top = y1 - th - base - 6 if y1 - th - base - 6 > 0 else y2
    x1 = min(x1, frame.shape[1] - tw - 8)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + base + 6), color, -1)
    ink = BLACK if color in (WHITE, AMBER, GREY) else WHITE
    cv2.putText(frame, label, (x1 + 4, top + th + 3), FONT, scale, ink, thickness, cv2.LINE_AA)


def draw_limit(frame: np.ndarray, limit: int | None, unit: float) -> None:
    if limit is None:
        return
    radius = round(44 * unit)
    center = (frame.shape[1] - radius - round(16 * unit), radius + round(16 * unit))
    cv2.circle(frame, center, radius, WHITE, -1, cv2.LINE_AA)
    cv2.circle(frame, center, round(radius * 0.84), RED, round(radius * 0.26), cv2.LINE_AA)
    text, scale, thickness = str(limit), 0.95 * unit, max(2, round(2 * unit))
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(frame, text, (center[0] - tw // 2, center[1] + th // 2), FONT, scale, BLACK, thickness, cv2.LINE_AA)


def draw_banner(frame: np.ndarray, message: str, severity: str, unit: float) -> None:
    h, w = frame.shape[:2]
    bar = round(52 * unit)
    color = {"critical": RED, "warning": AMBER}.get(severity, WHITE)
    cv2.rectangle(frame, (0, h - bar), (w, h), color, -1)
    scale, thickness = 0.75 * unit, max(1, round(1.5 * unit))
    ink = WHITE if severity == "critical" else BLACK
    (tw, th), _ = cv2.getTextSize(message, FONT, scale, thickness)
    cv2.putText(frame, message, ((w - tw) // 2, h - (bar - th) // 2), FONT, scale, ink, thickness, cv2.LINE_AA)
