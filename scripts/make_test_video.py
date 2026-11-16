"""Generate a simulated German drive to check the app end to end.

It is drawn, not filmed, so it proves the pipeline runs. It says nothing about real-road accuracy.
Usage: python scripts/make_test_video.py output.mp4
"""
import math
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
HORIZON, FOCAL, CAMERA_HEIGHT = 300, 900.0, 1.2
SPEED = 14.0    # Metres per second, about 50 km/h.
SIGN_DIAMETER = 0.75
RED, BLACK, WHITE = (193, 18, 28), (20, 20, 20), (244, 243, 238)


def font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("bahnschrift.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def speed_sign(limit: int) -> np.ndarray:
    image = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((6, 6, 506, 506), fill=WHITE)
    draw.ellipse((22, 22, 490, 490), fill=RED)
    draw.ellipse((88, 88, 424, 424), fill=WHITE)
    size = 210 if limit < 100 else 165
    draw.text((256, 256), str(limit), font=font(size), fill=BLACK, anchor="mm")
    return np.array(image)


def bend_sign() -> np.ndarray:
    image = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.polygon([(256, 20), (500, 470), (12, 470)], fill=WHITE)
    draw.polygon([(256, 62), (458, 444), (54, 444)], fill=RED)
    draw.polygon([(256, 142), (392, 402), (120, 402)], fill=WHITE)
    points = [(292, 382), (292, 310), (252, 275), (214, 250)]
    draw.line(points, fill=BLACK, width=26, joint="curve")
    draw.polygon([(190, 232), (246, 222), (222, 280)], fill=BLACK)
    return np.array(image)


def scenery(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    band = np.zeros((130, W * 3, 3), np.uint8)
    band[:] = (70, 100, 60)
    for _ in range(900):
        x, y = int(rng.integers(0, W * 3)), int(rng.integers(0, 130))
        green = int(rng.integers(60, 135))
        cv2.circle(band, (x, y), int(rng.integers(8, 34)), (int(green * 1.25), green, int(green * .55)), -1)
    return band[:, :, ::-1]


def background(t: float, trees: np.ndarray) -> np.ndarray:
    frame = np.zeros((H, W, 3), np.uint8)
    for y in range(HORIZON):
        mix = y / HORIZON
        frame[y] = (int(205 - 45 * mix), int(180 - 10 * mix), int(135 + 45 * mix))     # BGR sky.
    frame[HORIZON:] = (70, 115, 90)
    shift = int(t * 18) % W
    frame[HORIZON - 110:HORIZON + 20] = trees[:, shift:shift + W]
    road = np.array([[W // 2 - 22, HORIZON], [W // 2 + 22, HORIZON], [W + 520, H], [-520, H]])
    cv2.fillConvexPoly(frame, road, (72, 74, 76))
    distance = t * SPEED
    for z in np.arange(5 - distance % 9, 150, 9):
        if z < 3:
            continue
        y1, y2 = [int(HORIZON + FOCAL * CAMERA_HEIGHT / d) for d in (z + 3, z)]
        half = max(1, int(FOCAL * .07 / z))
        cv2.rectangle(frame, (W // 2 - half, y1), (W // 2 + half, min(y2, H - 1)), (235, 235, 235), -1)
    return frame


def place(frame: np.ndarray, sign: np.ndarray, side_m: float, z: float) -> None:
    x = int(W / 2 + FOCAL * side_m / z)
    size = int(FOCAL * SIGN_DIAMETER / z)
    top = int(HORIZON + FOCAL * (CAMERA_HEIGHT - 2.8) / z)
    pole_end = int(HORIZON + FOCAL * CAMERA_HEIGHT / z)
    if size < 4 or x > W + size:
        return
    cv2.line(frame, (x, top + size), (x, min(pole_end, H - 1)), (120, 120, 120), max(1, int(FOCAL * .06 / z)))
    small = cv2.resize(sign, (size, size), interpolation=cv2.INTER_AREA)
    x1, y1 = x - size // 2, top
    x2, y2 = min(x1 + size, W), min(y1 + size, H)
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        return
    patch = small[:y2 - y1, :x2 - x1]
    alpha = patch[:, :, 3:4] / 255.0
    frame[y1:y2, x1:x2] = (patch[:, :, 2::-1] * alpha + frame[y1:y2, x1:x2] * (1 - alpha)).astype(np.uint8)


def main(output: Path) -> None:
    seconds = 48
    events = [(5, speed_sign(50), 5.0), (14, bend_sign(), 5.0), (23, speed_sign(30), 5.0),
              (32, speed_sign(80), -5.0), (41, speed_sign(50), 5.0)]    # (time reached, sign, metres from centre)
    trees = scenery()
    rng = np.random.default_rng(1)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    for i in range(seconds * FPS):
        t = i / FPS
        frame = background(t, trees)
        for reached, sign, side in events:
            z = (reached - t) * SPEED
            if 4.5 < z < 130:
                place(frame, sign, side, z)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.7)
        noise = rng.normal(0, 3, frame.shape)
        encoder.stdin.write(np.clip(frame + noise, 0, 255).astype(np.uint8).tobytes())
    encoder.stdin.close()
    encoder.wait()


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic_german_drive.mp4"))
