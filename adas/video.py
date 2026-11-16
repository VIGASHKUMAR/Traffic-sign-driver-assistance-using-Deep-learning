"""Decode with OpenCV, encode with a bundled ffmpeg.

OpenCV's own MP4 writers produce files browsers will not play. Piping frames to ffmpeg gives
H.264 with faststart, and imageio-ffmpeg ships the binary, so nothing needs installing on Windows.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np


class VideoError(ValueError):
    """The uploaded file cannot be read as a video."""


class VideoReader:
    def __init__(self, path: Path):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise VideoError("This file could not be opened as a video. Try an MP4 or MOV file.")
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 30.0
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self):
        while True:
            ok, frame = self.capture.read()
            if not ok:
                return
            yield frame

    def close(self) -> None:
        self.capture.release()


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float):
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        _, stderr = self.process.communicate()
        if self.process.returncode:
            raise RuntimeError(f"ffmpeg failed: {stderr.decode(errors='replace')[-300:]}")

    def abort(self) -> None:
        self.process.kill()
        self.process.wait()


def output_size(width: int, height: int, max_height: int) -> tuple[int, int]:
    """Cap the height and keep both sides even, as yuv420p requires."""
    scale = min(1.0, max_height / height)
    return (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2)
