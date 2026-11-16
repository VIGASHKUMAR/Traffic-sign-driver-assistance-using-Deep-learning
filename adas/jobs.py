"""Store drives on disk and process them one at a time.

A single worker keeps CPU inference predictable on a laptop. Each drive is a folder holding its
own status file, so history survives a restart and no database is needed.
"""
from __future__ import annotations

import json
import logging
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import cv2

from .config import Settings
from .models import ModelBundle
from .pipeline import process_video

log = logging.getLogger(__name__)
ID_PATTERN = re.compile(r"^[0-9a-f]{12}$")


class DriveStore:
    def __init__(self, settings: Settings, load_bundle: Callable[[], ModelBundle]):
        self.settings = settings
        self.root = settings.data_dir.resolve() / "drives"   # Flask resolves relative paths against the package.
        self.root.mkdir(parents=True, exist_ok=True)
        self._load_bundle = load_bundle
        self._bundle: ModelBundle | None = None
        self._queue: queue.Queue[str] = queue.Queue()
        self._previews: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._mark_interrupted()
        threading.Thread(target=self._work, daemon=True, name="drive-worker").start()

    def path(self, drive_id: str) -> Path | None:
        if not ID_PATTERN.match(drive_id):
            return None
        folder = self.root / drive_id
        return folder if folder.is_dir() else None

    def create(self, filename: str, save_upload: Callable[[Path], None]) -> dict:
        drive_id = uuid.uuid4().hex[:12]
        folder = self.root / drive_id
        folder.mkdir()
        source = folder / f"source{Path(filename).suffix.lower()}"
        save_upload(source)
        drive = {"id": drive_id, "name": Path(filename).name, "source": source.name,
                 "status": "queued", "progress": 0.0, "created": time.time(), "error": None}
        self._save(drive)
        self._queue.put(drive_id)
        return drive

    def get(self, drive_id: str) -> dict | None:
        folder = self.path(drive_id)
        if folder is None:
            return None
        with self._lock:
            return json.loads((folder / "drive.json").read_text(encoding="utf-8"))

    def list(self) -> list[dict]:
        drives = (self.get(p.name) for p in self.root.iterdir() if p.is_dir() and (p / "drive.json").exists())
        return sorted(drives, key=lambda d: d["created"], reverse=True)

    def events(self, drive_id: str) -> list[dict]:
        folder = self.path(drive_id)
        file = folder / "events.json" if folder else None
        return json.loads(file.read_text(encoding="utf-8")) if file and file.exists() else []

    def preview(self, drive_id: str) -> bytes | None:
        return self._previews.get(drive_id)

    def delete(self, drive_id: str) -> bool:
        drive = self.get(drive_id)
        if drive is None or drive["status"] in ("queued", "processing"):
            return False
        shutil.rmtree(self.root / drive_id)
        return True

    def _save(self, drive: dict) -> None:
        folder = self.root / drive["id"]
        temporary = folder / "drive.json.tmp"
        with self._lock:
            temporary.write_text(json.dumps(drive, indent=1), encoding="utf-8")
            temporary.replace(folder / "drive.json")

    def _mark_interrupted(self) -> None:
        for drive in self.list():
            if drive["status"] in ("queued", "processing"):
                drive.update(status="failed", error="The app stopped before this video finished. Upload it again.")
                self._save(drive)

    def _work(self) -> None:
        while True:
            drive_id = self._queue.get()
            drive = self.get(drive_id)
            try:
                drive.update(status="processing")
                self._save(drive)
                if self._bundle is None:
                    self._bundle = self._load_bundle()

                def report(fraction: float, frame) -> None:
                    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        self._previews[drive_id] = jpeg.tobytes()
                    drive["progress"] = round(fraction, 3)
                    self._save(drive)

                folder = self.root / drive_id
                result = process_video(folder / drive["source"], folder, self._bundle.detector,
                                       self._bundle.classifier, self.settings, report)
                drive.update(status="done", progress=1.0, models=self._bundle.manifest.get("version"), **result)
            except ValueError as error:     # Includes VideoError: the file is the problem.
                drive.update(status="failed", error=str(error))
            except Exception:
                log.exception("Processing failed for %s", drive_id)
                drive.update(status="failed", error="Processing stopped on an internal error. See the server log.")
            finally:
                self._previews.pop(drive_id, None)
                self._save(drive)
