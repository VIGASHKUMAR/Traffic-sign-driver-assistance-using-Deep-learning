"""End to end through HTTP, with stand-in models and a generated video."""
import io
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from adas.config import Settings
from adas.models import ModelBundle
from adas.types import Detection
from adas.web import create_app
from helpers import probs


class RedDiscDetector:
    def detect(self, frame):
        red = (frame[:, :, 2] > 150) & (frame[:, :, 1] < 80)
        ys, xs = np.nonzero(red)
        if len(xs) < 20:
            return []
        return [Detection(np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32), 0.9, "prohibitory")]


class ThirtyClassifier:
    def classify(self, crops):
        return np.stack([probs(1, 0.99) for _ in crops]) if crops else np.zeros((0, 43))


def make_video(path: Path, seconds=2.0, fps=30):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for i in range(int(seconds * fps)):
        frame = np.full((360, 640, 3), 90, np.uint8)
        radius = 10 + i // 2
        cv2.circle(frame, (320 + i * 2, 120), radius, (0, 0, 220), -1)
        writer.write(frame)
    writer.release()


@pytest.fixture
def client(tmp_path):
    settings = replace(Settings(), data_dir=tmp_path / "data")
    bundle = ModelBundle(RedDiscDetector(), ThirtyClassifier(), {"version": "test"})
    app = create_app(settings, load_bundle=lambda: bundle, models_ready=lambda: True)
    return app.test_client()


def wait_done(client, drive_id, timeout=40):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/drives/{drive_id}").get_json()
        if body["drive"]["status"] in ("done", "failed"):
            return body
        time.sleep(0.1)
    raise AssertionError("processing timed out")


def test_upload_to_alert(client, tmp_path):
    source = tmp_path / "clip.mp4"
    make_video(source)
    response = client.post("/api/drives", data={"video": (source.open("rb"), "clip.mp4")},
                           content_type="multipart/form-data")
    assert response.status_code == 202
    drive_id = response.get_json()["id"]
    body = wait_done(client, drive_id)
    assert body["drive"]["status"] == "done", body["drive"]["error"]
    alerts = [e for e in body["events"] if e["kind"] == "alert"]
    assert [a["message"] for a in alerts] == ["Speed limit 30 km/h from now on"]
    assert alerts[0]["limit_after"] == 30
    assert body["drive"]["metrics"]["processed_frames"] > 0

    video = client.get(f"/api/drives/{drive_id}/video")
    assert video.status_code == 200 and video.data[4:8] == b"ftyp"
    partial = client.get(f"/api/drives/{drive_id}/video", headers={"Range": "bytes=0-99"})
    assert partial.status_code == 206 and len(partial.data) == 100
    assert client.get(f"/api/drives/{drive_id}/crops/{alerts[0]['crop']}").status_code == 200
    assert b"limit_after" in client.get(f"/api/drives/{drive_id}/events.csv").data
    assert client.get(f"/drive/{drive_id}").status_code == 200
    assert b"clip.mp4" in client.get("/").data

    assert client.delete(f"/api/drives/{drive_id}").status_code == 204
    assert client.get(f"/api/drives/{drive_id}").status_code == 404


def test_relative_data_folder_still_serves_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = replace(Settings(), data_dir=Path("relative"))
    bundle = ModelBundle(RedDiscDetector(), ThirtyClassifier(), {"version": "test"})
    client = create_app(settings, load_bundle=lambda: bundle, models_ready=lambda: True).test_client()
    source = tmp_path / "clip.mp4"
    make_video(source, seconds=1)
    drive_id = client.post("/api/drives", data={"video": (source.open("rb"), "clip.mp4")},
                           content_type="multipart/form-data").get_json()["id"]
    wait_done(client, drive_id)
    assert client.get(f"/api/drives/{drive_id}/video").status_code == 200


def test_rejects_wrong_type_and_missing_file(client):
    bad = client.post("/api/drives", data={"video": (io.BytesIO(b"x"), "notes.txt")},
                      content_type="multipart/form-data")
    assert bad.status_code == 400
    assert client.post("/api/drives").status_code == 400


def test_corrupt_video_fails_with_a_clear_message(client):
    response = client.post("/api/drives", data={"video": (io.BytesIO(b"not a video"), "x.mp4")},
                           content_type="multipart/form-data")
    body = wait_done(client, response.get_json()["id"])
    assert body["drive"]["status"] == "failed"
    assert "video" in body["drive"]["error"]


def test_path_tricks_are_404(client):
    assert client.get("/api/drives/..%2F..%2Fetc").status_code == 404
    assert client.get("/api/drives/abc/video").status_code == 404


def test_missing_models_are_reported_not_a_crash(tmp_path):
    settings = replace(Settings(), data_dir=tmp_path / "d", models_dir=tmp_path / "none")
    client = create_app(settings).test_client()
    assert b"models are not installed" in client.get("/").data
    assert client.get("/health").get_json()["status"] == "models_missing"
    assert client.post("/api/drives").status_code == 503
