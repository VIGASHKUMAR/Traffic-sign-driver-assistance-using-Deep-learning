"""HTTP layer: pages, upload and the JSON the player needs."""
from __future__ import annotations

from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from .config import Settings
from .jobs import DriveStore
from .models import ModelsMissing, load_manifest, load_models


def create_app(settings: Settings | None = None, load_bundle=None, models_ready=None) -> Flask:
    settings = settings or Settings()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    store = DriveStore(settings, load_bundle or (lambda: load_models(settings.models_dir)))

    def model_problem() -> str | None:
        if models_ready is not None:
            return None if models_ready() else "Models are not available."
        try:
            load_manifest(settings.models_dir)
            return None
        except (ModelsMissing, KeyError, ValueError) as error:
            return str(error)

    def folder_or_404(drive_id: str) -> Path:
        folder = store.path(drive_id)
        if folder is None:
            abort(404)
        return folder

    @app.get("/")
    def home():
        return render_template("home.html", problem=model_problem(), drives=store.list(),
                               extensions=",".join(settings.allowed_extensions))

    @app.get("/drive/<drive_id>")
    def drive_page(drive_id: str):
        drive = store.get(drive_id)
        if drive is None:
            abort(404)
        return render_template("drive.html", drive=drive)

    @app.get("/health")
    def health():
        problem = model_problem()
        return jsonify(status="ok" if problem is None else "models_missing", detail=problem)

    @app.post("/api/drives")
    def create_drive():
        problem = model_problem()
        if problem:
            return jsonify(error=problem), 503
        try:
            upload = request.files.get("video")
        except RequestEntityTooLarge:
            return jsonify(error=f"This file is over the {settings.max_upload_mb} MB limit."), 413
        if upload is None or not upload.filename:
            return jsonify(error="Choose a video file to upload."), 400
        if Path(upload.filename).suffix.lower() not in settings.allowed_extensions:
            allowed = ", ".join(e.lstrip(".").upper() for e in settings.allowed_extensions)
            return jsonify(error=f"Use one of these video types: {allowed}."), 400
        return jsonify(store.create(upload.filename, upload.save)), 202

    @app.get("/api/drives/<drive_id>")
    def get_drive(drive_id: str):
        drive = store.get(drive_id)
        if drive is None:
            abort(404)
        return jsonify(drive=drive, events=store.events(drive_id) if drive["status"] == "done" else [])

    @app.delete("/api/drives/<drive_id>")
    def delete_drive(drive_id: str):
        folder_or_404(drive_id)
        if not store.delete(drive_id):
            return jsonify(error="This video is still being processed."), 409
        return "", 204

    @app.get("/api/drives/<drive_id>/preview.jpg")
    def preview(drive_id: str):
        folder_or_404(drive_id)
        jpeg = store.preview(drive_id)
        if jpeg is None:
            return "", 204
        return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/drives/<drive_id>/video")
    def video(drive_id: str):
        return send_from_directory(folder_or_404(drive_id), "annotated.mp4", conditional=True,
                                   download_name="annotated.mp4")

    @app.get("/api/drives/<drive_id>/events.csv")
    def events_csv(drive_id: str):
        return send_from_directory(folder_or_404(drive_id), "events.csv", as_attachment=True,
                                   download_name=f"alerts-{drive_id}.csv")

    @app.get("/api/drives/<drive_id>/detections.csv")
    def detections_csv(drive_id: str):
        return send_from_directory(folder_or_404(drive_id), "detections.csv", as_attachment=True,
                                   download_name=f"detections-{drive_id}.csv")

    @app.get("/api/drives/<drive_id>/crops/<name>")
    def crop(drive_id: str, name: str):
        return send_from_directory(folder_or_404(drive_id) / "crops", name)

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"This file is over the {settings.max_upload_mb} MB limit."), 413

    return app
