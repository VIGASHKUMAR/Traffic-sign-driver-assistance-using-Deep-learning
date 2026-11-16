# Sign Assist: traffic sign driver assistance

Upload dashcam footage. The app boxes each traffic sign, identifies it, follows it across frames, and warns the driver out loud once it is sure: "Speed limit 30 from now on", "Dangerous bend to the left ahead". The screen keeps showing the current limit.

This grew out of my GTSRB classification project. That Custom CNN is still the part that reads the sign.

```
video → YOLOv8n finds signs → Custom CNN names them → tracker follows each sign
      → frames are combined into one calibrated decision → alert, or hold back for review
      → annotated video, spoken alerts, event log
```

## Set up

**1. Train the models once on Kaggle.**
Create a Kaggle notebook from `notebooks/train_and_export.ipynb`, follow the instructions at its top, and press **Run All** with the tab open. Download `models.zip` from `/kaggle/working` and unzip it into `models/`. Image loading prints its progress and time left. You should end up with `models/manifest.json`, `models/detector.onnx` and `models/classifier.onnx`.

**2. Install and run (Windows, Python 3.10 to 3.13).**

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

Open http://127.0.0.1:8000 and upload a video. TensorFlow and PyTorch are not needed to run the app, because both models run on ONNX Runtime.

**Choosing a test video:** use footage from Germany or a country with similar signs, since the models only know the 43 GTSRB signs. A dashcam-style clip with signs that stay visible for a second or more works best.

## Tests

```powershell
pip install -r requirements-dev.txt
pytest
```

The tests need no trained models. They cover tracking, the alert rules, upload through to alert over HTTP, bad input, and whether serving preprocessing matches the training notebook.

## Results

Fill this table from `training_report.zip` and `models/manifest.json` after the Kaggle run. Report only numbers measured on your own models.

| Metric | Value |
|---|---|
| Detector test mAP@50 / mAP@50-95 | |
| Detector recall by sign height | |
| Classifier family agreement on road-scene crops | |
| Background crops above 0.8 confidence | |
| Classifier test accuracy / macro F1 | |
| Calibration error before / after | |
| Detector latency on my laptop, p50 / p95 | |
| Alert precision and recall on my own labelled drives | |

## Project layout

| Path | Purpose |
|---|---|
| `adas/models.py` | ONNX detector and classifier |
| `adas/tracker.py` | Follows each sign across frames |
| `adas/decision.py` | Combines frames, decides on alerts, corrections and review |
| `adas/signs.py` | What each of the 43 signs means for the driver |
| `adas/pipeline.py` | Runs a whole video and writes results |
| `adas/jobs.py`, `adas/web.py` | Background processing and the Flask app |
| `adas/config.py` | All thresholds, each with its reason |
| `notebooks/train_and_export.ipynb` | Training, calibration, evaluation, export |
| `docs/DESIGN.md` | Design decisions, known limits, roadmap |

Each processed video gets a folder in `data/drives/` with the annotated video, `events.csv`, `detections.csv` and sign crops. Unconfirmed signs are the starting point for future labelling and retraining.

## Limits

This is a research prototype, not a safety system. It reviews recorded video, so it cannot warn a driver on the road yet, and it must not be relied on while driving. See `docs/DESIGN.md` for what it cannot do.
