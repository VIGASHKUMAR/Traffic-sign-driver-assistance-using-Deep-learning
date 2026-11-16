# Sign Assist: traffic sign driver assistance

This project builds on my earlier [Traffic Sign Recognition](https://github.com/VIGASHKUMAR/Traffic-Sign-Recognition-Using-Various-Deep-Learning-Models) project, where I trained a Custom CNN to classify 43 German traffic signs. Here, I extended it into a video-based driver-assistance prototype that finds signs, tracks them and gives spoken alerts.

I set the goals, trained and tested the models, and tested the app on my own videos. An AI coding assistant helped with the design and much of the code.

Upload dashcam footage. The app boxes each traffic sign, identifies it, follows it across frames, and warns the driver out loud once it is sure: "Speed limit 30 from now on", "Dangerous bend to the left ahead". The screen keeps showing the current limit.

This grew out of my GTSRB classification project. That Custom CNN is still the part that reads the sign.

```
video → YOLOv8n finds signs → Custom CNN names them → tracker follows each sign
      → frames are combined into one calibrated decision → alert, or hold back for review
      → annotated video, spoken alerts, event log
```

## Set up

**1. Train the models once on Kaggle.**
Create a Kaggle notebook from `notebooks/adas-exercise.ipynb`, follow the instructions at its top, and press **Run All** with the tab open. Download `models.zip` from `/kaggle/working` and unzip it into `models/`. Image loading prints its progress and time left. You should end up with `models/manifest.json`, `models/detector.onnx` and `models/classifier.onnx`.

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

Measured on my own trained models. Real-road results come from a small set of my own clips, so treat them as an early check, not a benchmark.

| Metric | Value |
|---|---|
| Detector test mAP@50 / mAP@50-95 | 0.954 / 0.815 (112 held-out GTSDB scenes, 183 signs) |
| Detector precision / recall at confidence 0.15 | 93.1% / 95.6% |
| Detector recall by sign height | 73.7% under 24 px (19 signs), 97.3% for 24–48 px (111), 100% over 48 px (53) |
| Classifier test accuracy / macro F1 | 98.10% / 0.973 (GTSRB test set, 12,630 images) |
| Classifier family agreement on road-scene crops | 100% (183 crops from labelled boxes) |
| Background crops above 0.8 confidence | 10.6% (549 non-sign crops) |
| Calibration temperature | 1.053 |
| Detector latency on my laptop (CPU), p50 / p95 | 172–275 ms / 489–549 ms per frame |
| Classifier latency on my laptop (CPU), p50 | about 30 ms per sign |
| Early real-road check | 12 of 14 alerts correct on 4 short German clips I recorded |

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
| `notebooks/adas-exercise.ipynb` | Training, calibration, evaluation, export |
| `docs/DESIGN.md` | Design decisions, known limits, roadmap |

Each processed video gets a folder in `data/drives/` with the annotated video, `events.csv`, `detections.csv` and sign crops. Unconfirmed signs are the starting point for future labelling and retraining.

## Limitations

> **Disclaimer:** This is an independent research prototype, not a finished or safety-certified driver-assistance system. Its predictions are not always reliable and must not be used to make driving decisions or relied upon while driving.

The project explores an end-to-end traffic sign detection and recognition pipeline. Its current limitations reflect the available training data, hardware and testing resources.

- **Limited training data:** The object detector was trained on 741 road scenes, while the classifier recognises only 43 traffic-sign classes from the German Traffic Sign Recognition Benchmark (GTSRB). Signs outside these classes, such as no-stopping signs, may be misclassified.
- **Hardware constraints:** Model training was performed using Kaggle's free GPU resources. The application currently runs on a laptop CPU, processing approximately 2.5–3.5 analysed frames per second. It supports recorded-video analysis rather than real-time operation.
- **Limited real-world evaluation:** Initial testing was conducted on four short video clips recorded independently. This provides an early indication of system behaviour but is not sufficient to establish reliability across different driving conditions.
- **Missing road context:** Supplementary plates, zone-specific signs and map-based road information are not currently supported.

### Future Improvements

- Add a **"not a sign"** class to reduce false detections.
- Support live camera input and real-time processing.
- Evaluate performance on longer drives and more diverse road conditions.
- Expand traffic-sign recognition beyond the current 43 classes.
- Incorporate supplementary plates and road-context information.


Author
Vigash Kumar
