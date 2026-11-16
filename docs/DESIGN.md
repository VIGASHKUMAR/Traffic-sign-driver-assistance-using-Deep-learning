# Design decisions

## Audit of the original notebook

| Finding | Effect | Fix |
|---|---|---|
| GTSRB holds cropped signs only | The CNN cannot produce boxes | Add a detector trained on GTSDB road scenes |
| `model.save("best_cnn_model.h5")` saves the last model trained. Execution order suggests ResNet50, not the Custom CNN | The file is probably the wrong model | Reload the best checkpoint explicitly before export |
| Random split across about 30 near-identical frames per physical sign | Validation of 99.6% against test of 97.61% is leakage | Split by track from the file name |
| `get_augmented_generator` is never used in `fit()` | The model never saw blur or lighting changes | Train with augmentation, adding blur and low resolution |
| `input / 255` given to VGG16, ResNet50, MobileNetV2 without their `preprocess_input` | Their poor scores are not a fair comparison | Do not cite those rankings until rerun correctly |
| ResNet50 is 57.19% in the run output, 66.31% in the hand-typed table | Results table cannot be trusted | Generate reports from code |
| `train_time / 30` is labelled minutes; `epochs=10` overrides `EPOCHS = 30` | Reported figures are wrong | Fixed in the new notebook |
| Some driver messages were wrong: "Reduce speed to 30" for a limit that may be a raise, "keep right" for a narrowing road | Instructions a driver should not follow | Rewritten in `adas/signs.py` |

## Why these choices

**Two stages rather than a 43-class detector.** GTSDB has about 900 scenes, too few for 43 classes, while GTSRB has 39,209 sign crops. Splitting the work uses each dataset for what it is good at, and keeps the Custom CNN as a real part of the system. A cost: one more model to run per sign. A 43-class detector is a sensible later comparison.

**YOLOv8n.** The goal is real-time on modest hardware, so the smallest model is the starting point. Move up only if measured recall on small signs demands it.

**ONNX Runtime.** Avoids installing TensorFlow and PyTorch on the laptop, and gives one inference path for both models. The notebook checks that exported output matches Keras.

**Alert per tracked sign, never per frame.** A per-frame system repeats itself and flickers. Tracking gives one identity for one physical sign, so one sign gives one alert.

**Weighted mean of log-probabilities.** Near signs are more legible, so bigger crops count more. The mean rather than the sum is deliberate: consecutive frames are correlated, and summing would treat them as independent and overstate certainty.

**Temperature scaling.** Thresholds such as 0.90 mean nothing on uncalibrated scores. It changes confidence, never the predicted class.

**Stricter rules for speed limits.** 30 misread as 80 is the costliest mistake here, so speed signs need 0.90 confidence and more pixels. Other signs need 0.80.

**Family check.** The detector predicts a family (prohibitory, danger, mandatory, other) from a separate model and input. If it disagrees with the classifier, the sign goes to review. This is the main defence against signs outside the 43 classes, which the classifier must otherwise force into a known class.

**Corrections.** A distant sign can be misread and then read properly up close. A confirmed sign may change only with enough new votes and high confidence, and the driver hears "Correction". Silently switching would leave a wrong limit in the driver's head.

**Evaluation avoids reusing data.** The detector splits 70/15/15, its confidence threshold is chosen on validation, and its test set is used only for reporting. The classifier splits whole tracks 80/10/10, so calibration data plays no part in choosing the epoch. It is also tested on road-scene crops and on background crops, which estimates false alerts from non-signs. These checks cover the models, not whole drives.

**Thresholds are starting values.** They are reasoned, not tuned. Tune them on labelled drives with `accuracy_vs_coverage.csv`, never on the test set.

## What it cannot do yet

- **It works on recorded video.** Warning a real driver needs live camera input and measured latency on the target hardware.
- **Only 43 German sign classes.** No pedestrian crossing sign, town entry signs, or electronic signs, and other countries' signs will fail or be rejected.
- **Supplementary plates are ignored.** "30 km/h, 22:00 to 6:00" and truck-only or wet-road plates are read as a plain limit.
- **The limit has no road context.** In Germany limits often end at junctions without a sign. Without maps, the display can stay out of date.
- **It cannot tell which road a sign applies to.** Signs for a slip road or a parallel road can trigger alerts.
- **It does not know vehicle speed,** so it cannot say the driver is speeding.
- **No alert-level evaluation yet.** Model metrics do not prove alert quality. That needs labelled drives.
- **Night, rain and low sun are only simulated** in the evaluation so far.

## Roadmap

1. **Measure alerts.** Label sign passages in 5 to 10 real drives. Report alert precision, recall and warning time, then tune thresholds.
2. **Close the data loop.** Add a review page for unconfirmed crops, feed corrected labels back into training, and version datasets and models.
3. **Go live.** Webcam or phone input, measured end-to-end latency, frame-dropping under load.
4. **Compare models properly.** Rerun transfer learning correctly, try a 43-class detector, and compare accuracy against latency and size on the laptop.
5. **Ship.** Docker image, quantised ONNX, monitoring of confidence and detection-rate drift.
6. **Add context.** GPS speed for over-limit warnings, and map data for junctions.
