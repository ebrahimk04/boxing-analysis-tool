# Boxing analysis tool

Real-time punch counter and classifier. It tracks your pose through a webcam and counts jabs, crosses, hooks and uppercuts as you throw them.

## How it works
- **Pose tracking:** MediaPipe pose landmarks via OpenCV webcam capture.
- **Punch detection:** a per-arm state machine on shoulder-width-normalized wrist motion, with guards for occlusion and double counts.
- **Punch type:** a scikit-learn Random Forest trained on the [BoxingVI](https://arxiv.org/abs/2511.16524) skeleton dataset.
- **Validation:** cross-validation grouped by source video to avoid data leakage (~0.34 macro-F1 on held-out videos vs ~0.15 for random guessing).

## Run it
Requires Python 3.11.
```
py -3.11 -m venv venv
venv\Scripts\activate
pip install mediapipe opencv-python scikit-learn pandas numpy openpyxl
python punch_detector.py
```
`punch_detector.py` needs `punch_classifier.pkl`. To build it, download BoxingVI, set `DATASET_ROOT` in `prepare_boxingvi_data.py`, then run:
```
python prepare_boxingvi_data.py
python train_classifier.py
```

## Status
Work in progress.
- Implementing form correction and drills
- Improving model accuracy
