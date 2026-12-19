# SentinelHome AI - Machine Learning Module

This module combines real hardware and camera observations, validates them, and trains a
beginner-friendly scikit-learn Decision Tree to indicate either `NORMAL` or
`POTENTIALLY SUSPICIOUS`. It does not infer theft or create labels by guessing.

## Existing data status

- Hardware: `hardware/sentinelhome_ai/sentinelhome_ai/adv_tests/hardware/sensor_readings.csv`
  contains 317 real timestamped readings. Timestamps use `-10:00` offset and must not be
  relabeled or shifted without recording the source timezone.
- Camera: no aligned real camera observations are currently supplied.
- Labels: no verified `NORMAL` / `POTENTIALLY SUSPICIOUS` labels are currently supplied.
- As a result, training is currently blocked and no trained model is claimed.

## Installation

```powershell
python -m pip install -r requirements.txt
```

## Collect observations

Import the supplied real hardware readings:

```powershell
python data_collector.py --import-hardware
```

This creates `data/collected_data.csv` while preserving timestamps and leaving camera
fields and activity labels blank.
The import also derives `time_period` from timezone-aware sensor timestamps:
06:00-17:59 is `DAY`; all other hours are `NIGHT`.

To add a genuine synchronized observation:

```python
from data_collector import save_observation

save_observation(
    motion_detected=1,
    door_open=0,
    person_detected=1,
    person_confidence=0.87,
    time_period="DAY",
    activity_status=None,
    timestamp="2026-12-19T10:15:30-10:00",
)
```

Use camera details from Member 2:

```python
from cv_adapter import create_detector, extract_cv_observation

detector = create_detector()
observation = extract_cv_observation(detector, bgr_frame)
```

The adapter calls Member 2's actual `PersonDetector.detect(frame)` method and
`get_detection_details()`. It returns:

```python
{
    "timestamp": "timezone-aware ISO timestamp",
    "person_detected": 0 | 1,
    "person_confidence": 0.0,  # highest YOLO score, or 0.0 when no qualifying person
}
```

`extract_cv_observation` does not modify Member 2's module or invent a detection.

## Align hardware and camera timestamps

When a genuine camera CSV is available, align it to the real hardware CSV:

```powershell
python -c "from data_collector import align_hardware_camera; print(align_hardware_camera(r'C:\path\camera_observations.csv'))"
```

The camera CSV must contain `timestamp,person_detected,person_confidence`.
`timestamp` values must include timezone information. The function uses nearest
timestamp matching with a 2-second default tolerance, writes unmatched real hardware
rows with blank camera fields, and does not discard observations or create detections.

## Prepare labelled data

Only add `NORMAL` or `POTENTIALLY SUSPICIOUS` after a controlled, genuine scenario or
verified human annotation. Add an optional `scenario_id` column to prevent sequential
rows from the same scenario being split across training and test sets.

Run preprocessing:

```powershell
python preprocess.py
```

It preserves all valid observations in `data/observations_dataset.csv` and writes complete
labelled rows to `data/processed_dataset.csv`.

## Train

```powershell
python train_model.py
```

Training requires at least 10 verified observations in each class, 20 total, and it will
stop with an explanation if data is insufficient. Evaluation is written to
`reports/evaluation.txt`; no metrics are fabricated.

## Prediction integration

Member 4 should call:

```python
from predict import predict_activity

result = predict_activity(
    motion_detected=1,
    door_open=0,
    person_detected=1,
    person_confidence=0.87,
    time_period="DAY",
)
```

The result is a dictionary:

```python
{
    "model_status": "ready" | "not_ready",
    "predicted_label": "NORMAL" | "POTENTIALLY SUSPICIOUS" | None,
    "confidence": 0.0,  # model probability, or None
    "alert": True | False,
    "message": "...",
}
```

Before training, `model_status` is `not_ready`, `predicted_label` is `None`, and `alert`
is `False`.
