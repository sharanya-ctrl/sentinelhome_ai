# SentinelHome AI - Computer Vision Module

## Project overview

SentinelHome AI is a smart-home theft-detection project that combines door and motion sensors, a camera, computer vision, machine learning, and an alert system. This folder contains the independent **Member 2 computer vision module**. It detects visible people in camera frames; it does not decide whether anyone is suspicious.

## Member 2 objectives

- Capture live video from a USB webcam with OpenCV.
- Run a real pretrained YOLOv8n model on each captured frame.
- Detect only the COCO `person` class (class ID 0).
- Return a Boolean, annotated image, person count, confidence scores, boxes, and an optional UTC timestamp.
- Keep camera handling separate from detection and keep GPIO, buzzer, and suspicious-activity logic out of this module.

## Technologies and requirements

- Python 3.12 (recommended; 3.11 may also work with compatible package releases).
- OpenCV, Ultralytics YOLO, NumPy, pytest, and pytest-cov.
- A connected webcam for the live demonstration. Automated tests do not need a camera.
- An internet connection may be needed on the first real run to download `yolov8n.pt` through Ultralytics.

## Folder structure

```text
SentinelHome_CV/
|-- computer_vision/
|   |-- __init__.py
|   |-- camera.py
|   |-- config.py
|   `-- person_detector.py
|-- models/                 # Optional local model weights
|-- test_results/           # Keep manually collected reports/screenshots here
|-- tests/
|   |-- __init__.py
|   |-- test_camera.py
|   `-- test_person_detector.py
|-- main.py
|-- requirements.txt
|-- README.md
`-- MEMBER2_HANDOVER.md
```

The `models/` folder is available for optional local model weights. The default model name is `yolov8n.pt`; Ultralytics downloads its weights on first use. The download location depends on the Ultralytics version and working directory (the version used during verification placed the file in the project root). Downloaded model weights are excluded from Git.

## Environment setup

From the project root in PowerShell:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the interpreter directly:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the live application

Connect and permit access to a webcam, then run:

```powershell
python main.py
```

The program initializes the model once, opens the configured camera, annotates live frames, prints status and detection details, and displays FPS. Press **Q** in the video window to exit. If the camera is unavailable, the application reports the capture error and releases resources.

Settings are centralized in `computer_vision/config.py` in `CVConfig`:

- `model_path`: model file or Ultralytics model name (default `yolov8n.pt`).
- `confidence_threshold`: minimum person confidence (default `0.35`).
- `camera_index`: OpenCV camera index (default `0`; change to `1`, etc. for another webcam).
- `camera_backend`: `"opencv"` for a USB camera (default) or `"picamera2"` on Raspberry Pi OS.
- `image_size`: YOLO inference image size (default `640`).
- `inference_device`: defaults to `"cpu"`.
- `window_name` and `show_fps`: live display settings.

For a local model, set `model_path` to its path, for example `models/yolov8n.pt`.

## Detection behavior and integration interface

Pass an OpenCV BGR NumPy frame to the detector:

```python
from computer_vision.person_detector import PersonDetector

detector = PersonDetector()
person_detected, annotated_frame = detector.detect(frame)
```

- `person_detected` is `True` only when one or more person detections meet the confidence threshold; otherwise it is `False`.
- `annotated_frame` is a copy of the input frame with a box and confidence percentage for each person.
- An empty NumPy frame returns `(False, frame)` without inference. Non-array input raises `TypeError`; a non-empty image with an unsupported shape raises `ValueError`.
- `detector.get_detection_details()` returns a dictionary with `person_count`, `confidence_scores`, `bounding_boxes` (`(x1, y1, x2, y2)` pixel coordinates), and `timestamp` (UTC `datetime` or `None` when there are no detections).
- Convert the Boolean for consumers that require an integer with `person_detected_numeric = int(person_detected)`.

Bounding boxes are rectangles drawn around each detected person. Confidence is YOLO's model score shown as a percentage; it is not a guarantee of accuracy.

### Member 1: sensor integration

The CV package does not import or alter GPIO code. Member 4 can pass sensor readings alongside the detector result:

```python
person_detected, annotated_frame = detector.detect(frame)
person_detected_numeric = int(person_detected)
# Keep the hardware module's existing conventions:
# motion_detected: 0/1; door_open: 0/1.
```

### Member 3: suspicious-activity classifier

The Boolean/count/confidences can be features alongside `motion_detected` and `door_open`. For example, pass a feature record containing those existing values into Member 3's classifier. This module does not label a person or event as suspicious. Member 3 must define and validate that classification using appropriate labelled data; no arbitrary labels or fake model are supplied here.

### Member 4: application integration

Import `PersonDetector` from the project root and pass it a captured OpenCV frame. Detection does not require the demonstration webcam program, a global variable, GPIO, or repeated model initialization.

## Camera options

The supplied `Camera` class uses OpenCV `VideoCapture` for USB cameras and is independent of the detector. On Raspberry Pi OS, select `camera_backend="picamera2"` in `CVConfig`; the Picamera2 import is lazy, so Windows does not need the Pi-specific package. Install Picamera2 according to the Raspberry Pi OS documentation before using that backend. Raspberry Pi hardware support has not been physically verified; do not add `RPi.GPIO` to this package.

## Tests

Unit tests use fake YOLO results and mocked camera objects; they do not load model weights or access a physical webcam:

```powershell
python -m pytest tests -v
python -m pytest tests --cov=computer_vision --cov-report=term-missing
```

These tests verify logic and resource handling, not model accuracy or camera quality.

## Manual real-camera test procedure

Run `python main.py` with the webcam connected. Confirm each case and record observations in `test_results/`:

1. Empty room: expect `NO PERSON DETECTED`.
2. Stand in view: expect `PERSON DETECTED` and a box.
3. Leave the view: expect `NO PERSON DETECTED`.
4. Two visible people: check each person has a box.
5. Try near and far distances; record detections and misses.
6. Try different lighting; record missed detections.
7. Disconnect the camera; confirm a clear error and safe shutdown.
8. Press Q; confirm the camera is released and the window closes.

Do not save or share webcam images unless the team explicitly requires them and the people shown consent. No screenshots, accuracy numbers, or physical test results are fabricated by this project.

## Troubleshooting and limitations

- **Camera cannot be opened:** check OS camera permissions, close other camera apps, and try another `camera_index`.
- **Model load/download error:** check network access or set `model_path` to an available compatible YOLO weight file.
- **Slow inference:** CPU inference is the portable default; performance depends on the computer and frame size.
- **Missed/incorrect detections:** lighting, occlusion, distance, camera quality, and model confidence affect results. No accuracy guarantee is made.
- **No live camera verification:** automated tests intentionally use mocks. Run the manual test procedure on the target webcam.
- **Raspberry Pi:** camera backend installation and physical verification remain separate work.

Frames are processed locally by this application; this module does not upload or persist camera footage.
