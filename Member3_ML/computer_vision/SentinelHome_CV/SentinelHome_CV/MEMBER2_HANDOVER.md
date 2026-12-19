# Member 2 Computer Vision Handover

## Deliverables

- `computer_vision/person_detector.py`: reusable YOLO person detector and detection details.
- `computer_vision/camera.py`: OpenCV webcam wrapper and optional live display loop.
- `computer_vision/config.py`: centralized model, confidence, camera, device, size, and display settings.
- `main.py`: runnable live camera demonstration.
- `tests/`: mocked automated tests; no webcam or model download is needed by these tests.
- `requirements.txt`: runtime and test dependencies.
- `README.md`: setup, usage, integration, and manual testing instructions.
- `test_results/`: reserved for genuine test records; do not represent manual tests as completed unless performed.

Share these source files, tests, dependency list, and README with the team. Do not share `venv/` or downloaded model weights. Share manually collected evidence only if it was actually captured and everyone shown has consented.

## Member 4 integration

```python
from computer_vision.person_detector import PersonDetector

detector = PersonDetector()  # Initialize once and reuse.
person_detected, annotated_frame = detector.detect(frame)  # frame is a BGR NumPy image
details = detector.get_detection_details()
```

Expected output:

- `person_detected`: Python `bool`, `True` for one or more qualifying person detections.
- `annotated_frame`: OpenCV image with bounding boxes and confidence percentages.
- `details["person_count"]`: integer count.
- `details["confidence_scores"]`: list of floats.
- `details["bounding_boxes"]`: list of `(x1, y1, x2, y2)` pixel-coordinate tuples.
- `details["timestamp"]`: UTC datetime when people were detected; otherwise `None`.

If a numeric feature is required, use `int(person_detected)`. Member 3 may combine it with the existing `motion_detected` and `door_open` values, but must independently define and validate suspicious-activity classifications. A person detection alone is not a suspicious event.

The detector accepts frames directly and does not depend on `main.py`, `Camera`, GPIO, the buzzer, or other team modules. Its default inference device is CPU.

## Verification status and remaining physical work

Automated verification completed: `python -m pytest tests -v` passed all 26 tests; coverage is 92%. The tests use mocks. A real Windows webcam at index 0 was opened and the actual YOLOv8n model processed live frames. `main.py` ran for three live frames and exited through a test-injected Q response; this verifies its cleanup path but is not a physical keypress test. An annotated single-frame sample and run record are in `test_results/`. No video was recorded.

Run the manual camera scenarios in README on the intended Windows webcam, and separately verify Picamera2 on the target Raspberry Pi if required. Do not report a physical Q press or Pi camera check as passed until personally performed.

The model may download `yolov8n.pt` on first live use. Keep the weights out of source control; `.gitignore` excludes `*.pt`.
