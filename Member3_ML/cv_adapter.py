"""Adapter for Member 2's actual YOLO PersonDetector interface."""

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import numpy as np


CV_PROJECT = (
    Path(__file__).resolve().parent
    / "computer_vision"
    / "SentinelHome_CV"
    / "SentinelHome_CV"
)


def _import_detector_class():
    cv_project_text = str(CV_PROJECT)
    if cv_project_text not in sys.path:
        sys.path.insert(0, cv_project_text)
    from computer_vision.person_detector import PersonDetector
    return PersonDetector


def create_detector(**kwargs):
    """Initialize Member 2's PersonDetector once and reuse it."""
    return _import_detector_class()(**kwargs)


def extract_cv_observation(detector, frame, timestamp=None):
    """Call the real detector and return validated ML feature values.

    Detection confidence is the highest score in the detector details.
    A frame with no qualifying detections gets confidence 0.0.
    """
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be a NumPy array.")

    person_detected, _annotated = detector.detect(frame)
    details = detector.get_detection_details()
    scores = details.get("confidence_scores") or []
    confidence = max((float(score) for score in scores), default=0.0)
    if confidence < 0.0 or confidence > 1.0:
        raise ValueError("YOLO confidence must be between 0 and 1.")

    capture_timestamp = timestamp or datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )
    return {
        "timestamp": str(capture_timestamp),
        "person_detected": int(bool(person_detected)),
        "person_confidence": confidence,
    }
