"""YOLO-based person detection for OpenCV image frames."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from computer_vision.config import CVConfig


class ModelLoadingError(RuntimeError):
    """Raised when the configured YOLO model cannot be loaded."""


@dataclass(frozen=True)
class PersonDetection:
    """A detected person's bounding box and confidence score."""

    bounding_box: tuple[int, int, int, int]
    confidence: float


class PersonDetector:
    """Run YOLO inference on BGR frames and annotate detected people.

    Args:
        config: Optional shared CV settings.
        model_path: Optional override for the pretrained YOLO weights path/name.
        confidence_threshold: Optional override in the range [0, 1].
        device: Optional inference device; defaults to CPU.
        model: Optional preloaded model, primarily for unit testing.

    Raises:
        ValueError: If the confidence threshold is outside [0, 1].
        ModelLoadingError: If Ultralytics or the configured model cannot load.
    """

    def __init__(
        self,
        config: CVConfig | None = None,
        model_path: str | Path | None = None,
        confidence_threshold: float | None = None,
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.config = config or CVConfig()
        self.model_path = str(model_path or self.config.model_path)
        self.confidence_threshold = (
            self.config.confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        self.device = device or self.config.inference_device
        self._model = model if model is not None else self._load_model()
        self._detections: tuple[PersonDetection, ...] = ()
        self._detection_timestamp: datetime | None = None

    def _load_model(self) -> Any:
        """Load the YOLO model once; Ultralytics downloads missing weights."""
        try:
            from ultralytics import YOLO

            return YOLO(self.model_path)
        except Exception as exc:
            raise ModelLoadingError(
                f"Unable to load YOLO model '{self.model_path}': {exc}"
            ) from exc

    @staticmethod
    def _as_numpy(values: Any) -> np.ndarray:
        """Convert Ultralytics tensors or array-like values to NumPy."""
        if hasattr(values, "detach"):
            values = values.detach()
        if hasattr(values, "cpu"):
            values = values.cpu()
        if hasattr(values, "numpy"):
            values = values.numpy()
        return np.asarray(values)

    def detect(self, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        """Detect people in a BGR frame and return status plus an annotated copy.

        Empty frames are treated as having no detections and returned unchanged.
        Non-array frames and non-empty frames without 3 or 4 channels raise
        ``TypeError`` or ``ValueError`` respectively.
        """
        self._detections = ()
        self._detection_timestamp = None
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a NumPy array.")
        if frame.size == 0:
            return False, frame
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            raise ValueError("frame must have shape (height, width, 3 or 4).")

        inference_results = self._model.predict(
            source=frame,
            conf=self.confidence_threshold,
            classes=[0],
            imgsz=self.config.image_size,
            device=self.device,
            verbose=False,
        )
        detected: list[PersonDetection] = []
        for result in inference_results or ():
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            coordinates = self._as_numpy(boxes.xyxy).reshape(-1, 4)
            confidences = self._as_numpy(boxes.conf).reshape(-1)
            classes = self._as_numpy(boxes.cls).reshape(-1)
            for coordinates_row, confidence, class_id in zip(
                coordinates, confidences, classes
            ):
                score = float(confidence)
                if int(class_id) != 0 or score < self.confidence_threshold:
                    continue
                x1, y1, x2, y2 = (int(round(float(value))) for value in coordinates_row)
                detected.append(
                    PersonDetection(
                        bounding_box=(x1, y1, x2, y2),
                        confidence=score,
                    )
                )

        self._detections = tuple(detected)
        if detected:
            self._detection_timestamp = datetime.now(timezone.utc)
        annotated = frame.copy()
        for detection in detected:
            x1, y1, x2, y2 = detection.bounding_box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = f"Person {detection.confidence:.0%}"
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )
        return bool(detected), annotated

    def get_detection_details(self) -> dict[str, Any]:
        """Return the latest count, confidence scores, boxes, and UTC timestamp."""
        return {
            "person_count": len(self._detections),
            "confidence_scores": [item.confidence for item in self._detections],
            "bounding_boxes": [item.bounding_box for item in self._detections],
            "timestamp": self._detection_timestamp,
        }
