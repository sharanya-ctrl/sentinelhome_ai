"""OpenCV camera capture and live person-detection display."""

from __future__ import annotations

import sys
import time
from typing import Any, Callable

import cv2
import numpy as np

from computer_vision.config import CVConfig


class CameraError(RuntimeError):
    """Raised when a camera cannot be opened or frames cannot be captured."""


class Picamera2CaptureAdapter:
    """Adapt Picamera2 to the OpenCV VideoCapture interface."""

    def __init__(self, camera_index: int) -> None:
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise CameraError(
                "The picamera2 backend requires Picamera2 to be installed "
                "on Raspberry Pi OS."
            ) from exc

        self._camera = Picamera2(camera_num=camera_index)
        try:
            video_config = self._camera.create_video_configuration(
                main={"format": "BGR888"}
            )
            self._camera.configure(video_config)
            self._camera.start()
        except Exception:
            self._camera.close()
            raise
        self._opened = True

    def isOpened(self) -> bool:
        """Return whether Picamera2 has started successfully."""
        return self._opened

    def read(self) -> tuple[bool, np.ndarray]:
        """Capture a BGR frame using Picamera2."""
        if not self._opened:
            return False, np.empty((0, 0, 3), dtype=np.uint8)
        return True, self._camera.capture_array()

    def release(self) -> None:
        """Stop and close Picamera2."""
        if self._opened:
            self._camera.stop()
            self._camera.close()
            self._opened = False


class Camera:
    """Capture wrapper for OpenCV USB cameras or an optional Picamera2 backend."""

    def __init__(
        self,
        camera_index: int = 0,
        capture_factory: Callable[[int], Any] | None = None,
        backend: str = "opencv",
    ) -> None:
        self.camera_index = camera_index
        if capture_factory is not None:
            factory = capture_factory
        elif backend == "opencv":
            factory = cv2.VideoCapture
        elif backend == "picamera2":
            factory = Picamera2CaptureAdapter
        else:
            raise CameraError(
                f"Unsupported camera backend '{backend}'. "
                "Choose 'opencv' or 'picamera2'."
            )
        try:
            self._capture = factory(camera_index)
        except Exception as exc:
            raise CameraError(
                f"Unable to initialize camera {camera_index}: {exc}"
            ) from exc
        if not self._capture.isOpened():
            self._capture.release()
            raise CameraError(
                f"Camera {camera_index} could not be opened. "
                "Check the camera index, connection, and permissions."
            )
        self._released = False

    def read(self) -> np.ndarray:
        """Capture and return one non-empty BGR frame."""
        if self._released:
            raise CameraError("Cannot read from a released camera.")
        try:
            success, frame = self._capture.read()
        except Exception as exc:
            raise CameraError(
                f"Camera {self.camera_index} failed while capturing a frame: {exc}"
            ) from exc
        if not success or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise CameraError(
                f"Camera {self.camera_index} stopped providing valid frames."
            )
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            raise CameraError(
                f"Camera {self.camera_index} provided a frame with an invalid shape."
            )
        return frame

    def release(self) -> None:
        """Release the underlying camera; safe to call more than once."""
        if not self._released:
            self._capture.release()
            self._released = True


def run_live_camera(
    detector: Any,
    config: CVConfig | None = None,
    camera: Camera | None = None,
) -> None:
    """Run the live webcam demonstration until Q is pressed or capture fails."""
    settings = config or CVConfig()
    active_camera = camera or Camera(
        settings.camera_index,
        backend=settings.camera_backend,
    )
    previous_time = time.perf_counter()
    fps = 0.0
    previous_status: bool | None = None
    try:
        while True:
            try:
                frame = active_camera.read()
            except CameraError as exc:
                print(f"\nCamera stopped: {exc}", file=sys.stderr)
                break

            person_detected, annotated = detector.detect(frame)
            now = time.perf_counter()
            elapsed = now - previous_time
            previous_time = now
            if elapsed > 0:
                fps = 1.0 / elapsed

            status = "PERSON DETECTED" if person_detected else "NO PERSON DETECTED"
            color = (0, 0, 255) if person_detected else (0, 200, 0)
            cv2.putText(
                annotated,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
            if settings.show_fps:
                cv2.putText(
                    annotated,
                    f"FPS: {fps:.1f}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
            if person_detected != previous_status:
                details = detector.get_detection_details()
                print(
                    f"{status} | people: {details['person_count']} "
                    f"| confidence: {details['confidence_scores']}"
                )
                previous_status = person_detected
            else:
                print(f"{status}", end="\r", flush=True)

            cv2.imshow(settings.window_name, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        active_camera.release()
        print()
        cv2.destroyAllWindows()
