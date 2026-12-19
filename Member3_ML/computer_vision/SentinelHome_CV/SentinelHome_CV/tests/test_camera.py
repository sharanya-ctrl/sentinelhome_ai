import sys
from types import SimpleNamespace

import numpy as np
import pytest

from computer_vision.camera import (
    Camera,
    CameraError,
    Picamera2CaptureAdapter,
    run_live_camera,
)
from computer_vision.config import CVConfig


class FakeCapture:
    def __init__(self, opened=True, success=True, frame=None):
        self.opened = opened
        self.success = success
        self.frame = frame if frame is not None else np.zeros((20, 30, 3), dtype=np.uint8)
        self.release_count = 0

    def isOpened(self):
        return self.opened

    def read(self):
        return self.success, self.frame

    def release(self):
        self.release_count += 1


def test_camera_initializes_and_captures_frame():
    capture = FakeCapture()
    camera = Camera(camera_index=2, capture_factory=lambda index: capture)

    frame = camera.read()

    assert frame.shape == (20, 30, 3)
    assert camera.camera_index == 2


def test_picamera2_backend_uses_lazy_capture_adapter(monkeypatch):
    class FakePicamera2:
        def __init__(self, camera_num):
            self.camera_num = camera_num
            self.closed = False

        def create_video_configuration(self, main):
            assert main == {"format": "BGR888"}
            return {"main": main}

        def configure(self, configuration):
            self.configuration = configuration

        def start(self):
            self.started = True

        def capture_array(self):
            return np.zeros((20, 30, 3), dtype=np.uint8)

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "picamera2", SimpleNamespace(Picamera2=FakePicamera2))
    camera = Camera(camera_index=1, backend="picamera2")

    assert isinstance(camera._capture, Picamera2CaptureAdapter)
    assert camera.read().shape == (20, 30, 3)
    camera.release()
    assert camera._capture._camera.stopped
    assert camera._capture._camera.closed


def test_unsupported_camera_backend_is_rejected():
    with pytest.raises(CameraError, match="Unsupported camera backend"):
        Camera(backend="unknown")


def test_camera_initialization_failure_releases_capture():
    capture = FakeCapture(opened=False)

    with pytest.raises(CameraError, match="could not be opened"):
        Camera(capture_factory=lambda index: capture)

    assert capture.release_count == 1


def test_capture_exception_is_reported_as_camera_error():
    capture = FakeCapture()

    def fail_read():
        raise OSError("device disconnected")

    capture.read = fail_read
    camera = Camera(capture_factory=lambda index: capture)

    with pytest.raises(CameraError, match="failed while capturing"):
        camera.read()


@pytest.mark.parametrize(
    "success,frame",
    [
        (False, np.zeros((20, 30, 3), dtype=np.uint8)),
        (True, np.empty((0, 0, 3), dtype=np.uint8)),
        (True, np.zeros((20, 30), dtype=np.uint8)),
    ],
)
def test_invalid_capture_results_raise_camera_error(success, frame):
    camera = Camera(
        capture_factory=lambda index: FakeCapture(
            success=success,
            frame=frame,
        )
    )

    with pytest.raises(CameraError):
        camera.read()


def test_camera_release_is_safe_and_prevents_future_reads():
    capture = FakeCapture()
    camera = Camera(capture_factory=lambda index: capture)

    camera.release()
    camera.release()

    assert capture.release_count == 1
    with pytest.raises(CameraError, match="released"):
        camera.read()


def test_live_loop_processes_frame_and_releases_on_q(monkeypatch):
    capture = FakeCapture()
    camera = Camera(capture_factory=lambda index: capture)
    calls = {"imshow": 0, "destroy": 0}

    class Detector:
        def detect(self, frame):
            return False, frame.copy()

        def get_detection_details(self):
            return {
                "person_count": 0,
                "confidence_scores": [],
                "bounding_boxes": [],
                "timestamp": None,
            }

    monkeypatch.setattr("computer_vision.camera.cv2.imshow", lambda *args: calls.update(imshow=calls["imshow"] + 1))
    monkeypatch.setattr("computer_vision.camera.cv2.waitKey", lambda delay: ord("q"))
    monkeypatch.setattr(
        "computer_vision.camera.cv2.destroyAllWindows",
        lambda: calls.update(destroy=calls["destroy"] + 1),
    )

    run_live_camera(Detector(), config=CVConfig(show_fps=False), camera=camera)

    assert calls == {"imshow": 1, "destroy": 1}
    assert capture.release_count == 1


def test_live_loop_stops_and_cleans_up_after_capture_failure(monkeypatch):
    capture = FakeCapture(success=False)
    camera = Camera(capture_factory=lambda index: capture)
    destroyed = []
    monkeypatch.setattr(
        "computer_vision.camera.cv2.destroyAllWindows",
        lambda: destroyed.append(True),
    )

    class Detector:
        def detect(self, frame):
            pytest.fail("detection should not run after capture failure")

    run_live_camera(Detector(), camera=camera)

    assert capture.release_count == 1
    assert destroyed == [True]
