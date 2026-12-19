from types import SimpleNamespace

import numpy as np
import pytest

from computer_vision.person_detector import ModelLoadingError, PersonDetector


class FakeModel:
    def __init__(self, predictions):
        self.predictions = predictions
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return self.predictions


def result(boxes):
    return SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=np.asarray([item[0] for item in boxes], dtype=float).reshape(-1, 4),
            conf=np.asarray([item[1] for item in boxes], dtype=float),
            cls=np.asarray([item[2] for item in boxes], dtype=float),
        )
    )


def test_initialization_uses_injected_model_once():
    model = FakeModel([])
    detector = PersonDetector(model=model)

    assert detector._model is model
    assert model.calls == []


def test_yolo_model_is_loaded_once_and_reused(monkeypatch):
    model = FakeModel([])
    load_calls = []

    def yolo_factory(model_path):
        load_calls.append(model_path)
        return model

    monkeypatch.setitem(
        __import__("sys").modules,
        "ultralytics",
        SimpleNamespace(YOLO=yolo_factory),
    )
    detector = PersonDetector()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    detector.detect(frame)
    detector.detect(frame)

    assert load_calls == ["yolov8n.pt"]
    assert len(model.calls) == 2


def test_valid_frame_runs_person_only_inference_and_returns_annotated_copy():
    model = FakeModel([result([([10, 20, 80, 120], 0.91, 0)])])
    detector = PersonDetector(model=model)
    frame = np.zeros((160, 200, 3), dtype=np.uint8)

    detected, annotated = detector.detect(frame)

    assert detected is True
    assert annotated.shape == frame.shape
    assert annotated is not frame
    assert np.any(annotated != frame)
    assert model.calls[0]["classes"] == [0]
    assert model.calls[0]["device"] == "cpu"


def test_empty_frame_returns_false_without_inference():
    model = FakeModel([])
    detector = PersonDetector(model=model)
    empty = np.empty((0, 0, 3), dtype=np.uint8)

    detected, annotated = detector.detect(empty)

    assert detected is False
    assert annotated is empty
    assert model.calls == []


@pytest.mark.parametrize("invalid", [None, "not an image", 42])
def test_non_array_input_is_rejected(invalid):
    detector = PersonDetector(model=FakeModel([]))

    with pytest.raises(TypeError, match="NumPy array"):
        detector.detect(invalid)


def test_incorrect_frame_shape_is_rejected():
    detector = PersonDetector(model=FakeModel([]))

    with pytest.raises(ValueError, match="shape"):
        detector.detect(np.zeros((12, 12), dtype=np.uint8))


def test_no_person_and_non_person_objects_return_false():
    model = FakeModel([result([([1, 2, 20, 30], 0.99, 2)])])
    detector = PersonDetector(model=model)

    detected, _ = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    assert detected is False
    assert detector.get_detection_details()["person_count"] == 0


def test_confidence_below_threshold_is_ignored_even_if_model_returns_it():
    model = FakeModel([result([([1, 2, 20, 30], 0.34, 0)])])
    detector = PersonDetector(model=model, confidence_threshold=0.35)

    detected, _ = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    assert detected is False


def test_confidence_at_threshold_is_kept():
    detector = PersonDetector(
        model=FakeModel([result([([1, 2, 20, 30], 0.35, 0)])]),
        confidence_threshold=0.35,
    )

    detected, _ = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    assert detected is True


def test_multiple_people_details_include_boxes_scores_and_timestamp():
    model = FakeModel(
        [
            result(
                [
                    ([1.2, 2.4, 20.6, 30.8], 0.88, 0),
                    ([31, 12, 60, 90], 0.76, 0),
                ]
            )
        ]
    )
    detector = PersonDetector(model=model)

    detected, _ = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    details = detector.get_detection_details()

    assert detected is True
    assert details["person_count"] == 2
    assert details["confidence_scores"] == pytest.approx([0.88, 0.76])
    assert details["bounding_boxes"] == [(1, 2, 21, 31), (31, 12, 60, 90)]
    assert details["timestamp"] is not None


def test_empty_result_resets_previous_detection_details():
    model = FakeModel([result([([1, 2, 20, 30], 0.9, 0)])])
    detector = PersonDetector(model=model)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    detector.detect(frame)
    model.predictions = []
    detected, _ = detector.detect(frame)

    assert detected is False
    assert detector.get_detection_details()["person_count"] == 0
    assert detector.get_detection_details()["timestamp"] is None


def test_model_loading_error_is_clear(monkeypatch):
    def fail_import():
        raise ImportError("Ultralytics is unavailable")

    import builtins

    original_import = builtins.__import__

    def import_with_missing_ultralytics(name, *args, **kwargs):
        if name == "ultralytics":
            return fail_import()
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_missing_ultralytics)

    with pytest.raises(ModelLoadingError, match="Unable to load YOLO model"):
        PersonDetector()


def test_invalid_confidence_threshold_is_rejected():
    with pytest.raises(ValueError, match="between 0 and 1"):
        PersonDetector(model=FakeModel([]), confidence_threshold=1.1)
