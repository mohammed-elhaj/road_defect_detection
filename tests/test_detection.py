"""Tests for turning YOLO output into the app's detection format."""
import numpy as np
import pytest

from utils.detection import RoadDefectDetector


class FakeTensor:
    def __init__(self, values):
        self._values = np.array(values, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self._values

    def __getitem__(self, index):
        return FakeTensor(self._values[index])

    def __int__(self):
        return int(self._values.reshape(-1)[0])


class FakeBox:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = FakeTensor([xyxy])
        self.conf = FakeTensor([conf])
        self.cls = FakeTensor([cls])


class FakeResult:
    names = {0: "pothole", 1: "crack"}

    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    def __call__(self, image, **kwargs):
        self.kwargs = kwargs
        return [self.result]


def make_detector(result):
    detector = RoadDefectDetector.__new__(RoadDefectDetector)  # skip loading weights
    detector.model = FakeModel(result)
    return detector


def test_detections_are_structured():
    result = FakeResult([
        FakeBox([10, 20, 110, 220], 0.91, 0),
        FakeBox([5, 5, 50, 40], 0.42, 1),
    ])
    detector = make_detector(result)

    detections = detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))

    assert detections["class_names"] == ["pothole", "crack"]
    assert detections["scores"] == pytest.approx([0.91, 0.42])
    np.testing.assert_allclose(detections["boxes"][0], [10, 20, 110, 220])


def test_confidence_threshold_is_passed_to_model():
    detector = make_detector(FakeResult([]))

    detections = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8), conf=0.6)

    assert detector.model.kwargs == {"conf": 0.6}
    assert detections["boxes"] == []


def test_draw_detections_leaves_original_untouched():
    pytest.importorskip("cv2", exc_type=ImportError)
    import cv2
    if not hasattr(cv2, "rectangle"):
        pytest.skip("OpenCV not installed")
    detector = make_detector(FakeResult([]))
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = {"boxes": [np.array([10, 10, 60, 60])], "scores": [0.9],
                  "class_names": ["pothole"]}

    drawn = detector.draw_detections(image, detections)

    assert image.sum() == 0
    assert drawn.sum() > 0
