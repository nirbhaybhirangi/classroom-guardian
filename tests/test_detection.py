from types import SimpleNamespace

import numpy as np

from classroom_guardian.detection import Detection, FakeDetector, results_to_detections

FRAME = np.zeros((10, 10, 3), dtype=np.uint8)


def test_detection_geometry():
    det = Detection("person", 0.9, (10.0, 20.0, 30.0, 80.0))
    assert det.width == 20.0
    assert det.height == 60.0
    assert det.center == (20.0, 50.0)
    assert det.foot_point == (20.0, 80.0)


def test_fake_detector_replays_then_returns_empty():
    a = Detection("person", 0.9, (0, 0, 1, 1))
    b = Detection("fire", 0.8, (1, 1, 2, 2))
    fake = FakeDetector([[a], [a, b]])
    assert fake.detect(FRAME) == [a]
    assert fake.detect(FRAME) == [a, b]
    assert fake.detect(FRAME) == []
    assert fake.calls == 3


def test_fake_detector_loop():
    a = Detection("person", 0.9, (0, 0, 1, 1))
    fake = FakeDetector([[a], []], loop=True)
    assert [len(fake.detect(FRAME)) for _ in range(4)] == [1, 0, 1, 0]


def test_results_to_detections_filters_classes():
    # Mimics the parts of ultralytics.engine.results.Results that we read.
    boxes = _Boxes(
        xyxy=np.array([[0, 0, 10, 20], [5, 5, 50, 50]], dtype=np.float32),
        conf=np.array([0.9, 0.7], dtype=np.float32),
        cls=np.array([0, 5], dtype=np.float32),
    )
    result = SimpleNamespace(names={0: "person", 5: "bus"}, boxes=boxes)

    dets = results_to_detections(result)
    assert [d.cls_name for d in dets] == ["person", "bus"]
    assert dets[0].xyxy == (0.0, 0.0, 10.0, 20.0)
    assert abs(dets[0].conf - 0.9) < 1e-6

    only_people = results_to_detections(result, keep={"person"})
    assert [d.cls_name for d in only_people] == ["person"]


def test_results_to_detections_empty():
    empty = _Boxes(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    assert results_to_detections(SimpleNamespace(names={}, boxes=empty)) == []


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls

    def __len__(self):
        return len(self.cls)
