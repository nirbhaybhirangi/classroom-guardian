"""Object detection interface.

The rest of the system only depends on the small ``Detector`` protocol below, so a
YOLO model, a scripted fake (for tests) or any other model can be plugged in.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    """One detected object in pixel coordinates (x1, y1, x2, y2)."""

    cls_name: str
    conf: float
    xyxy: BBox

    @property
    def width(self) -> float:
        return max(0.0, self.xyxy[2] - self.xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.xyxy[3] - self.xyxy[1])

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-centre of the box: where a person stands on the floor."""
        x1, _, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, y2)


class Detector(Protocol):
    """Anything that turns a BGR frame into a list of detections."""

    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class FakeDetector:
    """Replays scripted detections, one list per call.

    Used by the tests and by the synthetic ``guardian simulate`` demo so the whole
    pipeline can run without model weights. When the script runs out it keeps
    returning an empty list (or loops if ``loop=True``).
    """

    def __init__(self, script: Sequence[Iterable[Detection]], loop: bool = False) -> None:
        self._script = [list(step) for step in script]
        self._loop = loop
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        index = self.calls
        self.calls += 1
        if not self._script:
            return []
        if self._loop:
            index %= len(self._script)
        if index >= len(self._script):
            return []
        return list(self._script[index])


class UltralyticsDetector:
    """Wraps an Ultralytics YOLO model (``pip install -e ".[yolo]"``).

    The default ``yolov8n.pt`` weights are trained on COCO and provide the ``person``
    class used by the crowd and fall rules. Custom weights trained with
    ``guardian train`` add classes such as ``fight``, ``fire``, ``smoke`` or ``fall``.
    """

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf: float = 0.25,
        imgsz: int = 640,
        device: str | None = "cpu",
        classes: Sequence[str] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "UltralyticsDetector needs the 'yolo' extra: pip install -e \".[yolo]\""
            ) from exc

        self.model: Any = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.keep = set(classes) if classes else None
        names = getattr(self.model, "names", {}) or {}
        logger.info("Loaded %s with %d classes", weights, len(names))

    def detect(self, frame: np.ndarray) -> list[Detection]:  # pragma: no cover - needs weights
        results = self.model.predict(
            frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
        )
        return results_to_detections(results[0], keep=self.keep)


def results_to_detections(result: Any, keep: set[str] | None = None) -> list[Detection]:
    """Convert one Ultralytics ``Results`` object into ``Detection`` objects."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    names = result.names
    xyxy = _to_numpy(boxes.xyxy)
    confs = _to_numpy(boxes.conf)
    cls_ids = _to_numpy(boxes.cls).astype(int)
    detections = []
    for box, conf, cls_id in zip(xyxy, confs, cls_ids, strict=True):
        name = str(names[int(cls_id)])
        if keep is not None and name not in keep:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        detections.append(Detection(name, float(conf), (x1, y1, x2, y2)))
    return detections


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)
