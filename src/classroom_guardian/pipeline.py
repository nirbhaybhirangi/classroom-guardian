"""Video pipeline: source -> detector (every k-th frame) -> tracker -> rules -> events.

The pipeline also draws an annotated frame (boxes, track IDs, zones, active alerts,
processing FPS) that is used for the preview window, the optional output video and
the per-event snapshots.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from classroom_guardian.config import ZoneConfig
from classroom_guardian.detection import Detection, Detector
from classroom_guardian.events import Event, EventDispatcher
from classroom_guardian.rules import Alert, FrameContext, RuleEngine
from classroom_guardian.tracking import Track, Tracker

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")

# BGR colours
COLORS = {
    "person": (80, 200, 80),
    "fall": (200, 80, 200),
    "fallen": (200, 80, 200),
    "fight": (40, 40, 230),
    "violence": (40, 40, 230),
    "fire": (0, 140, 255),
    "smoke": (160, 160, 160),
}
DEFAULT_COLOR = (230, 180, 60)
ALERT_COLOR = (0, 0, 255)


# -- sources -------------------------------------------------------------------


def is_image_path(source: str) -> bool:
    return Path(source).suffix.lower() in IMAGE_EXTENSIONS


class ArraySource:
    """Frames already in memory (tests, synthetic demo). Time = index / fps."""

    def __init__(self, frames: Sequence[np.ndarray], fps: float = 10.0) -> None:
        self.frames = frames
        self.fps = fps
        self.is_still = False

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        for i, frame in enumerate(self.frames):
            yield frame, i / self.fps

    def release(self) -> None:
        pass


class ImageSource(ArraySource):
    """A single still image."""

    def __init__(self, path: str | Path) -> None:
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        super().__init__([frame], fps=1.0)
        self.is_still = True


class VideoSource:
    """Webcam index, video file or network stream through OpenCV.

    Files use their own frame rate for timestamps so rules behave the same however
    fast the file is processed. Webcams and streams use wall-clock time.
    """

    def __init__(self, source: str | int) -> None:
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source!r}")
        self.live = isinstance(source, int) or str(source).lower().startswith(STREAM_PREFIXES)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 25.0
        self.is_still = False

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        start = time.monotonic()
        index = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            t = time.monotonic() - start if self.live else index / self.fps
            index += 1
            yield frame, t

    def release(self) -> None:
        self.cap.release()


def open_source(source: str) -> ArraySource | VideoSource:
    """``"0"`` -> webcam 0, ``*.jpg`` -> still image, anything else -> file or stream."""
    if source.isdigit():
        return VideoSource(int(source))
    if is_image_path(source):
        return ImageSource(source)
    if not source.lower().startswith(STREAM_PREFIXES) and not Path(source).exists():
        raise FileNotFoundError(f"Video file not found: {source}")
    return VideoSource(source)


# -- drawing -------------------------------------------------------------------


def draw_annotations(
    frame: np.ndarray,
    tracks: Iterable[Track],
    detections: Iterable[Detection] = (),
    alerts: Iterable[Alert] = (),
    zones: Iterable[ZoneConfig] = (),
    fps: float | None = None,
) -> np.ndarray:
    """Return a copy of ``frame`` with boxes, zones, alert banner and FPS drawn on it."""
    out = frame.copy()
    height, width = out.shape[:2]
    scale = max(0.55, min(width, height) / 800)
    thickness = max(1, round(2 * scale))

    for zone in zones:
        pts = np.array([(x * width, y * height) for x, y in zone.polygon], dtype=np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=(255, 200, 0), thickness=thickness)
        corner = (int(pts[:, 0].min()) + 4, int(pts[:, 1].max()) - 6)
        _label(out, f"zone: {zone.name}", corner, (255, 200, 0), scale)

    tracked = list(tracks)
    for track in tracked:
        color = COLORS.get(track.cls_name, DEFAULT_COLOR)
        _box(out, track.bbox, color, thickness)
        _label(
            out,
            f"{track.cls_name} #{track.track_id} {track.conf:.2f}",
            _top_left(track),
            color,
            scale,
        )
    if not tracked:  # no tracker output (e.g. drawing raw detections)
        for det in detections:
            color = COLORS.get(det.cls_name, DEFAULT_COLOR)
            _box(out, det.xyxy, color, thickness)
            _label(
                out,
                f"{det.cls_name} {det.conf:.2f}",
                (int(det.xyxy[0]), int(det.xyxy[1])),
                color,
                scale,
            )

    active = list(alerts)
    for alert in active:
        for box in alert.boxes:
            _box(out, box, ALERT_COLOR, thickness + 1)
    line_h = int(28 * scale) + 8
    for i, alert in enumerate(active[:5]):
        text = f"ALERT {alert.type.upper()}: {alert.message}"
        _label(out, text, (8, 8 + line_h * (i + 1)), ALERT_COLOR, scale * 1.1, filled=True)

    if fps is not None:
        text = f"{fps:.1f} FPS"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, 1)
        _label(out, text, (width - tw - 16, height - 10), (255, 255, 255), scale, filled=True)
    return out


def _top_left(track: Track) -> tuple[int, int]:
    return int(track.bbox[0]), int(track.bbox[1])


def _box(img: np.ndarray, box, color, thickness: int) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def _label(img, text, origin, color, scale, filled: bool = False) -> None:
    x, y = int(origin[0]), int(origin[1])
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, round(scale * 1.5))
    size = scale * 0.8
    (tw, th), base = cv2.getTextSize(text, font, size, thick)
    x = max(0, min(x, img.shape[1] - tw - 6))  # keep the label inside the image
    y = max(y, th + 4)
    if filled:
        cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + base), (0, 0, 0), -1)
    else:
        cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y), color, -1)
        color = (0, 0, 0)
    cv2.putText(img, text, (x + 2, y - 2), font, size, color, thick, cv2.LINE_AA)


# -- pipeline ------------------------------------------------------------------


@dataclass
class FrameResult:
    frame_index: int
    t: float
    ran_detector: bool
    detections: list[Detection]
    tracks: list[Track]
    alerts: list[Alert]
    events: list[Event]
    annotated: np.ndarray | None


@dataclass
class RunSummary:
    frames: int = 0
    detector_runs: int = 0
    elapsed_s: float = 0.0
    alerts: Counter[str] = field(default_factory=Counter)
    events: list[Event] = field(default_factory=list)

    @property
    def fps(self) -> float:
        return self.frames / self.elapsed_s if self.elapsed_s > 0 else 0.0


class Pipeline:
    def __init__(
        self,
        detector: Detector,
        engine: RuleEngine,
        tracker: Tracker | None = None,
        dispatcher: EventDispatcher | None = None,
        detect_every: int = 1,
        zones: Sequence[ZoneConfig] = (),
        alert_display_s: float = 3.0,
        draw: bool = True,
    ) -> None:
        if detect_every < 1:
            raise ValueError("detect_every must be >= 1")
        self.detector = detector
        self.engine = engine
        self.tracker = tracker or Tracker()
        self.dispatcher = dispatcher
        self.detect_every = detect_every
        self.zones = list(zones)
        self.alert_display_s = alert_display_s
        self.draw = draw
        self._detections: list[Detection] = []
        self._recent: list[Alert] = []
        self._fps: float | None = None
        self._last_tick: float | None = None

    def process(self, frame: np.ndarray, t: float, frame_index: int) -> FrameResult:
        ran = frame_index % self.detect_every == 0
        alerts: list[Alert] = []
        if ran:
            self._detections = self.detector.detect(frame)
            self.tracker.update(self._detections, t)
            height, width = frame.shape[:2]
            ctx = FrameContext(
                t=t,
                frame_index=frame_index,
                frame_size=(width, height),
                detections=self._detections,
                tracks=self.tracker.tracks,
            )
            alerts = self.engine.evaluate(ctx)

        self._recent = [a for a in self._recent if t - a.t < self.alert_display_s] + alerts
        visible = [track for track in self.tracker.tracks if track.missed == 0]
        self._tick()

        annotated = None
        if self.draw:
            annotated = draw_annotations(
                frame, visible, self._detections, self._recent, self.zones, self._fps
            )
        events = []
        if self.dispatcher is not None:
            snapshot = annotated if annotated is not None else frame
            events = [self.dispatcher.publish(alert, snapshot) for alert in alerts]
        return FrameResult(
            frame_index, t, ran, list(self._detections), visible, alerts, events, annotated
        )

    def _tick(self) -> None:
        now = time.perf_counter()
        if self._last_tick is not None:
            dt = now - self._last_tick
            if dt > 0:
                inst = 1.0 / dt
                self._fps = inst if self._fps is None else 0.9 * self._fps + 0.1 * inst
        self._last_tick = now

    def run(
        self,
        source: Iterable[tuple[np.ndarray, float]],
        save_path: str | Path | None = None,
        show: bool = False,
        max_frames: int | None = None,
        output_fps: float = 25.0,
    ) -> RunSummary:
        summary = RunSummary()
        writer: cv2.VideoWriter | None = None
        save = Path(save_path) if save_path else None
        if save:
            save.parent.mkdir(parents=True, exist_ok=True)
        preview = _Preview() if show else None
        start = time.perf_counter()
        last: np.ndarray | None = None
        try:
            for index, (frame, t) in enumerate(source):
                if max_frames is not None and index >= max_frames:
                    break
                result = self.process(frame, t, index)
                summary.frames += 1
                summary.detector_runs += int(result.ran_detector)
                summary.alerts.update(a.type for a in result.alerts)
                summary.events.extend(result.events)
                output = result.annotated if result.annotated is not None else frame
                last = output
                if save and save.suffix.lower() not in IMAGE_EXTENSIONS:
                    if writer is None:
                        writer = _open_writer(save, output, output_fps)
                    writer.write(output)
                if preview and preview.enabled and not preview.show(output):
                    break  # user pressed q
        finally:
            if writer is not None:
                writer.release()
            if preview and preview.enabled:
                cv2.destroyAllWindows()
        if save and save.suffix.lower() in IMAGE_EXTENSIONS and last is not None:
            cv2.imwrite(str(save), last)
        summary.elapsed_s = time.perf_counter() - start
        return summary


def _open_writer(path: Path, frame: np.ndarray, fps: float) -> cv2.VideoWriter:
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer


class _Preview:
    """OpenCV preview window; disables itself if OpenCV was built without a GUI."""

    def __init__(self) -> None:
        self.enabled = True

    def show(self, frame: np.ndarray) -> bool:
        """Show a frame. Returns False when the user presses 'q'."""
        try:
            cv2.imshow("Classroom Guardian", frame)
            return (cv2.waitKey(1) & 0xFF) != ord("q")
        except cv2.error:
            self.enabled = False
            logger.warning(
                "This OpenCV build has no GUI support (opencv-python-headless). "
                "Use --headless, or install opencv-python for a preview window."
            )
            return True
