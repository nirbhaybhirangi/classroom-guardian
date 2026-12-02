"""A synthetic classroom scene for running the full pipeline without a model.

Six people are drawn as simple shapes on a plain background. Five of them walk to
the front-door zone (crowding) and one falls and stays down (fall). The scene comes
with a matching detection script for ``FakeDetector``, so the tracker, rules, events
and annotation code all run exactly as they would on real video. Everything here is
synthetic: it demonstrates the logic, not detection accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from classroom_guardian.config import GuardianConfig, ZoneConfig
from classroom_guardian.detection import Detection

WIDTH, HEIGHT = 640, 360
PERSON_W, PERSON_H = 30, 80

# Matches the "front-door" zone in configs/rules.yaml.
SCENE_ZONE = ZoneConfig(
    name="front-door",
    polygon=[(0.0, 0.55), (0.3, 0.55), (0.3, 1.0), (0.0, 1.0)],
    min_persons=4,
)

# (start foot point, end foot point) for the five people who gather at the door.
WALKERS = [
    ((500, 200), (40, 280)),
    ((560, 260), (90, 300)),
    ((450, 330), (140, 270)),
    ((600, 320), (60, 340)),
    ((520, 240), (120, 330)),
]
FALL_FRAME = 60


@dataclass
class SyntheticScene:
    frames: list[np.ndarray]
    script: list[list[Detection]]
    fps: float


def scene_config() -> GuardianConfig:
    """Default rules plus the scene's door zone."""
    cfg = GuardianConfig()
    cfg.crowd.zones = [SCENE_ZONE]
    return cfg


def _lerp(a: tuple[int, int], b: tuple[int, int], u: float) -> tuple[float, float]:
    u = min(1.0, max(0.0, u))
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)


def _standing_box(foot: tuple[float, float]) -> tuple[float, float, float, float]:
    x, y = foot
    return (x - PERSON_W / 2, y - PERSON_H, x + PERSON_W / 2, y)


def _lying_box(foot: tuple[float, float]) -> tuple[float, float, float, float]:
    x, y = foot
    return (x - 40, y - 30, x + 40, y)


def _background() -> np.ndarray:
    img = np.full((HEIGHT, WIDTH, 3), (205, 200, 195), dtype=np.uint8)
    img[: int(HEIGHT * 0.35)] = (180, 170, 160)  # back wall
    cv2.rectangle(img, (200, 20), (440, 90), (60, 90, 60), -1)  # board
    for col in range(3):  # desks
        for row in range(2):
            x, y = 260 + col * 120, 170 + row * 90
            cv2.rectangle(img, (x, y), (x + 70, y + 25), (120, 150, 180), -1)
    cv2.putText(img, "SYNTHETIC SCENE", (WIDTH - 210, HEIGHT - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1, cv2.LINE_AA)  # fmt: skip
    return img


def _draw_person(img: np.ndarray, box, color) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    head = (x1 + 6, (y1 + y2) // 2) if x2 - x1 > y2 - y1 else ((x1 + x2) // 2, y1 + 6)
    cv2.circle(img, head, 7, (40, 60, 90), -1)


def make_scene(n_frames: int = 150, fps: float = 10.0) -> SyntheticScene:
    background = _background()
    colors = [(170, 90, 60), (60, 120, 170), (90, 160, 90), (150, 70, 140), (70, 150, 160)]
    frames, script = [], []
    for i in range(n_frames):
        frame = background.copy()
        detections = []
        for k, (start, end) in enumerate(WALKERS):
            foot = _lerp(start, end, (i - 5 * k) / 40)
            box = _standing_box(foot)
            _draw_person(frame, box, colors[k])
            detections.append(Detection("person", 0.9, box))

        faller_foot = _lerp((300, 300), (420, 300), i / FALL_FRAME)
        box = _standing_box(faller_foot) if i < FALL_FRAME else _lying_box(faller_foot)
        _draw_person(frame, box, (50, 80, 200))
        detections.append(Detection("person", 0.9, box))

        frames.append(frame)
        script.append(detections)
    return SyntheticScene(frames=frames, script=script, fps=fps)
