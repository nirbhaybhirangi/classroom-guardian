"""Rule engine: turns detections and tracks into alerts.

Each rule looks at one frame's ``FrameContext`` and keeps whatever state it needs
(how long a condition has held, a k-of-n window, a cooldown). Time is passed in as a
number of seconds so the rules behave the same on live video, recorded files and
scripted tests.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

from classroom_guardian.config import (
    ClassRuleConfig,
    CrowdConfig,
    FallConfig,
    GuardianConfig,
    ZoneConfig,
)
from classroom_guardian.detection import BBox, Detection
from classroom_guardian.tracking import Track


@dataclass
class Alert:
    type: str
    severity: str
    t: float
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    boxes: list[BBox] = field(default_factory=list)


@dataclass
class FrameContext:
    t: float
    frame_index: int
    frame_size: tuple[int, int]  # (width, height)
    detections: list[Detection]
    tracks: list[Track]  # all live tracks; ``track.missed == 0`` if seen this frame


class Cooldown:
    """Debounce: after an alert for ``key``, stay quiet for ``seconds``."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._last: dict[Hashable, float] = {}

    def ready(self, key: Hashable, t: float) -> bool:
        last = self._last.get(key)
        return last is None or t - last >= self.seconds

    def trigger(self, key: Hashable, t: float) -> None:
        self._last[key] = t

    def reset(self) -> None:
        self._last.clear()


class Persistence:
    """Measures how long a condition has been continuously true, per key."""

    def __init__(self) -> None:
        self._since: dict[Hashable, float] = {}

    def update(self, key: Hashable, active: bool, t: float) -> float | None:
        """Return seconds the condition has held (0.0 on the first frame) or None."""
        if not active:
            self._since.pop(key, None)
            return None
        since = self._since.setdefault(key, t)
        return t - since

    def since(self, key: Hashable) -> float | None:
        return self._since.get(key)

    def active_keys(self) -> list[Hashable]:
        return list(self._since)

    def forget(self, key: Hashable) -> None:
        self._since.pop(key, None)

    def reset(self) -> None:
        self._since.clear()


def point_in_polygon(x: float, y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Ray casting test: count how many polygon edges a ray to the right crosses."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


class Rule(ABC):
    name: str

    @abstractmethod
    def evaluate(self, ctx: FrameContext) -> list[Alert]: ...

    @abstractmethod
    def reset(self) -> None: ...


class CrowdRule(Rule):
    """Too many people in the frame, or in a zone, for at least ``duration_s``."""

    name = "crowd"

    def __init__(self, cfg: CrowdConfig) -> None:
        self.cfg = cfg
        self.persistence = Persistence()
        self.cooldown = Cooldown(cfg.cooldown_s)

    def evaluate(self, ctx: FrameContext) -> list[Alert]:
        people = [
            d
            for d in ctx.detections
            if d.cls_name == self.cfg.person_class and d.conf >= self.cfg.min_conf
        ]
        alerts = []
        if self.cfg.min_persons is not None:
            alert = self._check("frame", people, self.cfg.min_persons, ctx.t, zone=None)
            if alert:
                alerts.append(alert)
        width, height = ctx.frame_size
        for zone in self.cfg.zones:
            inside = [p for p in people if _in_zone(p, zone, width, height)]
            alert = self._check(f"zone:{zone.name}", inside, zone.min_persons, ctx.t, zone=zone)
            if alert:
                alerts.append(alert)
        return alerts

    def _check(
        self,
        key: str,
        people: list[Detection],
        threshold: int,
        t: float,
        zone: ZoneConfig | None,
    ) -> Alert | None:
        held = self.persistence.update(key, len(people) >= threshold, t)
        if held is None or held < self.cfg.duration_s or not self.cooldown.ready(key, t):
            return None
        self.cooldown.trigger(key, t)
        where = f"zone '{zone.name}'" if zone else "frame"
        return Alert(
            type="crowd",
            severity=self.cfg.severity,
            t=t,
            message=f"{len(people)} people in {where} for {held:.1f}s (threshold {threshold})",
            details={
                "count": len(people),
                "threshold": threshold,
                "zone": zone.name if zone else None,
                "duration_s": round(held, 2),
            },
            boxes=[p.xyxy for p in people],
        )

    def reset(self) -> None:
        self.persistence.reset()
        self.cooldown.reset()


def _in_zone(det: Detection, zone: ZoneConfig, width: int, height: int) -> bool:
    fx, fy = det.foot_point
    return point_in_polygon(fx / width, fy / height, zone.polygon)


class FallRule(Rule):
    """A person lying down: box wider than tall for ``duration_s``, or a ``fall`` class.

    With ``require_drop`` the episode only counts if the box centre dropped by at least
    ``drop_ratio`` times the earlier (standing) box height within ``drop_window_s``
    before the person became horizontal. That filters out people who were already
    sitting or lying on the floor when they entered the view.
    """

    name = "fall"

    def __init__(self, cfg: FallConfig) -> None:
        self.cfg = cfg
        self.persistence = Persistence()
        self.cooldown = Cooldown(cfg.cooldown_s)
        self._drop_ok: dict[int, bool] = {}

    def evaluate(self, ctx: FrameContext) -> list[Alert]:
        live_ids = {track.track_id for track in ctx.tracks}
        for key in self.persistence.active_keys():
            if key not in live_ids:  # track deleted by the tracker
                self.persistence.forget(key)
                self._drop_ok.pop(key, None)

        alerts = []
        for track in ctx.tracks:
            if track.missed > 0:
                continue  # keep the state for a short detection gap
            tid = track.track_id
            source = self._fall_source(track)
            was_down = self.persistence.since(tid) is not None
            held = self.persistence.update(tid, source is not None, ctx.t)
            if held is None:
                self._drop_ok.pop(tid, None)
                continue
            if not was_down:  # first frame of a new "down" episode
                self._drop_ok[tid] = self._dropped(track, ctx.t)
            needs_drop = self.cfg.require_drop and source == "aspect_ratio"
            if needs_drop and not self._drop_ok[tid]:
                continue
            if held < self.cfg.duration_s or not self.cooldown.ready(tid, ctx.t):
                continue
            self.cooldown.trigger(tid, ctx.t)
            ratio = track.width / max(track.height, 1e-6)
            alerts.append(
                Alert(
                    type="fall",
                    severity=self.cfg.severity,
                    t=ctx.t,
                    message=f"Possible fall: track {tid} down for {held:.1f}s",
                    details={
                        "track_id": tid,
                        "source": source,
                        "aspect_ratio": round(ratio, 2),
                        "duration_s": round(held, 2),
                    },
                    boxes=[track.bbox],
                )
            )
        return alerts

    def _fall_source(self, track: Track) -> str | None:
        if track.conf < self.cfg.min_conf:
            return None
        if track.cls_name in self.cfg.fall_classes:
            return "fall_class"
        is_person = track.cls_name == self.cfg.person_class
        if is_person and track.width / max(track.height, 1e-6) > self.cfg.aspect_ratio:
            return "aspect_ratio"
        return None

    def _dropped(self, track: Track, t: float) -> bool:
        """Did the centre move down by enough just before ``t``?"""
        earlier = [(ts, box) for ts, box in track.history if t - self.cfg.drop_window_s <= ts < t]
        if not earlier:
            return False
        _, top_box = min(earlier, key=lambda item: (item[1][1] + item[1][3]) / 2.0)
        top_cy = (top_box[1] + top_box[3]) / 2.0
        top_height = top_box[3] - top_box[1]
        _, now_cy = track.centroid
        return now_cy - top_cy >= self.cfg.drop_ratio * top_height

    def reset(self) -> None:
        self.persistence.reset()
        self.cooldown.reset()
        self._drop_ok.clear()


class ClassRule(Rule):
    """A model class (e.g. ``fight``, ``fire``) seen in at least k of the last n frames."""

    def __init__(self, cfg: ClassRuleConfig) -> None:
        self.cfg = cfg
        self.name = cfg.name
        self.classes = set(cfg.classes)
        self.window: deque[bool] = deque(maxlen=cfg.n)
        self.cooldown = Cooldown(cfg.cooldown_s)

    def evaluate(self, ctx: FrameContext) -> list[Alert]:
        hits = [
            d for d in ctx.detections if d.cls_name in self.classes and d.conf >= self.cfg.min_conf
        ]
        self.window.append(bool(hits))
        count = sum(self.window)
        if count < self.cfg.k or not self.cooldown.ready(self.name, ctx.t):
            return []
        self.cooldown.trigger(self.name, ctx.t)
        seen = sorted({d.cls_name for d in hits})
        label = "/".join(seen) or self.name
        return [
            Alert(
                type=self.name,
                severity=self.cfg.severity,
                t=ctx.t,
                message=f"{label} in {count} of last {len(self.window)} frames",
                details={
                    "classes": seen,
                    "hits": count,
                    "window": len(self.window),
                    "max_conf": round(max((d.conf for d in hits), default=0.0), 3),
                },
                boxes=[d.xyxy for d in hits],
            )
        ]

    def reset(self) -> None:
        self.window.clear()
        self.cooldown.reset()


class RuleEngine:
    """Runs every enabled rule on each frame."""

    def __init__(self, rules: list[Rule]) -> None:
        self.rules = rules

    @classmethod
    def from_config(cls, cfg: GuardianConfig) -> RuleEngine:
        rules: list[Rule] = []
        if cfg.crowd.enabled:
            rules.append(CrowdRule(cfg.crowd))
        if cfg.fall.enabled:
            rules.append(FallRule(cfg.fall))
        rules.extend(ClassRule(rc) for rc in cfg.class_rules)
        return cls(rules)

    def evaluate(self, ctx: FrameContext) -> list[Alert]:
        alerts: list[Alert] = []
        for rule in self.rules:
            alerts.extend(rule.evaluate(ctx))
        return alerts

    def reset(self) -> None:
        for rule in self.rules:
            rule.reset()
