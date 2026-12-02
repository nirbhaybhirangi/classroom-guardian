"""A small IoU + centroid multi-object tracker.

Rules such as "a person has been lying down for 2 seconds" need to know that the
box in this frame is the same person as the box a moment ago. This tracker gives
each object a stable ID with a short, readable algorithm:

1. Match detections to existing tracks of the same class by IoU (greedy, best first).
2. Match what is left by centroid distance, relative to the track's box size.
3. Unmatched detections start new tracks; unmatched tracks count a missed frame and
   are removed after ``max_missed`` misses.

It is deliberately simpler than SORT/ByteTrack (no Kalman filter), which is enough at
classroom walking speeds and keeps every step easy to test.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from classroom_guardian.detection import BBox, Detection


def iou(a: BBox, b: BBox) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def centroid(box: BBox) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


@dataclass
class Track:
    """A tracked object and its recent history."""

    track_id: int
    cls_name: str
    bbox: BBox
    conf: float
    first_seen: float
    last_seen: float
    hits: int = 1
    age: int = 1
    missed: int = 0
    history: deque[tuple[float, BBox]] = field(default_factory=lambda: deque(maxlen=64))

    @property
    def centroid(self) -> tuple[float, float]:
        return centroid(self.bbox)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def diagonal(self) -> float:
        return math.hypot(self.width, self.height)

    def as_detection(self) -> Detection:
        return Detection(self.cls_name, self.conf, self.bbox)


class Tracker:
    """Greedy IoU/centroid tracker.

    Args:
        iou_threshold: minimum IoU for an IoU match.
        max_centroid_ratio: maximum centroid distance for the fallback match, as a
            multiple of the track's box diagonal.
        max_missed: frames a track may go unmatched before it is deleted.
        history_len: number of (time, bbox) entries kept per track.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_centroid_ratio: float = 0.5,
        max_missed: int = 10,
        history_len: int = 64,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_centroid_ratio = max_centroid_ratio
        self.max_missed = max_missed
        self.history_len = history_len
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    @property
    def tracks(self) -> list[Track]:
        """All live tracks, including ones that were missed in the latest frame."""
        return list(self._tracks.values())

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection], t: float) -> list[Track]:
        """Advance the tracker by one frame and return tracks seen in this frame."""
        tracks = list(self._tracks.values())
        for track in tracks:
            track.age += 1

        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))

        pairs = self._iou_pairs(tracks, detections)
        self._assign(pairs, tracks, detections, unmatched_tracks, unmatched_dets, t)

        pairs = self._centroid_pairs(tracks, detections, unmatched_tracks, unmatched_dets)
        self._assign(pairs, tracks, detections, unmatched_tracks, unmatched_dets, t)

        for ti in unmatched_tracks:
            track = tracks[ti]
            track.missed += 1
            if track.missed > self.max_missed:
                del self._tracks[track.track_id]

        for di in sorted(unmatched_dets):
            self._start_track(detections[di], t)

        return [track for track in self._tracks.values() if track.missed == 0]

    # -- matching helpers -------------------------------------------------

    def _iou_pairs(
        self, tracks: list[Track], detections: list[Detection]
    ) -> list[tuple[float, int, int]]:
        """Candidate (score, track_idx, det_idx) pairs, higher score is better."""
        pairs = []
        for ti, track in enumerate(tracks):
            for di, det in enumerate(detections):
                if det.cls_name != track.cls_name:
                    continue
                score = iou(track.bbox, det.xyxy)
                if score >= self.iou_threshold:
                    pairs.append((score, ti, di))
        return pairs

    def _centroid_pairs(
        self,
        tracks: list[Track],
        detections: list[Detection],
        track_ids: set[int],
        det_ids: set[int],
    ) -> list[tuple[float, int, int]]:
        pairs = []
        for ti in track_ids:
            track = tracks[ti]
            limit = self.max_centroid_ratio * max(track.diagonal, 1.0)
            cx, cy = track.centroid
            for di in det_ids:
                det = detections[di]
                if det.cls_name != track.cls_name:
                    continue
                dx, dy = det.center
                dist = math.hypot(dx - cx, dy - cy)
                if dist <= limit:
                    pairs.append((-dist, ti, di))  # closer is better
        return pairs

    def _assign(
        self,
        pairs: list[tuple[float, int, int]],
        tracks: list[Track],
        detections: list[Detection],
        track_ids: set[int],
        det_ids: set[int],
        t: float,
    ) -> None:
        for _, ti, di in sorted(pairs, key=lambda p: p[0], reverse=True):
            if ti not in track_ids or di not in det_ids:
                continue
            self._update_track(tracks[ti], detections[di], t)
            track_ids.discard(ti)
            det_ids.discard(di)

    def _update_track(self, track: Track, det: Detection, t: float) -> None:
        track.bbox = det.xyxy
        track.conf = det.conf
        track.last_seen = t
        track.hits += 1
        track.missed = 0
        track.history.append((t, det.xyxy))

    def _start_track(self, det: Detection, t: float) -> Track:
        track = Track(
            track_id=self._next_id,
            cls_name=det.cls_name,
            bbox=det.xyxy,
            conf=det.conf,
            first_seen=t,
            last_seen=t,
            history=deque([(t, det.xyxy)], maxlen=self.history_len),
        )
        self._tracks[track.track_id] = track
        self._next_id += 1
        return track
