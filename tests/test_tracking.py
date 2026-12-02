import pytest

from classroom_guardian.detection import Detection
from classroom_guardian.tracking import Tracker, centroid, iou


def person(x1, y1, x2, y2, conf=0.9, cls="person"):
    return Detection(cls, conf, (float(x1), float(y1), float(x2), float(y2)))


def test_iou_basic_cases():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    # Half overlap: intersection 50, union 150.
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    # Degenerate boxes do not divide by zero.
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_centroid():
    assert centroid((0, 0, 10, 20)) == (5.0, 10.0)


def test_new_detections_get_sequential_ids():
    tracker = Tracker()
    tracks = tracker.update([person(0, 0, 10, 20), person(100, 0, 110, 20)], t=0.0)
    assert sorted(t.track_id for t in tracks) == [1, 2]


def test_id_is_kept_while_object_moves_slowly():
    tracker = Tracker()
    first = tracker.update([person(0, 0, 50, 100)], t=0.0)[0]
    for step in range(1, 10):
        tracks = tracker.update([person(step * 3, 0, 50 + step * 3, 100)], t=step * 0.1)
        assert len(tracks) == 1
        assert tracks[0].track_id == first.track_id
    track = tracks[0]
    assert track.hits == 10
    assert track.age == 10
    assert track.first_seen == 0.0
    assert track.last_seen == pytest.approx(0.9)
    assert len(track.history) == 10


def test_centroid_fallback_matches_fast_move_without_overlap():
    tracker = Tracker(iou_threshold=0.3, max_centroid_ratio=0.5)
    first = tracker.update([person(0, 0, 40, 100)], t=0.0)[0]
    # Shifted 40 px right: IoU is 0, centroid moved 40 px (< 0.5 * diagonal ~ 54 px).
    second = tracker.update([person(40, 0, 80, 100)], t=0.1)
    assert [t.track_id for t in second] == [first.track_id]


def test_far_jump_creates_new_track():
    tracker = Tracker()
    tracker.update([person(0, 0, 40, 100)], t=0.0)
    tracks = tracker.update([person(500, 0, 540, 100)], t=0.1)
    assert [t.track_id for t in tracks] == [2]
    assert len(tracker.tracks) == 2  # the old one is kept as missed for now


def test_two_crossing_objects_keep_their_ids():
    tracker = Tracker()
    tracker.update([person(0, 0, 40, 100), person(200, 0, 240, 100)], t=0.0)
    tracks = tracker.update([person(10, 0, 50, 100), person(190, 0, 230, 100)], t=0.1)
    by_x = sorted(tracks, key=lambda t: t.bbox[0])
    assert [t.track_id for t in by_x] == [1, 2]


def test_class_mismatch_is_never_matched():
    tracker = Tracker()
    tracker.update([person(0, 0, 40, 100)], t=0.0)
    tracks = tracker.update([person(0, 0, 40, 100, cls="fire")], t=0.1)
    assert [(t.track_id, t.cls_name) for t in tracks] == [(2, "fire")]


def test_missed_frames_and_deletion():
    tracker = Tracker(max_missed=2)
    tracker.update([person(0, 0, 40, 100)], t=0.0)
    assert tracker.update([], t=0.1) == []
    assert tracker.tracks[0].missed == 1
    tracker.update([], t=0.2)
    assert tracker.tracks[0].missed == 2
    tracker.update([], t=0.3)
    assert tracker.tracks == []


def test_track_recovers_after_short_miss():
    tracker = Tracker(max_missed=3)
    tracker.update([person(0, 0, 40, 100)], t=0.0)
    tracker.update([], t=0.1)
    tracks = tracker.update([person(2, 0, 42, 100)], t=0.2)
    assert [t.track_id for t in tracks] == [1]
    assert tracks[0].missed == 0


def test_history_is_bounded():
    tracker = Tracker(history_len=5)
    for i in range(20):
        tracker.update([person(i, 0, 40 + i, 100)], t=i * 0.1)
    assert len(tracker.tracks[0].history) == 5


def test_best_iou_wins_when_two_detections_overlap_one_track():
    tracker = Tracker()
    tracker.update([person(0, 0, 40, 100)], t=0.0)
    tracks = tracker.update([person(20, 0, 60, 100), person(1, 0, 41, 100)], t=0.1)
    kept = next(t for t in tracks if t.track_id == 1)
    assert kept.bbox == (1.0, 0.0, 41.0, 100.0)
    assert len(tracks) == 2


def test_reset():
    tracker = Tracker()
    tracker.update([person(0, 0, 10, 10)], t=0.0)
    tracker.reset()
    assert tracker.tracks == []
    assert tracker.update([person(0, 0, 10, 10)], t=0.0)[0].track_id == 1
