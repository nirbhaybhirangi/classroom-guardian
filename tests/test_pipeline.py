import numpy as np
import pytest

from classroom_guardian.config import ClassRuleConfig, GuardianConfig
from classroom_guardian.detection import Detection, FakeDetector
from classroom_guardian.events import EventDispatcher, SQLiteSink, query_events
from classroom_guardian.pipeline import (
    ArraySource,
    ImageSource,
    Pipeline,
    draw_annotations,
    open_source,
)
from classroom_guardian.rules import Alert, RuleEngine
from classroom_guardian.simulate import FALL_FRAME, SCENE_ZONE, make_scene, scene_config
from classroom_guardian.tracking import Tracker


def build(scene, cfg=None, detect_every=1, dispatcher=None):
    cfg = cfg or scene_config()
    return Pipeline(
        detector=FakeDetector(scene.script[::detect_every]),
        engine=RuleEngine.from_config(cfg),
        tracker=Tracker(),
        dispatcher=dispatcher,
        detect_every=detect_every,
        zones=cfg.crowd.zones,
    )


@pytest.fixture(scope="module")
def scene():
    return make_scene(n_frames=150, fps=10.0)


def test_synthetic_scene_triggers_fall_and_zone_crowd(scene, tmp_path):
    sink = SQLiteSink(tmp_path / "events.db")
    dispatcher = EventDispatcher([sink], snapshot_dir=tmp_path / "snaps")
    pipeline = build(scene, dispatcher=dispatcher)

    fired = []
    for i, (frame, t) in enumerate(ArraySource(scene.frames, scene.fps)):
        result = pipeline.process(frame, t, i)
        fired.extend((i, a) for a in result.alerts)
        assert result.annotated is not None and result.annotated.shape == frame.shape
    sink.close()

    falls = [(i, a) for i, a in fired if a.type == "fall"]
    crowds = [(i, a) for i, a in fired if a.type == "crowd"]
    # The person lies down at FALL_FRAME and the fall rule needs 2.0 s at 10 fps.
    assert [i for i, _ in falls] == [FALL_FRAME + 20]
    assert len(crowds) == 1
    assert crowds[0][1].details["zone"] == SCENE_ZONE.name
    assert crowds[0][1].details["count"] >= SCENE_ZONE.min_persons

    events = query_events(tmp_path / "events.db", last=10)
    assert sorted(e.type for e in events) == ["crowd", "fall"]
    for event in events:
        assert event.snapshot_path and (tmp_path / "snaps").exists()


def test_frame_skip_runs_detector_every_kth_frame(scene):
    pipeline = build(scene, detect_every=3)
    summary = pipeline.run(ArraySource(scene.frames, scene.fps))
    assert summary.frames == 150
    assert summary.detector_runs == 50
    assert pipeline.detector.calls == 50
    # Rules still see the fall, at most one skipped interval later.
    assert summary.alerts["fall"] == 1


def test_run_writes_video_and_respects_max_frames(scene, tmp_path):
    out = tmp_path / "out.mp4"
    summary = build(scene).run(ArraySource(scene.frames, scene.fps), save_path=out, max_frames=30)
    assert summary.frames == 30
    assert out.exists() and out.stat().st_size > 0
    assert summary.fps > 0


def test_still_image_mode_saves_annotated_image(tmp_path):
    import cv2

    frame = np.full((240, 320, 3), 200, dtype=np.uint8)
    image = tmp_path / "synthetic_input.png"
    cv2.imwrite(str(image), frame)
    people = [
        Detection("person", 0.9, (10.0 + 40 * i, 50.0, 40.0 + 40 * i, 150.0)) for i in range(3)
    ]
    cfg = GuardianConfig().for_still_image()
    cfg.crowd.min_persons = 3
    pipeline = Pipeline(FakeDetector([people]), RuleEngine.from_config(cfg))

    source = open_source(str(image))
    assert isinstance(source, ImageSource) and source.is_still
    out = tmp_path / "annotated.jpg"
    summary = pipeline.run(source, save_path=out)
    assert summary.alerts["crowd"] == 1
    saved = cv2.imread(str(out))
    assert saved.shape == frame.shape
    assert not np.array_equal(saved, frame)  # something was drawn


def test_class_rule_through_pipeline():
    frames = [np.zeros((120, 160, 3), dtype=np.uint8)] * 10
    fire = Detection("fire", 0.8, (10.0, 10.0, 50.0, 50.0))
    cfg = GuardianConfig(class_rules=[ClassRuleConfig(name="fire", classes=["fire"], k=3, n=5)])
    pipeline = Pipeline(FakeDetector([[fire]] * 10), RuleEngine.from_config(cfg))
    summary = pipeline.run(ArraySource(frames))
    assert summary.alerts == {"fire": 1}


def test_open_source_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_source(str(tmp_path / "missing.mp4"))
    with pytest.raises(FileNotFoundError):
        open_source(str(tmp_path / "missing.jpg"))


def test_invalid_detect_every():
    with pytest.raises(ValueError):
        Pipeline(FakeDetector([]), RuleEngine([]), detect_every=0)


def test_draw_annotations_does_not_modify_input():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    alert = Alert("crowd", "medium", 0.0, "test", boxes=[(10, 10, 50, 50)])
    out = draw_annotations(
        frame,
        tracks=[],
        detections=[Detection("person", 0.9, (5, 5, 40, 90))],
        alerts=[alert],
        zones=[SCENE_ZONE],
        fps=12.3,
    )
    assert frame.sum() == 0
    assert out.sum() > 0
