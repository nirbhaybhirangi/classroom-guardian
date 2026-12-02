from pathlib import Path

import pytest

from classroom_guardian.config import (
    ClassRuleConfig,
    CrowdConfig,
    FallConfig,
    GuardianConfig,
    ZoneConfig,
    load_config,
)
from classroom_guardian.detection import Detection
from classroom_guardian.rules import (
    ClassRule,
    Cooldown,
    CrowdRule,
    FallRule,
    FrameContext,
    Persistence,
    RuleEngine,
    point_in_polygon,
)
from classroom_guardian.tracking import Tracker

ROOT = Path(__file__).resolve().parents[1]
FPS = 10.0
SIZE = (640, 480)


def people(n, conf=0.9, y=100):
    """n standing people side by side (40x100 px boxes)."""
    return [
        Detection("person", conf, (10.0 + 50 * i, y, 50.0 + 50 * i, y + 100.0)) for i in range(n)
    ]


def ctx(i, detections, tracks=None):
    return FrameContext(
        t=i / FPS, frame_index=i, frame_size=SIZE, detections=detections, tracks=tracks or []
    )


def run_frames(rule, frames, tracker=None):
    """Feed a list of per-frame detection lists; return (frame_index, alert) pairs."""
    fired = []
    for i, dets in enumerate(frames):
        tracks = []
        if tracker is not None:
            tracker.update(dets, i / FPS)
            tracks = tracker.tracks
        for alert in rule.evaluate(ctx(i, dets, tracks)):
            fired.append((i, alert))
    return fired


# -- helpers ---------------------------------------------------------------


def test_cooldown():
    cd = Cooldown(5.0)
    assert cd.ready("a", 0.0)
    cd.trigger("a", 0.0)
    assert not cd.ready("a", 4.9)
    assert cd.ready("b", 1.0)
    assert cd.ready("a", 5.0)


def test_persistence_resets_when_condition_breaks():
    p = Persistence()
    assert p.update("k", True, 1.0) == 0.0
    assert p.update("k", True, 3.5) == 2.5
    assert p.update("k", False, 4.0) is None
    assert p.update("k", True, 5.0) == 0.0


def test_point_in_polygon():
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    assert point_in_polygon(0.5, 0.5, square)
    assert not point_in_polygon(1.5, 0.5, square)
    triangle = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    assert point_in_polygon(0.2, 0.2, triangle)
    assert not point_in_polygon(0.8, 0.8, triangle)


# -- crowd -----------------------------------------------------------------


def test_crowd_triggers_only_after_duration():
    rule = CrowdRule(CrowdConfig(min_persons=5, duration_s=2.0, cooldown_s=100))
    fired = run_frames(rule, [people(6)] * 40)
    assert [i for i, _ in fired] == [20]  # 2.0 s at 10 fps
    alert = fired[0][1]
    assert alert.type == "crowd"
    assert alert.details["count"] == 6
    assert alert.details["zone"] is None
    assert len(alert.boxes) == 6


def test_crowd_below_threshold_or_low_conf_does_not_trigger():
    rule = CrowdRule(CrowdConfig(min_persons=5, duration_s=0.0, min_conf=0.5))
    assert run_frames(rule, [people(4)] * 10) == []
    assert run_frames(rule, [people(6, conf=0.3)] * 10) == []


def test_crowd_timer_resets_when_group_disperses():
    rule = CrowdRule(CrowdConfig(min_persons=5, duration_s=2.0))
    frames = [people(6)] * 15 + [people(2)] + [people(6)] * 25
    fired = run_frames(rule, frames)
    assert [i for i, _ in fired] == [36]  # restarted at frame 16


def test_crowd_cooldown_limits_repeats():
    rule = CrowdRule(CrowdConfig(min_persons=3, duration_s=0.0, cooldown_s=3.0))
    fired = run_frames(rule, [people(4)] * 100)  # 10 seconds
    assert [i for i, _ in fired] == [0, 30, 60, 90]


def test_crowd_zone_counts_people_by_foot_point():
    zone = ZoneConfig(
        name="left", polygon=[(0.0, 0.0), (0.25, 0.0), (0.25, 1.0), (0.0, 1.0)], min_persons=2
    )
    rule = CrowdRule(CrowdConfig(min_persons=None, duration_s=0.0, zones=[zone]))
    # People at x centres 30, 80, 130, 180: only the first three are in x < 160 px.
    fired = run_frames(rule, [people(4)])
    assert len(fired) == 1
    alert = fired[0][1]
    assert alert.details["zone"] == "left"
    assert alert.details["count"] == 3


# -- fall ------------------------------------------------------------------


def standing(x=100, y=100):
    return Detection("person", 0.9, (x, y, x + 40.0, y + 100.0))


def lying(x=100, y=160):
    return Detection("person", 0.9, (x - 30.0, y, x + 70.0, y + 40.0))


def test_fall_after_lying_for_duration():
    rule = FallRule(FallConfig(duration_s=2.0, cooldown_s=100))
    frames = [[standing()]] * 5 + [[lying()]] * 30
    fired = run_frames(rule, frames, tracker=Tracker())
    assert [i for i, _ in fired] == [25]  # lying from frame 5, +2 s
    details = fired[0][1].details
    assert details["source"] == "aspect_ratio"
    assert details["aspect_ratio"] == pytest.approx(2.5)
    assert details["track_id"] == 1


def test_fall_short_bend_does_not_trigger():
    rule = FallRule(FallConfig(duration_s=2.0))
    frames = ([[standing()]] * 5 + [[lying()]] * 10) * 3  # 1 s down each time
    assert run_frames(rule, frames, tracker=Tracker()) == []


def test_fall_survives_short_detection_gap():
    rule = FallRule(FallConfig(duration_s=2.0))
    frames = [[standing()]] * 5 + [[lying()]] * 10 + [[]] * 2 + [[lying()]] * 15
    fired = run_frames(rule, frames, tracker=Tracker(max_missed=5))
    assert [i for i, _ in fired] == [25]


def test_fall_cooldown_per_track():
    rule = FallRule(FallConfig(duration_s=0.0, cooldown_s=5.0))
    fired = run_frames(rule, [[lying()]] * 120, tracker=Tracker())  # 12 seconds
    assert [i for i, _ in fired] == [0, 50, 100]


def test_fall_require_drop_rejects_person_already_lying():
    rule = FallRule(FallConfig(duration_s=1.0, require_drop=True))
    assert run_frames(rule, [[lying()]] * 30, tracker=Tracker()) == []


def test_fall_require_drop_accepts_sudden_fall():
    rule = FallRule(FallConfig(duration_s=1.0, require_drop=True, drop_ratio=0.25))
    # Standing box centre y = 150; lying box centre y = 180: drop 30 px >= 0.25 * 100 px.
    frames = [[standing()]] * 5 + [[lying()]] * 20
    fired = run_frames(rule, frames, tracker=Tracker(max_centroid_ratio=1.0))
    assert [i for i, _ in fired] == [15]


def test_fall_class_from_custom_weights_triggers():
    rule = FallRule(FallConfig(duration_s=1.0, require_drop=True))
    fall_det = Detection("fall", 0.8, (100.0, 100.0, 160.0, 200.0))  # not wide, but a class
    fired = run_frames(rule, [[fall_det]] * 20, tracker=Tracker())
    assert [i for i, _ in fired] == [10]
    assert fired[0][1].details["source"] == "fall_class"


# -- class rule ------------------------------------------------------------


def fight(conf=0.8):
    return Detection("fight", conf, (0.0, 0.0, 100.0, 100.0))


def test_class_rule_k_of_n():
    rule = ClassRule(ClassRuleConfig(name="fight", classes=["fight"], k=3, n=5, cooldown_s=100))
    pattern = [[fight()], [], [fight()], [], [fight()], [], []]
    fired = run_frames(rule, pattern)
    assert [i for i, _ in fired] == [4]
    alert = fired[0][1]
    assert alert.type == "fight"
    assert alert.details["hits"] == 3
    assert alert.details["window"] == 5


def test_class_rule_sparse_hits_never_reach_k():
    rule = ClassRule(ClassRuleConfig(name="fight", classes=["fight"], k=3, n=5))
    pattern = ([[fight()]] + [[]] * 4) * 10  # one hit per five frames
    assert run_frames(rule, pattern) == []


def test_class_rule_ignores_low_confidence_and_other_classes():
    rule = ClassRule(ClassRuleConfig(name="fire", classes=["fire", "smoke"], k=1, n=1))
    assert run_frames(rule, [[fight()], [Detection("fire", 0.1, (0, 0, 1, 1))]]) == []
    fired = run_frames(rule, [[Detection("smoke", 0.9, (0, 0, 1, 1))]])
    assert fired[0][1].details["classes"] == ["smoke"]


def test_class_rule_cooldown():
    rule = ClassRule(ClassRuleConfig(name="fire", classes=["fire"], k=1, n=1, cooldown_s=2.0))
    fired = run_frames(rule, [[Detection("fire", 0.9, (0, 0, 1, 1))]] * 50)
    assert [i for i, _ in fired] == [0, 20, 40]


# -- engine and config -------------------------------------------------------


def test_engine_from_default_yaml():
    cfg = load_config(ROOT / "configs" / "rules.yaml")
    engine = RuleEngine.from_config(cfg)
    assert [r.name for r in engine.rules] == ["crowd", "fall", "fight", "fire"]
    assert cfg.crowd.zones[0].name == "front-door"


def test_engine_runs_all_rules_and_resets():
    cfg = GuardianConfig(
        crowd=CrowdConfig(min_persons=2, duration_s=0.0),
        class_rules=[ClassRuleConfig(name="fight", classes=["fight"], k=1, n=1)],
    )
    engine = RuleEngine.from_config(cfg)
    alerts = engine.evaluate(ctx(0, people(3) + [fight()]))
    assert sorted(a.type for a in alerts) == ["crowd", "fight"]
    assert engine.evaluate(ctx(1, people(3) + [fight()])) == []  # cooldown
    engine.reset()
    assert len(engine.evaluate(ctx(2, people(3) + [fight()]))) == 2


def test_still_image_config_drops_persistence():
    cfg = GuardianConfig().for_still_image()
    assert cfg.crowd.duration_s == 0.0
    assert cfg.fall.duration_s == 0.0
    assert all(rc.k == rc.n == 1 for rc in cfg.class_rules)
    assert GuardianConfig().crowd.duration_s == 3.0  # original untouched


def test_config_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="k"):
        ClassRuleConfig(name="x", classes=["x"], k=5, n=3)
    with pytest.raises(ValueError, match="normalised"):
        ZoneConfig(name="z", polygon=[(0, 0), (2, 0), (0, 1)], min_persons=1)
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    assert load_config(empty) == GuardianConfig()
