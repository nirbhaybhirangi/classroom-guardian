import json
import logging
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import httpx
import numpy as np
import pytest

from classroom_guardian.events import (
    ConsoleSink,
    Event,
    EventDispatcher,
    JSONLSink,
    SQLiteSink,
    WebhookSink,
    build_dispatcher,
    query_events,
)
from classroom_guardian.rules import Alert

FIXED = datetime(2026, 12, 2, 10, 30, 0, tzinfo=UTC)


def alert(kind="crowd", t=12.5):
    return Alert(
        type=kind,
        severity="medium",
        t=t,
        message=f"{kind} detected",
        details={"count": 9},
        boxes=[(0, 0, 1, 1)],
    )


def test_event_from_alert_merges_details():
    event = Event.from_alert(alert(), FIXED, source="cam1")
    assert event.ts == "2026-12-02T10:30:00+00:00"
    assert event.details == {
        "message": "crowd detected",
        "media_time_s": 12.5,
        "count": 9,
        "source": "cam1",
    }


def test_sqlite_sink_schema_insert_and_query(tmp_path):
    db = tmp_path / "events.db"
    sink = SQLiteSink(db)
    for i, kind in enumerate(["crowd", "fall", "crowd"]):
        event = Event.from_alert(alert(kind, t=float(i)), FIXED)
        sink.emit(event)
        assert event.id == i + 1
    sink.close()

    with closing(sqlite3.connect(db)) as conn:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(events)")]
    assert columns == ["id", "ts", "type", "severity", "details", "snapshot_path"]

    newest = query_events(db, last=2)
    assert [e.id for e in newest] == [3, 2]
    assert newest[0].details["media_time_s"] == 2.0

    crowds = query_events(db, last=10, event_type="crowd")
    assert [e.id for e in crowds] == [3, 1]


def test_query_missing_db(tmp_path):
    with pytest.raises(FileNotFoundError):
        query_events(tmp_path / "nope.db")


def test_jsonl_sink(tmp_path):
    path = tmp_path / "out" / "events.jsonl"
    sink = JSONLSink(path)
    sink.emit(Event.from_alert(alert("fire"), FIXED))
    sink.emit(Event.from_alert(alert("fight"), FIXED))
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["type"] for line in lines] == ["fire", "fight"]


def test_console_sink_logs_warning(caplog):
    with caplog.at_level(logging.WARNING):
        ConsoleSink().emit(Event.from_alert(alert("fall"), FIXED))
    assert "fall: fall detected" in caplog.text


def test_webhook_posts_json():
    received = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content))
        return httpx.Response(200)

    sink = WebhookSink("https://example.test/hook", transport=httpx.MockTransport(handler))
    sink.emit(Event.from_alert(alert("fight"), FIXED))
    sink.close()
    assert received[0]["type"] == "fight"
    assert received[0]["details"]["count"] == 9
    assert sink.failures == 0


def test_webhook_failure_is_logged_not_raised(caplog):
    sink = WebhookSink(
        "https://example.test/hook",
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
    )
    with caplog.at_level(logging.ERROR):
        sink.emit(Event.from_alert(alert(), FIXED))
    assert sink.failures == 1
    assert "Webhook POST" in caplog.text


class Recorder:
    def __init__(self):
        self.events = []

    def emit(self, event):
        self.events.append(event)

    def close(self):
        pass


class Broken:
    def emit(self, event):
        raise RuntimeError("disk full")

    def close(self):
        pass


def test_dispatcher_saves_snapshot_and_isolates_sink_errors(tmp_path):
    recorder = Recorder()
    dispatcher = EventDispatcher(
        [Broken(), recorder], snapshot_dir=tmp_path / "snaps", clock=lambda: FIXED
    )
    frame = np.full((48, 64, 3), 127, dtype=np.uint8)
    event = dispatcher.publish(alert("fall"), frame)
    assert recorder.events == [event]  # the broken sink did not stop delivery
    assert event.snapshot_path is not None
    assert event.snapshot_path.endswith("20261202T103000_00001_fall.jpg")
    assert (tmp_path / "snaps" / "20261202T103000_00001_fall.jpg").exists()


def test_dispatcher_without_frame_has_no_snapshot(tmp_path):
    recorder = Recorder()
    dispatcher = EventDispatcher([recorder], snapshot_dir=tmp_path)
    assert dispatcher.publish(alert("noise")).snapshot_path is None


def test_build_dispatcher(tmp_path):
    dispatcher = build_dispatcher(
        db_path=tmp_path / "e.db",
        jsonl_path=tmp_path / "e.jsonl",
        webhook_url="https://example.test/hook",
        snapshot_dir=None,
    )
    kinds = [type(s).__name__ for s in dispatcher.sinks]
    assert kinds == ["ConsoleSink", "SQLiteSink", "JSONLSink", "WebhookSink"]
    dispatcher.close()
