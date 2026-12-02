"""Events: what gets recorded when a rule fires, and where it is sent.

An ``Alert`` from a rule becomes an ``Event`` with a wall-clock timestamp. The
``EventDispatcher`` saves an annotated snapshot (optional) and hands the event to
every configured sink: SQLite, console log, JSON Lines file and/or a webhook.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import cv2
import httpx
import numpy as np

from classroom_guardian.rules import Alert

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class Event:
    type: str
    severity: str
    ts: str  # ISO 8601, UTC
    details: dict[str, Any] = field(default_factory=dict)
    snapshot_path: str | None = None
    id: int | None = None

    @classmethod
    def from_alert(cls, alert: Alert, ts: datetime, source: str = "") -> Event:
        details = {"message": alert.message, "media_time_s": round(alert.t, 3), **alert.details}
        if source:
            details["source"] = source
        return cls(type=alert.type, severity=alert.severity, ts=ts.isoformat(), details=details)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventSink(Protocol):
    def emit(self, event: Event) -> None: ...

    def close(self) -> None: ...


class SQLiteSink:
    """Append-only event log in a local SQLite file."""

    SCHEMA = """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            type TEXT NOT NULL,
            severity TEXT NOT NULL,
            details TEXT NOT NULL,
            snapshot_path TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts);
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(self.SCHEMA)

    def emit(self, event: Event) -> None:
        cursor = self.conn.execute(
            "INSERT INTO events (ts, type, severity, details, snapshot_path) "
            "VALUES (?, ?, ?, ?, ?)",
            (event.ts, event.type, event.severity, json.dumps(event.details), event.snapshot_path),
        )
        self.conn.commit()
        event.id = cursor.lastrowid

    def close(self) -> None:
        self.conn.close()


def query_events(path: str | Path, last: int = 20, event_type: str | None = None) -> list[Event]:
    """Return the newest ``last`` events (newest first), optionally of one type."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Event database not found: {path}")
    sql = "SELECT id, ts, type, severity, details, snapshot_path FROM events"
    params: list[Any] = []
    if event_type:
        sql += " WHERE type = ?"
        params.append(event_type)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(last)
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [
        Event(
            id=row[0],
            ts=row[1],
            type=row[2],
            severity=row[3],
            details=json.loads(row[4]),
            snapshot_path=row[5],
        )
        for row in rows
    ]


class ConsoleSink:
    """Logs each event at WARNING level."""

    def __init__(self, log: logging.Logger | None = None) -> None:
        self.log = log or logging.getLogger("classroom_guardian.alerts")

    def emit(self, event: Event) -> None:
        message = event.details.get("message", "")
        self.log.warning("[%s] %s: %s", event.severity.upper(), event.type, message)

    def close(self) -> None:
        pass


class JSONLSink:
    """One JSON object per line, easy to grep or load with pandas."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: Event) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict()) + "\n")

    def close(self) -> None:
        pass


class WebhookSink:
    """POSTs each event as JSON. Failures are logged, never raised."""

    def __init__(
        self,
        url: str,
        timeout: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = url
        self.client = httpx.Client(timeout=timeout, transport=transport)
        self.failures = 0

    def emit(self, event: Event) -> None:
        try:
            response = self.client.post(self.url, json=event.to_dict())
            response.raise_for_status()
        except httpx.HTTPError as exc:
            self.failures += 1
            logger.error("Webhook POST to %s failed: %s", self.url, exc)

    def close(self) -> None:
        self.client.close()


class EventDispatcher:
    """Turns alerts into events, saves snapshots and fans events out to sinks."""

    def __init__(
        self,
        sinks: list[EventSink],
        snapshot_dir: str | Path | None = None,
        source: str = "",
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.sinks = sinks
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.source = source
        self.clock = clock
        self.count = 0

    def publish(self, alert: Alert, frame: np.ndarray | None = None) -> Event:
        ts = self.clock()
        event = Event.from_alert(alert, ts, self.source)
        self.count += 1
        if frame is not None and self.snapshot_dir is not None:
            event.snapshot_path = self._save_snapshot(frame, alert.type, ts)
        for sink in self.sinks:
            try:
                sink.emit(event)
            except Exception:
                logger.exception("Event sink %s failed", type(sink).__name__)
        return event

    def _save_snapshot(self, frame: np.ndarray, event_type: str, ts: datetime) -> str | None:
        assert self.snapshot_dir is not None
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        name = f"{ts.strftime('%Y%m%dT%H%M%S')}_{self.count:05d}_{event_type}.jpg"
        path = self.snapshot_dir / name
        if not cv2.imwrite(str(path), frame):
            logger.error("Could not write snapshot %s", path)
            return None
        return str(path)

    def close(self) -> None:
        for sink in self.sinks:
            sink.close()


def build_dispatcher(
    db_path: str | Path | None = "outputs/events.db",
    jsonl_path: str | Path | None = None,
    webhook_url: str | None = None,
    snapshot_dir: str | Path | None = "outputs/snapshots",
    console: bool = True,
    source: str = "",
) -> EventDispatcher:
    sinks: list[EventSink] = []
    if console:
        sinks.append(ConsoleSink())
    if db_path:
        sinks.append(SQLiteSink(db_path))
    if jsonl_path:
        sinks.append(JSONLSink(jsonl_path))
    if webhook_url:
        sinks.append(WebhookSink(webhook_url))
    return EventDispatcher(sinks, snapshot_dir=snapshot_dir, source=source)
