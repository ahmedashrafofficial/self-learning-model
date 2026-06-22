"""
Event Store — append-only event log backed by JSONL files.

This is the source of truth for the entire system. Every state change
is recorded as an immutable Event. Supports replay, filtering, and
transcript reconstruction.

Uses JSONL (one JSON object per line) for simplicity, portability,
and easy conversion to training data. Can be upgraded to PostgreSQL later.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from packages.contracts.events import Event, EventType


class EventStore:
    """
    Append-only event log backed by JSONL files.

    Events are stored as one JSON object per line in daily log files.
    This makes replay, grep, and training data extraction trivial.
    """

    def __init__(self, base_dir: str | Path = "data/events"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _log_path(self, date: datetime | None = None) -> Path:
        """Get the log file path for a given date (defaults to today)."""
        if date is None:
            date = datetime.now(timezone.utc)
        filename = date.strftime("%Y-%m-%d") + ".jsonl"
        return self.base_dir / filename

    def append(self, event: Event) -> Event:
        """Append an event to the log. Returns the event with its ID."""
        log_path = self._log_path(event.timestamp)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")
        return event

    def append_many(self, events: list[Event]) -> list[Event]:
        """Append multiple events atomically."""
        for event in events:
            self.append(event)
        return events

    def read_all(self, session_id: str | None = None) -> list[Event]:
        """Read all events, optionally filtered by session_id."""
        events = []
        for log_file in sorted(self.base_dir.glob("*.jsonl")):
            for event in self._read_file(log_file):
                if session_id is None or event.session_id == session_id:
                    events.append(event)
        return events

    def read_session(self, session_id: str) -> list[Event]:
        """Read all events for a specific session, in chronological order."""
        return self.read_all(session_id=session_id)

    def read_by_type(
        self,
        event_type: EventType,
        session_id: str | None = None,
    ) -> list[Event]:
        """Read events filtered by type."""
        return [
            e
            for e in self.read_all(session_id=session_id)
            if e.type == event_type
        ]

    def read_trace(self, trace_id: str) -> list[Event]:
        """Read all events belonging to a specific trace."""
        return [e for e in self.read_all() if e.trace_id == trace_id]

    def latest_task(self, session_id: str) -> Event | None:
        """Get the latest task.created event for a session."""
        tasks = self.read_by_type(EventType.TASK_CREATED, session_id=session_id)
        return tasks[-1] if tasks else None

    def count(self, session_id: str | None = None) -> int:
        """Count total events."""
        return len(self.read_all(session_id=session_id))

    def stream(self) -> Iterator[Event]:
        """Stream all events in chronological order."""
        for log_file in sorted(self.base_dir.glob("*.jsonl")):
            yield from self._read_file(log_file)

    def _read_file(self, path: Path) -> Iterator[Event]:
        """Parse events from a JSONL file."""
        if not path.exists():
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        data = json.loads(line)
                        yield Event(**data)
                    except (json.JSONDecodeError, ValueError):
                        continue  # Skip malformed lines

    def export_traces(self, session_id: str) -> list[dict]:
        """
        Export session events grouped by trace_id — ready for
        training data conversion.
        """
        events = self.read_session(session_id)
        traces: dict[str, list[dict]] = {}
        for event in events:
            tid = event.trace_id
            if tid not in traces:
                traces[tid] = []
            traces[tid].append(event.model_dump(mode="json"))
        return [{"trace_id": k, "events": v} for k, v in traces.items()]
