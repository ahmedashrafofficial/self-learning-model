"""
Redis Client — hot working memory for active sessions.
Maintains session state, recent summaries, and active pointers.
"""

from __future__ import annotations

import json
from typing import Any

from redis import Redis

from packages.contracts.events import SessionState


class RedisClient:
    """
    Manages hot session state in Redis.
    Uses JSON serialization for complex objects.
    """

    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        self.client = Redis(host=host, port=port, db=db, decode_responses=True)

    def save_session_state(self, state: SessionState) -> None:
        """Save hot session state."""
        key = f"session:{state.session_id}:state"
        self.client.set(key, state.model_dump_json())

    def get_session_state(self, session_id: str) -> SessionState | None:
        """Get hot session state. Returns None if not found."""
        key = f"session:{session_id}:state"
        data = self.client.get(key)
        if data:
            return SessionState.model_validate_json(data)
        return None

    def append_recent_artifact(self, session_id: str, artifact_id: str) -> None:
        """Keep a rolling list of recently touched artifacts in the session."""
        key = f"session:{session_id}:recent_artifacts"
        self.client.lpush(key, artifact_id)
        self.client.ltrim(key, 0, 9)  # Keep only top 10

    def get_recent_artifacts(self, session_id: str) -> list[str]:
        """Get up to 10 most recently touched artifact IDs."""
        key = f"session:{session_id}:recent_artifacts"
        return self.client.lrange(key, 0, -1)

    def set_task_summary(self, session_id: str, task_id: str, summary: str) -> None:
        """Store the running summary for a specific task."""
        key = f"session:{session_id}:task:{task_id}:summary"
        self.client.set(key, summary)

    def get_task_summary(self, session_id: str, task_id: str) -> str:
        """Get the running summary for a task."""
        key = f"session:{session_id}:task:{task_id}:summary"
        return self.client.get(key) or ""

    def clear_session(self, session_id: str) -> None:
        """Clear all hot state for a session. Useful for archiving down to Qdrant/Event store."""
        keys = self.client.keys(f"session:{session_id}:*")
        if keys:
            self.client.delete(*keys)

    def ping(self) -> bool:
        """Check connection."""
        return self.client.ping()
