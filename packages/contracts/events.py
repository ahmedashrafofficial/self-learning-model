"""
Core event model — append-only, immutable events that form the source of truth
for the entire system. Every state change is recorded as an event.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field
import uuid


def _new_id(prefix: str) -> str:
    """Generate a prefixed UUID for stable unique IDs."""
    return f"{prefix}_{uuid.uuid4().hex}"


class EventType(StrEnum):
    """Canonical event types for the agent system."""

    # Session lifecycle
    SESSION_STARTED = "session.started"
    SESSION_ENDED = "session.ended"

    # Task lifecycle
    TASK_CREATED = "task.created"
    TASK_COMPLETED = "task.completed"
    TASK_FAILED = "task.failed"

    # Model interaction
    MODEL_REQUESTED = "model.requested"
    MODEL_RESPONDED = "model.responded"

    # Tool interaction
    TOOL_REQUESTED = "tool.requested"
    TOOL_RESPONDED = "tool.responded"

    # Artifacts
    ARTIFACT_CREATED = "artifact.created"
    ARTIFACT_UPDATED = "artifact.updated"

    # Verification
    VERIFICATION_COMPLETED = "verification.completed"

    # Memory
    MEMORY_UPDATED = "memory.updated"
    GRAPH_PROJECTED = "graph.projected"

    # Training
    ADAPTER_SELECTED = "adapter.selected"
    ADAPTER_PROMOTED = "adapter.promoted"
    TRAINING_STARTED = "training.started"
    TRAINING_COMPLETED = "training.completed"

    # Plan
    PLAN_GENERATED = "plan.generated"

    # Errors
    RUN_FAILED = "run.failed"
    RUN_COMPLETED = "run.completed"


class Actor(StrEnum):
    """Who emitted the event."""

    USER = "user"
    CONTROLLER = "controller"
    MODEL = "model"
    TOOL = "tool"
    VERIFIER = "verifier"
    TRAINER = "trainer"
    SYSTEM = "system"


class Event(BaseModel):
    """
    Immutable event record — the atomic unit of the event log.

    Every state change in the system is captured as an Event.
    Events are append-only and never mutated after creation.
    """

    event_id: str = Field(default_factory=lambda: _new_id("evt"))
    trace_id: str = Field(description="Groups related events into one trace")
    session_id: str = Field(description="Session this event belongs to")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    type: EventType
    actor: Actor
    payload: dict[str, Any] = Field(default_factory=dict)
    caused_by: str | None = Field(
        default=None,
        description="event_id of the event that triggered this one",
    )

    class Config:
        frozen = True  # Immutable


class SessionState(BaseModel):
    """Compact session state stored in Redis — the hot working memory."""

    session_id: str
    project_id: str
    current_task_id: str | None = None
    current_step: int = 0
    summary: str = ""
    active_files: list[str] = Field(default_factory=list)
    adapter_version: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TaskState(BaseModel):
    """Task metadata — a unit of work within a session."""

    task_id: str = Field(default_factory=lambda: _new_id("task"))
    session_id: str
    goal: str
    status: str = "created"  # created | in_progress | completed | failed
    steps_completed: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class StepResult(BaseModel):
    """Result of a single agent step."""

    step_id: str = Field(default_factory=lambda: _new_id("step"))
    task_id: str
    session_id: str
    step_number: int
    output: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    artifacts_created: list[str] = Field(default_factory=list)
    verification: dict[str, Any] | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
