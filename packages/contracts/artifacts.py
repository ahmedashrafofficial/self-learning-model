"""
Artifact model — metadata for stored artifacts (files, outputs, diffs, logs).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field
import uuid


def _new_id() -> str:
    return f"art_{uuid.uuid4().hex}"


class Artifact(BaseModel):
    """
    An artifact is any stored content — code output, diff, log, config, etc.
    Full content lives in the artifact store (filesystem).
    This metadata model lives in the event log and graph.
    """

    artifact_id: str = Field(default_factory=_new_id)
    session_id: str
    task_id: str | None = None
    step_id: str | None = None
    filename: str
    artifact_type: str = "code"  # code | output | diff | log | config | test_log
    sha256: str = ""
    size_bytes: int = 0
    path: str = ""  # Relative path in artifact store
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class VerificationResult(BaseModel):
    """Result of external verification (compile, tests, lint, typecheck)."""

    verification_id: str = Field(default_factory=lambda: f"ver_{ULID()}")
    task_id: str
    step_id: str | None = None
    compile_pass: bool | None = None
    lint_pass: bool | None = None
    tests_pass: bool | None = None
    typecheck_pass: bool | None = None
    policy_pass: bool | None = None
    score: float = 0.0
    summary: str = ""
    logs_artifact_id: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TraceRecord(BaseModel):
    """
    A complete agent trace — used for training data generation.
    Captures the full trajectory: messages, tool calls, outcomes.
    """

    trace_id: str
    task_id: str
    session_id: str
    messages: list[dict[str, str]]  # role + content pairs
    outcome: dict[str, Any] = Field(default_factory=dict)
    adapter_version: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
