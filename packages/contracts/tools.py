"""
Tool contracts — typed input/output definitions for all agent tools.
The model, controller, and verifier all consume the same shapes.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ─── Tool Input/Output Contracts ───────────────────────────────────────────


class GetFileInput(BaseModel):
    path: str
    project_id: str | None = None
    revision: str | None = None


class GetFileOutput(BaseModel):
    path: str
    content: str
    sha256: str
    size_bytes: int


class ListDirInput(BaseModel):
    path: str


class ListDirOutput(BaseModel):
    files: list[str]
    directories: list[str]


class GetArtifactInput(BaseModel):
    artifact_id: str


class GetArtifactOutput(BaseModel):
    artifact_id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryGraphInput(BaseModel):
    cypher: str
    params: dict[str, Any] = Field(default_factory=dict)


class QueryGraphOutput(BaseModel):
    rows: list[dict[str, Any]]
    count: int = 0


class SearchMemoryInput(BaseModel):
    query: str
    top_k: int = 5
    score_threshold: float = 0.70


class SearchMemoryOutput(BaseModel):
    results: list[dict[str, Any]]
    count: int = 0


class RunTestsInput(BaseModel):
    project_id: str
    scope: str = "all"  # "module" | "file" | "all"
    target: str | None = None


class RunTestsOutput(BaseModel):
    passed: bool
    summary: str
    tests_run: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    raw_log_artifact_id: str | None = None


class RunLintInput(BaseModel):
    project_id: str
    scope: str = "all"
    target: str | None = None


class RunLintOutput(BaseModel):
    passed: bool
    summary: str
    issues_count: int = 0
    raw_log_artifact_id: str | None = None


class SaveArtifactInput(BaseModel):
    content: str
    filename: str
    artifact_type: str = "code"  # code | output | diff | log | config
    metadata: dict[str, Any] = Field(default_factory=dict)


class SaveArtifactOutput(BaseModel):
    artifact_id: str
    path: str
    sha256: str


class AppendNoteInput(BaseModel):
    content: str
    note_type: str = "observation"  # observation | decision | issue | plan


class AppendNoteOutput(BaseModel):
    note_id: str
    stored: bool = True


# ─── Tool Call Wrapper (what the model emits) ──────────────────────────────


class ToolCall(BaseModel):
    """A tool call as emitted by the model in TOOL::{...} format."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Result of executing a tool call."""

    tool_name: str
    success: bool
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


# ─── Tool Registry Definition ─────────────────────────────────────────────


class ToolDefinition(BaseModel):
    """Describes a tool to the model in the system prompt."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of input


# MVP tool definitions for the system prompt
TOOL_REGISTRY: list[ToolDefinition] = [
    ToolDefinition(
        name="get_file",
        description="Read exact file content from the project or artifact store",
        parameters=GetFileInput.model_json_schema(),
    ),
    ToolDefinition(
        name="list_dir",
        description="List all files and subdirectories in a directory",
        parameters=ListDirInput.model_json_schema(),
    ),
    ToolDefinition(
        name="get_artifact",
        description="Retrieve a stored artifact by ID (previous outputs, diffs, logs)",
        parameters=GetArtifactInput.model_json_schema(),
    ),
    ToolDefinition(
        name="query_graph",
        description="Traverse the code/session graph using Cypher query",
        parameters=QueryGraphInput.model_json_schema(),
    ),
    ToolDefinition(
        name="search_memory",
        description="Semantic search over docs, past outputs, and knowledge base",
        parameters=SearchMemoryInput.model_json_schema(),
    ),
    ToolDefinition(
        name="run_tests",
        description="Execute tests and return pass/fail results",
        parameters=RunTestsInput.model_json_schema(),
    ),
    ToolDefinition(
        name="run_lint",
        description="Run linter and return results",
        parameters=RunLintInput.model_json_schema(),
    ),
    ToolDefinition(
        name="save_artifact",
        description="Store output as a versioned artifact in the artifact store",
        parameters=SaveArtifactInput.model_json_schema(),
    ),
    ToolDefinition(
        name="append_note",
        description="Add an observation, decision, or issue note to session state",
        parameters=AppendNoteInput.model_json_schema(),
    ),
]
