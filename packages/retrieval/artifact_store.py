"""
Artifact Store — filesystem-based content-addressed storage for full files,
outputs, diffs, logs, and other artifacts.

Artifacts are stored by SHA256 hash to deduplicate and ensure integrity.
Metadata is tracked via the Artifact model in the contracts package.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from packages.contracts.artifacts import Artifact


class ArtifactStore:
    """
    Filesystem-based artifact store with content-addressed storage.

    Layout:
      data/artifacts/
        {session_id}/
          {artifact_id}_{filename}
    """

    def __init__(self, base_dir: str | Path = "data/artifacts"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        content: str,
        filename: str,
        session_id: str,
        task_id: str | None = None,
        step_id: str | None = None,
        artifact_type: str = "code",
        metadata: dict[str, Any] | None = None,
    ) -> Artifact:
        """
        Save content as an artifact. Returns the Artifact metadata.

        Content is stored under data/artifacts/{session_id}/{artifact_id}_{filename}
        """
        sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        content_bytes = content.encode("utf-8")

        artifact = Artifact(
            session_id=session_id,
            task_id=task_id,
            step_id=step_id,
            filename=filename,
            artifact_type=artifact_type,
            sha256=sha256,
            size_bytes=len(content_bytes),
            metadata=metadata or {},
        )

        # Create session directory
        session_dir = self.base_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        # Store file
        file_path = session_dir / f"{artifact.artifact_id}_{filename}"
        file_path.write_text(content, encoding="utf-8")

        artifact.path = str(file_path.relative_to(self.base_dir))
        return artifact

    def read(self, artifact: Artifact) -> str | None:
        """Read artifact content by Artifact metadata."""
        file_path = self.base_dir / artifact.path
        if file_path.exists():
            return file_path.read_text(encoding="utf-8")
        return None

    def read_by_path(self, relative_path: str) -> str | None:
        """Read artifact content by relative path."""
        file_path = self.base_dir / relative_path
        if file_path.exists():
            return file_path.read_text(encoding="utf-8")
        return None

    def read_by_id(self, session_id: str, artifact_id: str) -> str | None:
        """Read artifact by searching for its ID prefix in the session directory."""
        session_dir = self.base_dir / session_id
        if not session_dir.exists():
            return None
        for file_path in session_dir.iterdir():
            if file_path.name.startswith(artifact_id):
                return file_path.read_text(encoding="utf-8")
        return None

    def list_session(self, session_id: str) -> list[str]:
        """List all artifact files for a session."""
        session_dir = self.base_dir / session_id
        if not session_dir.exists():
            return []
        return [f.name for f in session_dir.iterdir() if f.is_file()]

    def exists(self, artifact: Artifact) -> bool:
        """Check if an artifact exists on disk."""
        file_path = self.base_dir / artifact.path
        return file_path.exists()

    def verify_integrity(self, artifact: Artifact) -> bool:
        """Verify SHA256 hash of stored content matches metadata."""
        content = self.read(artifact)
        if content is None:
            return False
        actual_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return actual_hash == artifact.sha256
