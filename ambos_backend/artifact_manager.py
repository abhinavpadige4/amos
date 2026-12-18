"""AMOS Artifact Management Service

Tracks generated/modified files, test reports, documents, logs, and execution outputs.
Exposes artifact information through the task API for frontend display.
"""

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class ArtifactType(str, Enum):
    GENERATED_FILE = "generated_file"
    MODIFIED_FILE = "modified_file"
    TEST_REPORT = "test_report"
    DOCUMENT = "document"
    LOG = "log"
    EXECUTION_OUTPUT = "execution_output"


class ArtifactManager:
    """Manages task artifacts with SQLite persistence."""

    def __init__(self, db_path: str = "data/amos.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """Initialize the artifacts table."""
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS task_artifacts (
                artifact_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_name TEXT NOT NULL,
                file_size INTEGER,
                content_hash TEXT,
                description TEXT,
                created_at TEXT NOT NULL,
                metadata TEXT
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_artifacts_task_id
            ON task_artifacts(task_id)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_artifacts_type
            ON task_artifacts(artifact_type)
        """)
        conn.commit()
        conn.close()

    def _compute_hash(self, file_path: Path) -> str | None:
        """Compute SHA-256 hash of a file."""
        try:
            h = hashlib.sha256()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            return h.hexdigest()
        except Exception:
            return None

    def record_artifact(
        self,
        task_id: str,
        artifact_type: str,
        file_path: str,
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Record a new artifact for a task."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_size = path.stat().st_size
        content_hash = self._compute_hash(path)
        artifact_id = os.urandom(16).hex()

        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO task_artifacts
            (artifact_id, task_id, artifact_type, file_path, file_name,
             file_size, content_hash, description, created_at, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            artifact_id,
            task_id,
            artifact_type,
            str(path.resolve()),
            path.name,
            file_size,
            content_hash,
            description,
            datetime.now(timezone.utc).isoformat(),
            json.dumps(metadata or {}),
        ))
        conn.commit()
        conn.close()

        return artifact_id

    def get_artifacts(self, task_id: str) -> list[dict[str, Any]]:
        """Get all artifacts for a task."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute("""
            SELECT artifact_id, task_id, artifact_type, file_path, file_name,
                   file_size, content_hash, description, created_at, metadata
            FROM task_artifacts
            WHERE task_id = ?
            ORDER BY created_at DESC
        """, (task_id,))
        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        """Get a single artifact by ID."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute("""
            SELECT artifact_id, task_id, artifact_type, file_path, file_name,
                   file_size, content_hash, description, created_at, metadata
            FROM task_artifacts
            WHERE artifact_id = ?
        """, (artifact_id,))
        row = cursor.fetchone()
        conn.close()

        if row:
            return dict(row)
        return None

    def delete_artifact(self, artifact_id: str) -> bool:
        """Delete an artifact record (does not delete the file)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute(
            "DELETE FROM task_artifacts WHERE artifact_id = ?",
            (artifact_id,)
        )
        deleted = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return deleted

    def get_all_artifacts(self) -> list[dict[str, Any]]:
        """Get all artifacts across all tasks."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute("""
            SELECT artifact_id, task_id, artifact_type, file_path, file_name,
                   file_size, content_hash, description, created_at, metadata
            FROM task_artifacts
            ORDER BY created_at DESC
        """)
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]


# Singleton instance
_artifact_manager: ArtifactManager | None = None


def get_artifact_manager(db_path: str = "data/amos.db") -> ArtifactManager:
    """Get the singleton artifact manager instance."""
    global _artifact_manager
    if _artifact_manager is None:
        _artifact_manager = ArtifactManager(db_path)
    return _artifact_manager
