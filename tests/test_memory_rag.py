"""AMOS Stage 6 — Memory & RAG System Tests

Tests cover:
- Each memory category (working, episodic, semantic, procedural)
- Memory CRUD operations
- Deduplication
- Workspace/project isolation
- Text chunking
- Embedding provider behavior
- Keyword fallback retrieval
- Vector persistence
- Similarity retrieval
- Metadata filtering
- Memory extraction
- Failed extraction handling (never breaks task)
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ambos_backend.memory_manager import (
    MemoryCategory,
    MemoryRepository,
    chunk_text,
    cosine_similarity,
    get_embedding_provider,
    get_memory_repository,
)


class TestMemoryCategories(unittest.TestCase):
    """Test all four memory categories can be created and retrieved."""

    def setUp(self):
        self.tmpdb = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmpdb.close()
        self.repo = MemoryRepository(db_path=self.tmpdb.name)

    def tearDown(self):
        os.unlink(self.tmpdb.name)

    def test_working_memory(self):
        record = self.repo.create(
            memory_type=MemoryCategory.WORKING,
            content="Current task: create hello.py",
            source_task_id="task-123",
            project_id="proj-1",
            metadata={"task_status": "running"},
        )
        self.assertEqual(record.memory_type, MemoryCategory.WORKING)
        self.assertEqual(record.content, "Current task: create hello.py")
        self.assertEqual(record.source_task_id, "task-123")
        self.assertEqual(record.project_id, "proj-1")

    def test_episodic_memory(self):
        record = self.repo.create(
            memory_type=MemoryCategory.EPISODIC,
            content="Task failed due to network error, resolved by retry",
            source_task_id="task-456",
            project_id="proj-1",
            metadata={"outcome": "failed", "retry_count": 2},
        )
        self.assertEqual(record.memory_type, MemoryCategory.EPISODIC)
        self.assertIn("network error", record.content)

    def test_semantic_memory(self):
        record = self.repo.create(
            memory_type=MemoryCategory.SEMANTIC,
            content="Project uses FastAPI with SQLModel on SQLite",
            project_id="proj-1",
            metadata={"category": "architecture"},
        )
        self.assertEqual(record.memory_type, MemoryCategory.SEMANTIC)
        self.assertIn("FastAPI", record.content)

    def test_procedural_memory(self):
        record = self.repo.create(
            memory_type=MemoryCategory.PROCEDURAL,
            content="To fix division by zero: add check before division",
            source_task_id="task-789",
            project_id="proj-1",
            metadata={"success": True, "tools_used": ["write_file", "shell"]},
        )
        self.assertEqual(record.memory_type, MemoryCategory.PROCEDURAL)
        self.assertIn("division by zero", record.content)