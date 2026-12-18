"""AMOS Stage 6 — Memory & RAG Storage Layer

Persistent memory repository with four categories:
- working: current task context, plan, intermediate results
- episodic: task outcomes, execution history, errors/resolutions
- semantic: project facts, technical knowledge, user preferences
- procedural: successful patterns, troubleshooting workflows

Uses SQLite for structured metadata + local files for document storage.
Embedding provider abstraction with keyword-based fallback.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Memory category enum
# ---------------------------------------------------------------------------


class MemoryCategory(str):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"

    ALL = (WORKING, EPISODIC, SEMANTIC, PROCEDURAL)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class MemoryRecord:
    """A single memory record."""

    def __init__(
        self,
        memory_id: str,
        memory_type: str,
        content: str,
        source_task_id: str | None = None,
        project_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        embedding_ref: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
    ):
        self.memory_id = memory_id
        self.memory_type = memory_type
        self.content = content
        self.source_task_id = source_task_id
        self.project_id = project_id
        self.metadata = metadata or {}
        self.embedding_ref = embedding_ref
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()
        self.updated_at = updated_at or self.created_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "memory_type": self.memory_type,
            "content": self.content,
            "source_task_id": self.source_task_id,
            "project_id": self.project_id,
            "metadata": self.metadata,
            "embedding_ref": self.embedding_ref,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class MemoryChunk:
    """A text chunk for RAG with optional embedding."""

    def __init__(
        self,
        chunk_id: str,
        memory_id: str,
        content: str,
        chunk_index: int,
        embedding: list[float] | None = None,
    ):
        self.chunk_id = chunk_id
        self.memory_id = memory_id
        self.content = content
        self.chunk_index = chunk_index
        self.embedding = embedding or []

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "memory_id": self.memory_id,
            "content": self.content,
            "chunk_index": self.chunk_index,
            "embedding": self.embedding,
        }


# ---------------------------------------------------------------------------
# Embedding provider abstraction
# ---------------------------------------------------------------------------


class EmbeddingProvider:
    """Abstract embedding provider with deterministic local fallback."""

    def __init__(self) -> None:
        self._model = None
        self._dim = 0
        self._available = self._detect_available()

    def _detect_available(self) -> bool:
        """Check if sentence-transformers is available."""
        try:
            import sentence_transformers  # type: ignore

            self._model = sentence_transformers.SentenceTransformer(
                "all-MiniLM-L6-v2"
            )
            self._dim = 384
            logger.info("sentence-transformers embedding provider loaded")
            return True
        except Exception:
            pass
        # Deterministic hash-based fallback — always available
        self._dim = 64
        logger.info("Using deterministic hash-based embedding fallback")
        return True

    @property
    def available(self) -> bool:
        return self._available

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for text."""
        if self._model is not None:
            try:
                vec = self._model.encode(text, normalize_embeddings=True)
                return [float(x) for x in vec]
            except Exception as exc:
                logger.warning("sentence-transformers embed failed: %s", exc)
        return self._hash_embed(text)

    def _hash_embed(self, text: str) -> list[float]:
        """Deterministic pseudo-embedding using SHA-256 hashing."""
        # Clean and normalize text
        norm = re.sub(r"\s+", " ", text.lower().strip())
        chunks = re.findall(r"\w+", norm)

        # Build a fixed-size vector from token hashes
        vec = [0.0] * self._dim
        for token in chunks:
            h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
            idx = h % self._dim
            sign = 1.0 if (h // self._dim) % 2 == 0 else -1.0
            vec[idx] += sign

        # L2 normalize
        norm_val = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm_val for v in vec]


# Singleton embedding provider
_embedding_provider: EmbeddingProvider | None = None


def get_embedding_provider() -> EmbeddingProvider:
    global _embedding_provider
    if _embedding_provider is None:
        _embedding_provider = EmbeddingProvider()
    return _embedding_provider


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------


def chunk_text(
    text: str, chunk_size: int = 500, overlap: int = 100
) -> list[str]:
    """Split text into overlapping chunks."""
    if not text:
        return []

    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # Try to break at sentence boundary
        if end < len(text):
            for sep in [". ", "! ", "? ", "\n"]:
                idx = text.rfind(sep, start, end)
                if idx != -1 and idx > start:
                    end = idx + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# ---------------------------------------------------------------------------
# Memory Repository
# ---------------------------------------------------------------------------


class MemoryRepository:
    """SQLite-backed memory repository with CRUD, dedup, and RAG."""

    def __init__(self, db_path: str = "data/amos.db") -> None:
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")

        # Memories table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                memory_type TEXT NOT NULL,
                content TEXT NOT NULL,
                source_task_id TEXT,
                project_id TEXT,
                metadata TEXT,
                embedding_ref TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_project ON memories(project_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_task ON memories(source_task_id)"
        )

        # Memory chunks table (for RAG)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_chunks (
                chunk_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                content TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                embedding TEXT,
                FOREIGN KEY (memory_id) REFERENCES memories(memory_id)
            )
        """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_memory ON memory_chunks(memory_id)"
        )

        # Documents table (ingested files)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                content_hash TEXT,
                chunk_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                metadata TEXT
            )
        """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(file_path)"
        )

        conn.commit()
        conn.close()

    # -- CRUD --

    def create(
        self,
        memory_type: str,
        content: str,
        source_task_id: str | None = None,
        project_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        generate_embedding: bool = True,
    ) -> MemoryRecord:
        """Create a new memory record and its RAG chunks."""
        memory_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        embedding_ref = None
        if generate_embedding:
            provider = get_embedding_provider()
            embedding = provider.embed(content)
            embedding_ref = json.dumps(embedding)

        record = MemoryRecord(
            memory_id=memory_id,
            memory_type=memory_type,
            content=content,
            source_task_id=source_task_id,
            project_id=project_id,
            metadata=metadata,
            embedding_ref=embedding_ref,
            created_at=now,
            updated_at=now,
        )

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT INTO memories
            (memory_id, memory_type, content, source_task_id, project_id,
             metadata, embedding_ref, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                record.memory_id,
                record.memory_type,
                record.content,
                record.source_task_id,
                record.project_id,
                json.dumps(record.metadata or {}),
                record.embedding_ref,
                record.created_at,
                record.updated_at,
            ),
        )

        # Create RAG chunks
        chunks = chunk_text(content)
        for i, chunk_text_val in enumerate(chunks):
            chunk_id = str(uuid.uuid4())
            chunk_embedding = None
            if generate_embedding:
                provider = get_embedding_provider()
                chunk_embedding = json.dumps(provider.embed(chunk_text_val))
            conn.execute(
                """
                INSERT INTO memory_chunks
                (chunk_id, memory_id, content, chunk_index, embedding)
                VALUES (?, ?, ?, ?, ?)
            """,
                (chunk_id, memory_id, chunk_text_val, i, chunk_embedding),
            )

        conn.commit()
        conn.close()
        logger.debug("Created memory %s (%s)", memory_id, memory_type)
        return record

    def get(self, memory_id: str) -> MemoryRecord | None:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        conn.close()
        if not row:
            return None
        return self._row_to_record(row)

    def update(
        self,
        memory_id: str,
        content: str | None = None,
        metadata: dict[str, Any] | None = None,
        regenerate_embedding: bool = False,
    ) -> bool:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if not row:
            conn.close()
            return False

        new_content = content if content is not None else row["content"]
        new_metadata = (
            {**json.loads(row["metadata"] or "{}"), **(metadata or {})}
            if metadata is not None
            else json.loads(row["metadata"] or "{}")
        )
        now = datetime.now(timezone.utc).isoformat()
        embedding_ref = row["embedding_ref"]

        if regenerate_embedding and content is not None:
            provider = get_embedding_provider()
            embedding_ref = json.dumps(provider.embed(new_content))

            # Re-chunk
            conn.execute(
                "DELETE FROM memory_chunks WHERE memory_id = ?", (memory_id,)
            )
            chunks = chunk_text(new_content)
            for i, chunk_text_val in enumerate(chunks):
                chunk_id = str(uuid.uuid4())
                chunk_emb = json.dumps(provider.embed(chunk_text_val))
                conn.execute(
                    """
                    INSERT INTO memory_chunks
                    (chunk_id, memory_id, content, chunk_index, embedding)
                    VALUES (?, ?, ?, ?, ?)
                """,
                    (chunk_id, memory_id, chunk_text_val, i, chunk_emb),
                )

        conn.execute(
            """
            UPDATE memories
            SET content = ?, metadata = ?, embedding_ref = ?, updated_at = ?
            WHERE memory_id = ?
        """,
            (new_content, json.dumps(new_metadata), embedding_ref, now, memory_id),
        )
        conn.commit()
        conn.close()
        return True

    def delete(self, memory_id: str) -> bool:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute(
            "DELETE FROM memories WHERE memory_id = ?", (memory_id,)
        )
        deleted = cursor.rowcount > 0
        conn.execute(
            "DELETE FROM memory_chunks WHERE memory_id = ?", (memory_id,)
        )
        conn.commit()
        conn.close()
        return deleted

    def list(
        self,
        memory_type: str | None = None,
        project_id: str | None = None,
        source_task_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        query = "SELECT * FROM memories WHERE 1=1"
        params: list[Any] = []

        if memory_type:
            query += " AND memory_type = ?"
            params.append(memory_type)
        if project_id:
            query += " AND project_id = ?"
            params.append(project_id)
        if source_task_id:
            query += " AND source_task_id = ?"
            params.append(source_task_id)

        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        rows = conn.execute(query, params).fetchall()
        conn.close()
        return [self._row_to_record(r) for r in rows]

    # -- Search / RAG --

    def semantic_search(
        self,
        query: str,
        project_id: str | None = None,
        memory_type: str | None = None,
        top_k: int = 5,
        threshold: float = 0.3,
    ) -> list[tuple[MemoryRecord, float]]:
        """Semantic similarity search over memory chunks."""
        provider = get_embedding_provider()
        query_embedding = provider.embed(query)

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        # Build filter
        where = "WHERE 1=1"
        params: list[Any] = []
        if project_id:
            where += " AND m.project_id = ?"
            params.append(project_id)
        if memory_type:
            where += " AND m.memory_type = ?"
            params.append(memory_type)

        rows = conn.execute(
            f"""
            SELECT m.*, mc.chunk_id, mc.content as chunk_content,
                   mc.embedding as chunk_embedding
            FROM memories m
            JOIN memory_chunks mc ON m.memory_id = mc.memory_id
            {where}
        """,
            params,
        ).fetchall()
        conn.close()

        results: list[tuple[MemoryRecord, float]] = []
        seen_memory_ids: set[str] = set()

        for row in rows:
            mem_id = row["memory_id"]
            if mem_id in seen_memory_ids:
                continue

            emb_json = row["chunk_embedding"]
            if not emb_json:
                continue

            try:
                chunk_emb = json.loads(emb_json)
            except Exception:
                continue

            sim = cosine_similarity(query_embedding, chunk_emb)
            if sim < threshold:
                continue

            record = self._row_to_record(row)
            # Override content with the matching chunk for relevance
            record.content = row["chunk_content"]
            results.append((record, sim))
            seen_memory_ids.add(mem_id)

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def keyword_search(
        self,
        query: str,
        project_id: str | None = None,
        memory_type: str | None = None,
        top_k: int = 5,
    ) -> list[tuple[MemoryRecord, float]]:
        """Keyword-based fallback search."""
        tokens = re.findall(r"\w+", query.lower())
        if not tokens:
            return []

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        where = "WHERE 1=1"
        params: list[Any] = []
        if project_id:
            where += " AND project_id = ?"
            params.append(project_id)
        if memory_type:
            where += " AND memory_type = ?"
            params.append(memory_type)

        rows = conn.execute(
            f"SELECT * FROM memories {where}", params
        ).fetchall()
        conn.close()

        scored: list[tuple[MemoryRecord, float]] = []
        for row in rows:
            content = (row["content"] or "").lower()
            score = sum(1 for t in tokens if t in content)
            if score > 0:
                record = self._row_to_record(row)
                # Normalize score by content length
                norm_score = score / max(len(content.split()), 1)
                scored.append((record, norm_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def search(
        self,
        query: str,
        project_id: str | None = None,
        memory_type: str | None = None,
        top_k: int = 5,
        use_semantic: bool = True,
    ) -> list[tuple[MemoryRecord, float]]:
        """Unified search: semantic with keyword fallback."""
        if use_semantic:
            results = self.semantic_search(
                query, project_id, memory_type, top_k
            )
            if results:
                return results
        # Fallback to keyword
        logger.info("Using keyword fallback for search: %s", query[:50])
        return self.keyword_search(query, project_id, memory_type, top_k)

    # -- Stats --

    def stats(self) -> dict[str, Any]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        total = conn.execute("SELECT COUNT(*) as c FROM memories").fetchone()["c"]
        by_type: dict[str, int] = {}
        rows = conn.execute(
            "SELECT memory_type, COUNT(*) as c FROM memories GROUP BY memory_type"
        ).fetchall()
        for r in rows:
            by_type[r["memory_type"]] = r["c"]

        total_chunks = (
            conn.execute("SELECT COUNT(*) as c FROM memory_chunks").fetchone()["c"]
        )
        total_docs = (
            conn.execute("SELECT COUNT(*) as c FROM documents").fetchone()["c"]
        )
        conn.close()

        return {
            "total_memories": total,
            "by_type": by_type,
            "total_chunks": total_chunks,
            "total_documents": total_docs,
            "embedding_provider": get_embedding_provider().available,
            "embedding_dimension": get_embedding_provider().dimension,
        }

    # -- Document ingestion --

    def ingest_document(
        self,
        filename: str,
        file_path: str,
        content: str,
        project_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Ingest a document into the knowledge base."""
        doc_id = str(uuid.uuid4())
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc).isoformat()

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT INTO documents
            (doc_id, filename, file_path, content_hash, chunk_count, created_at, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (
                doc_id,
                filename,
                file_path,
                content_hash,
                0,
                now,
                json.dumps(metadata or {}),
            ),
        )

        chunks = chunk_text(content)
        for i, chunk_text_val in enumerate(chunks):
            chunk_id = str(uuid.uuid4())
            provider = get_embedding_provider()
            chunk_emb = json.dumps(provider.embed(chunk_text_val))
            conn.execute(
                """
                INSERT INTO memory_chunks
                (chunk_id, memory_id, content, chunk_index, embedding)
                VALUES (?, ?, ?, ?, ?)
            """,
                (chunk_id, f"doc_{doc_id}", chunk_text_val, i, chunk_emb),
            )

        conn.execute(
            """
            UPDATE documents SET chunk_count = ? WHERE doc_id = ?
        """,
            (len(chunks), doc_id),
        )
        conn.commit()
        conn.close()

        logger.info("Ingested document %s (%d chunks)", doc_id, len(chunks))
        return doc_id

    # -- Helpers --

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            memory_id=row["memory_id"],
            memory_type=row["memory_type"],
            content=row["content"],
            source_task_id=row["source_task_id"],
            project_id=row["project_id"],
            metadata=json.loads(row["metadata"] or "{}"),
            embedding_ref=row["embedding_ref"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


# Repository cache by db_path
_memory_repos: dict[str, MemoryRepository] = {}


def get_memory_repository(db_path: str = "data/amos.db") -> MemoryRepository:
    global _memory_repos
    if db_path not in _memory_repos:
        _memory_repos[db_path] = MemoryRepository(db_path)
    return _memory_repos[db_path]
