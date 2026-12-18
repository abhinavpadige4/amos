"""AMOS Stage 6 — Memory Retrieval Node

Retrieves relevant memories (working, episodic, semantic, procedural)
before task execution and injects them into the workflow state.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ambos_backend.memory_manager import get_memory_repository
from ambos_backend.orchestration.state import AMOSState

logger = logging.getLogger(__name__)


class MemoryRetrievalNode:
    """Retrieves relevant memories for a task before execution."""

    def __init__(self, db_path: str = "data/amos.db") -> None:
        self.repo = get_memory_repository(db_path)
        self.top_k = 5

    async def __call__(self, state: AMOSState) -> AMOSState:
        """Retrieve memories relevant to the user request."""
        task_id = state["task_id"]
        user_request = state["user_request"]
        project_id = state.get("project_id")

        logger.info("MemoryRetrieval: retrieving memories for task %s", task_id)

        try:
            # Search across all memory categories
            results = self.repo.search(
                query=user_request,
                project_id=project_id,
                memory_type=None,
                top_k=self.top_k,
                use_semantic=True,
            )

            memories: list[dict[str, Any]] = []
            for record, score in results:
                memories.append(
                    {
                        "memory_id": record.memory_id,
                        "memory_type": record.memory_type,
                        "content": record.content,
                        "source_task_id": record.source_task_id,
                        "project_id": record.project_id,
                        "metadata": record.metadata,
                        "relevance_score": round(score, 4),
                        "created_at": record.created_at,
                    }
                )

            state["retrieved_memories"] = memories
            state["memory_retrieved_at"] = (
                __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                ).isoformat()
            )

            logger.info(
                "MemoryRetrieval: retrieved %d memories for task %s",
                len(memories),
                task_id,
            )

        except Exception as exc:
            logger.exception("MemoryRetrieval failed for task %s", task_id)
            state["retrieved_memories"] = []
            state["memory_error"] = str(exc)

        return state

    def build_context_prompt(self, state: AMOSState) -> str:
        """Build a context prompt from retrieved memories for the LLM."""
        memories = state.get("retrieved_memories", [])
        if not memories:
            return ""

        # Group by category
        by_category: dict[str, list[dict[str, Any]]] = {}
        for m in memories:
            cat = m.get("memory_type", "unknown")
            by_category.setdefault(cat, []).append(m)

        lines = ["## Relevant Memories (from past execution)"]
        for cat in ["semantic", "procedural", "episodic", "working"]:
            items = by_category.get(cat, [])
            if not items:
                continue
            lines.append(f"\n### {cat.title()}:")
            for m in items[:3]:  # Limit per category
                content = m.get("content", "")
                # Truncate long content
                if len(content) > 300:
                    content = content[:300] + "..."
                score = m.get("relevance_score", 0)
                lines.append(
                    f"- [{cat}] {content} (relevance: {score:.2f})"
                )

        lines.append(
            "\nUse these memories as context. Do not repeat information already known."
        )
        return "\n".join(lines)


# Repository cache by db_path
_memory_retrieval_nodes: dict[str, MemoryRetrievalNode] = {}


def get_memory_retrieval_node(db_path: str = "data/amos.db") -> MemoryRetrievalNode:
    global _memory_retrieval_nodes
    if db_path not in _memory_retrieval_nodes:
        _memory_retrieval_nodes[db_path] = MemoryRetrievalNode(db_path)
    return _memory_retrieval_nodes[db_path]
