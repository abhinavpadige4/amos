"""AMOS Stage 6 — Memory Extraction Node

After task completion, extracts:
- Task summary
- Useful facts and decisions
- Reusable solutions (procedural memory)
- Failures and recovery patterns (episodic memory)
- Technical project knowledge (semantic memory)

Extraction errors never cause the original task to fail.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ambos_backend.memory_manager import (
    MemoryCategory,
    get_memory_repository,
)
from ambos_backend.orchestration.state import AMOSState

logger = logging.getLogger(__name__)


class MemoryExtractionNode:
    """Extracts and stores memories from a completed task."""

    def __init__(self, db_path: str = "data/amos.db") -> None:
        self.repo = get_memory_repository(db_path)

    async def __call__(self, state: AMOSState) -> AMOSState:
        """Extract memories from completed task."""
        task_id = state["task_id"]
        user_request = state["user_request"]
        task_status = state.get("task_status", "unknown")
        final_response = state.get("final_response", "")
        agent_results = state.get("agent_results") or {}
        errors = state.get("errors", [])
        tool_results = state.get("tool_results", [])

        logger.info("MemoryExtraction: extracting memories for task %s", task_id)

        try:
            project_id = state.get("project_id")

            # 1. Episodic: task outcome summary
            outcome = "completed" if task_status == "completed" else "failed"
            episodic_content = (
                f"Task: {user_request}\n"
                f"Outcome: {outcome}\n"
                f"Final response: {final_response[:500] if final_response else 'None'}\n"
            )
            if errors:
                episodic_content += f"\nErrors encountered: {'; '.join(str(e) for e in errors[:3])}\n"
            if tool_results:
                tools_used = [t.get("tool_name", "unknown") for t in tool_results]
                episodic_content += f"\nTools used: {', '.join(tools_used)}\n"

            self.repo.create(
                memory_type=MemoryCategory.EPISODIC,
                content=episodic_content,
                source_task_id=task_id,
                project_id=project_id,
                metadata={
                    "outcome": outcome,
                    "task_category": state.get("task_category"),
                    "execution_strategy": state.get("execution_strategy"),
                    "retry_count": state.get("retry_count", 0),
                    "tools_used": [t.get("tool_name") for t in tool_results],
                },
            )

            # 2. Semantic: extract technical facts from final response
            if final_response and task_status == "completed":
                semantic_content = (
                    f"Task: {user_request}\n"
                    f"Solution summary: {final_response[:1000]}\n"
                )
                self.repo.create(
                    memory_type=MemoryCategory.SEMANTIC,
                    content=semantic_content,
                    source_task_id=task_id,
                    project_id=project_id,
                    metadata={
                        "task_category": state.get("task_category"),
                        "derived_from": "final_response",
                    },
                )

            # 3. Procedural: extract successful patterns
            if task_status == "completed" and agent_results:
                tools_used = [
                    t.get("tool_name")
                    for t in tool_results
                    if t.get("status") == "completed"
                ]
                if tools_used:
                    procedural_content = (
                        f"Successful pattern for: {user_request}\n"
                        f"Tools used in order: {', '.join(tools_used)}\n"
                        f"Outcome: {final_response[:300] if final_response else 'completed'}\n"
                    )
                    self.repo.create(
                        memory_type=MemoryCategory.PROCEDURAL,
                        content=procedural_content,
                        source_task_id=task_id,
                        project_id=project_id,
                        metadata={
                            "tools_used": tools_used,
                            "task_category": state.get("task_category"),
                            "success": True,
                        },
                    )

            # 4. Working memory: current task context (always store)
            working_content = (
                f"Task: {user_request}\n"
                f"Status: {task_status}\n"
                f"Category: {state.get('task_category', 'unknown')}\n"
                f"Strategy: {state.get('execution_strategy', 'direct')}\n"
                f"Final: {final_response[:500] if final_response else 'N/A'}\n"
            )
            self.repo.create(
                memory_type=MemoryCategory.WORKING,
                content=working_content,
                source_task_id=task_id,
                project_id=project_id,
                metadata={
                    "task_status": task_status,
                    "is_current": True,
                },
            )

            state["memory_extracted"] = True
            state["memory_extraction_error"] = None
            logger.info(
                "MemoryExtraction: memories stored for task %s", task_id
            )

        except Exception as exc:
            # Extraction must NOT cause the task to fail
            logger.exception("MemoryExtraction failed for task %s", task_id)
            state["memory_extracted"] = False
            state["memory_extraction_error"] = str(exc)

        return state


# Repository cache by db_path
_memory_extraction_nodes: dict[str, MemoryExtractionNode] = {}


def get_memory_extraction_node(db_path: str = "data/amos.db") -> MemoryExtractionNode:
    global _memory_extraction_nodes
    if db_path not in _memory_extraction_nodes:
        _memory_extraction_nodes[db_path] = MemoryExtractionNode(db_path)
    return _memory_extraction_nodes[db_path]
