"""AMOS Stage 5 - LangGraph Workflow

Builds the StateGraph that orchestrates the AMOS agent workflow:

NEW Multi-Agent Flow:
START -> Memory Retrieval -> Supervisor -> Dynamic Router
                                              ├─→ general_executor
                                              ├─→ coding_agent
                                              ├─→ research_agent
                                              ├─→ browser_agent  
                                              ├─→ integration_agent
                                              └─→ clarify
                                    Each Agent -> Validator -> (finalize | recovery)
                                    Finalize -> Memory Extraction -> END

Backward Compatible Flow (direct mode):
START -> Memory Retrieval -> Supervisor -> (clarify | planner | executor)
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from typing import Any

from langgraph.graph import StateGraph, START, END

from ambos_backend.orchestration.executor import Executor
from ambos_backend.orchestration.router import DynamicRouter
from ambos_backend.orchestration.memory_extraction import get_memory_extraction_node
from ambos_backend.orchestration.memory_retrieval import get_memory_retrieval_node
from ambos_backend.orchestration.planner import Planner
from ambos_backend.orchestration.state import AMOSState, initial_state
from ambos_backend.orchestration.validation import Validator, recovery_node
from ambos_backend.orchestration.supervisor import Supervisor, clarify_node
from config.config import Config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SQLite checkpointer (minimal, coordinated with TaskManager)
# ---------------------------------------------------------------------------


class SQLiteCheckpointer:
    """Minimal SQLite checkpointer for LangGraph workflow state.

    Stores workflow state per thread_id (task_id) so that execution
    can be resumed after interruption. Coordinates with the existing
    TaskManager persistence (task_status, final_response, error).
    """

    def __init__(self, db_path: str = "data/amos.db") -> None:
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        import os
        db_dir = self.db_path.rsplit("/", 1)[0] if "/" in self.db_path else ""
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS workflow_checkpoints (
                thread_id TEXT PRIMARY KEY,
                checkpoint_id TEXT NOT NULL,
                state_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_checkpoints_thread
            ON workflow_checkpoints(thread_id)
        """)
        conn.commit()
        conn.close()

    def put(self, thread_id: str, checkpoint_id: str, state: AMOSState) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT OR REPLACE INTO workflow_checkpoints "
            "(thread_id, checkpoint_id, state_json, created_at) "
            "VALUES (?, ?, ?, ?)",
            (
                thread_id,
                checkpoint_id,
                json.dumps(state, default=str),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        conn.close()

    def get(self, thread_id: str) -> AMOSState | None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute(
            "SELECT state_json FROM workflow_checkpoints "
            "WHERE thread_id = ? ORDER BY created_at DESC LIMIT 1",
            (thread_id,),
        )
        row = cursor.fetchone()
        conn.close()
        if row:
            return json.loads(row[0])
        return None

    def delete(self, thread_id: str) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "DELETE FROM workflow_checkpoints WHERE thread_id = ?",
            (thread_id,),
        )
        conn.commit()
        conn.close()


# ---------------------------------------------------------------------------
# Workflow builder
# ---------------------------------------------------------------------------


class AMOSWorkflow:
    """Builds and runs the LangGraph StateGraph for AMOS."""

    def __init__(
        self,
        config: Config,
        db_path: str = "data/amos.db",
        max_retries: int = 3,
    ) -> None:
        self.config = config
        self.db_path = db_path
        self.max_retries = max_retries
        self.checkpointer = SQLiteCheckpointer(db_path)
        self.graph = self._build_graph()

    # -- node factories --------------------------------------------------

    def _make_supervisor(self) -> Supervisor:
        from client.llm_client import LLMClient
        return Supervisor(LLMClient(config=self.config))

    def _make_planner(self) -> Planner:
        from client.llm_client import LLMClient
        from tools.integrations import create_integration_tools

        integration_tools = create_integration_tools(self.config)
        available_tools = [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.schema,
            }
            for tool in integration_tools
        ]
        return Planner(
            LLMClient(config=self.config),
            available_tools=available_tools,
        )

    def _make_executor(self) -> Executor:
        return Executor(config=self.config)

    def _make_memory_retrieval(self):
        from ambos_backend.orchestration.memory_retrieval import (
            get_memory_retrieval_node,
        )
        return get_memory_retrieval_node(self.db_path)

    def _make_memory_extraction(self):
        from ambos_backend.orchestration.memory_extraction import (
            get_memory_extraction_node,
        )
        return get_memory_extraction_node(self.db_path)

    def _make_validator(self) -> Validator:
        return Validator(max_retries=self.max_retries)

    def _make_router(self) -> DynamicRouter:
        return DynamicRouter(max_turns=self.max_retries)

    # -- graph construction ---------------------------------------------

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(AMOSState)

        # Nodes
        builder.add_node("memory_retrieval", self._make_memory_retrieval().__call__)
        builder.add_node("supervisor", self._make_supervisor().__call__)
        builder.add_node("router", self._make_router().__call__)
        builder.add_node("clarify", clarify_node)
        builder.add_node("planner", self._make_planner().__call__)
        builder.add_node("general_executor", self._make_executor().__call__)
        builder.add_node("coding_agent", self._make_executor().__call__)
        builder.add_node("research_agent", self._make_executor().__call__)
        builder.add_node("browser_agent", self._make_executor().__call__)
        builder.add_node("integration_agent", self._make_executor().__call__)
        builder.add_node("validator", self._make_validator().__call__)
        builder.add_node("recovery", recovery_node)
        builder.add_node("finalize", self._finalize_node)
        builder.add_node("memory_extraction", self._make_memory_extraction().__call__)

        # Edges
        builder.add_edge(START, "memory_retrieval")

        # Memory Retrieval -> Supervisor
        builder.add_edge("memory_retrieval", "supervisor")

        # Supervisor -> Router (NEW: dynamic agent routing)
        builder.add_edge("supervisor", "router")

        # Conditional routing from router to agents
        builder.add_conditional_edges(
            "router",
            self._route_from_router,
            {
                "general": "general_executor",
                "coding": "coding_agent",
                "research": "research_agent",
                "browser": "browser_agent",
                "integration": "integration_agent",
                "clarify": "clarify",
                "planner": "planner",
            },
        )

        # Planner path (backward compatible)
        builder.add_edge("planner", "general_executor")

        # Each agent -> Validator
        builder.add_edge("general_executor", "validator")
        builder.add_edge("coding_agent", "validator")
        builder.add_edge("research_agent", "validator")
        builder.add_edge("browser_agent", "validator")
        builder.add_edge("integration_agent", "validator")

        # Conditional routing from validator
        builder.add_conditional_edges(
            "validator",
            self._route_from_validator,
            {
                "finalize": "finalize",
                "planner": "planner",
                "executor": "general_executor",
                "recovery": "recovery",
            },
        )

        # Recovery -> planner or executor
        builder.add_conditional_edges(
            "recovery",
            self._route_from_recovery,
            {
                "planner": "planner",
                "executor": "general_executor",
                "finalize": "finalize",
            },
        )

        # Finalize -> Memory Extraction -> END
        builder.add_edge("finalize", "memory_extraction")
        builder.add_edge("memory_extraction", END)

        # Clarify -> END (wait for user)
        builder.add_edge("clarify", END)

        return builder.compile(checkpointer=None)

    # -- conditional routing -------------------------------------------

    @staticmethod
    def _route_from_supervisor(state: AMOSState) -> str:
        if state.get("needs_clarification"):
            return "clarify"
        strategy = state.get("execution_strategy")
        if strategy == "planned":
            return "planner"
        return "router"

    @staticmethod
    def _route_from_router(state: AMOSState) -> str:
        selected_agent = state.get("selected_agent", "general")
        agent_turn_count = state.get("agent_turn_count", 0)

        if agent_turn_count >= state.get("max_retries", 3):
            return "recovery"

        state["agent_turn_count"] = agent_turn_count + 1

        if selected_agent == "general":
            return "general_executor"
        return selected_agent

    @staticmethod
    def _route_from_validator(state: AMOSState) -> str:
        status = state.get("task_status")
        if status == "completed":
            return "finalize"
        if status == "failed":
            return "recovery"
        # Still running -> retry executor or planner
        if state.get("execution_plan"):
            return "planner"
        return "executor"

    @staticmethod
    def _route_from_recovery(state: AMOSState) -> str:
        status = state.get("task_status")
        if status == "failed":
            return "finalize"
        if state.get("execution_plan"):
            return "planner"
        return "executor"

    # -- nodes ----------------------------------------------------------

    async def _finalize_node(self, state: AMOSState) -> AMOSState:
        """Final node: prepare final response."""
        logger.info("Finalize: task %s status=%s",
                    state["task_id"], state.get("task_status"))
        return state

    # -- public API -----------------------------------------------------

    async def run(
        self,
        task_id: str,
        user_request: str,
        max_retries: int | None = None,
        project_path: str | None = None,
        project_id: str | None = None,
    ) -> AMOSState:
        """Run the workflow for a task."""
        # Check for existing checkpoint (resume)
        existing = self.checkpointer.get(task_id)
        if existing:
            logger.info("Workflow: resuming task %s from checkpoint", task_id)
            state = existing
        else:
            state = initial_state(
                task_id,
                user_request,
                max_retries or self.max_retries,
                project_id=project_id,
                project_path=project_path,
            )

        # Run the graph (no built-in checkpointer; we handle persistence manually)
        result = await self.graph.ainvoke(state)

        # Persist checkpoint
        self.checkpointer.put(task_id, f"ckpt_{task_id}", result)

        return result

    async def resume(self, task_id: str) -> AMOSState:
        """Resume a suspended task from its checkpoint."""
        existing = self.checkpointer.get(task_id)
        if not existing:
            raise ValueError(f"No checkpoint found for task {task_id}")

        result = await self.graph.ainvoke(existing)
        self.checkpointer.put(task_id, f"ckpt_{task_id}", result)
        return result

    def get_state(self, task_id: str) -> AMOSState | None:
        """Get the current workflow state for a task."""
        return self.checkpointer.get(task_id)

    def clear(self, task_id: str) -> None:
        """Clear the checkpoint for a task."""
        self.checkpointer.delete(task_id)


__all__ = ["AMOSWorkflow", "SQLiteCheckpointer", "AMOSState"]
