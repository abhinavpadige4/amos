"""AMOS Stage 5 - Validation and Recovery

Validates execution results and implements bounded recovery logic.
"""

from __future__ import annotations

import logging
from typing import Any

from ambos_backend.agent_service import AgentService
from ambos_backend.orchestration.state import AMOSState, ExecutionStep

logger = logging.getLogger(__name__)


class Validator:
    """Validates agent execution results against the plan."""

    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max_retries

    def __call__(self, state: AMOSState) -> AMOSState:
        """Validate results and decide next step."""
        task_status = state.get("task_status")
        agent_results = state.get("agent_results")
        errors = state.get("errors", [])
        retry_count = state.get("retry_count", 0)
        plan = state.get("execution_plan") or []

        logger.info(
            "Validator: task %s status=%s retry=%d",
            state["task_id"], task_status, retry_count,
        )

        # Determine validation outcome
        if task_status == "completed" and agent_results and agent_results.get("success"):
            state["next_node"] = "finalize"
            state["plan_valid"] = {"valid": True, "errors": [], "warnings": []}
            logger.info("Validator: task %s validated OK", state["task_id"])
            return state

        # Failure handling
        retry_count += 1
        state["retry_count"] = retry_count

        if retry_count >= self.max_retries:
            logger.warning(
                "Validator: task %s max retries (%d) reached",
                state["task_id"], self.max_retries,
            )
            state["task_status"] = "failed"
            state["next_node"] = "finalize"
            state["plan_valid"] = {
                "valid": False,
                "errors": [f"Max retries ({self.max_retries}) reached"],
                "warnings": [],
            }
            return state

        # Recoverable failure -> re-plan or retry
        logger.info(
            "Validator: task %s retry %d/%d",
            state["task_id"], retry_count, self.max_retries,
        )
        state["task_status"] = "running"
        state["next_node"] = "planner" if plan else "executor"
        state["plan_valid"] = {
            "valid": False,
            "errors": [e.get("error", str(e)) for e in errors],
            "warnings": [f"Retry attempt {retry_count}"],
        }

        return state


__all__ = ["Validator"]


# ---------------------------------------------------------------------------
# Recovery node (placeholder - bounded, no infinite loops)
# ---------------------------------------------------------------------------


async def recovery_node(state: AMOSState) -> AMOSState:
    """Bounded recovery: re-plan or direct retry, then stop if unrecoverable."""
    logger.info("Recovery: task %s retry=%d",
                state["task_id"], state.get("retry_count", 0))

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)

    if retry_count >= max_retries:
        state["task_status"] = "failed"
        state["next_node"] = "finalize"
        state["plan_valid"] = {
            "valid": False,
            "errors": ["Recovery exhausted - max retries reached"],
            "warnings": [],
        }
        return state

    # Re-route to planner for a fresh plan, or executor for direct retry
    state["task_status"] = "running"
    state["next_node"] = "planner" if state.get("execution_plan") else "executor"
    return state


__all__ = ["Validator", "recovery_node"]
