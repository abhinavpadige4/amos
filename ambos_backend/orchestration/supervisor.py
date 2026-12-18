"""AMOS Stage 5 - Supervisor Node

The Supervisor classifies the user request into a task category,
determines the execution strategy (direct vs planned), and decides
whether clarification is needed.
"""

from __future__ import annotations

import json
import logging
import asyncio
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ambos_backend.orchestration.state import (
    AMOSState,
    ExecutionStep,
    initial_state,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt for the supervisor
# ---------------------------------------------------------------------------

SUPERVISOR_SYSTEM = """You are the AMOS Supervisor. Your job is to classify
incoming user requests and decide how to route them.

Task categories:
- general_question: Simple information questions (e.g. "What is 2+2?")
- coding: Writing, editing, or debugging code
- research: Finding and summarising information
- document_analysis: Reading and analysing existing documents
- browser_task: Web navigation / interaction
- external_integration_task: Connecting to external services/APIs
- multi_step_task: Complex tasks requiring multiple steps/tools

Execution strategies:
- direct: Single agent run with available tools is sufficient
- planned: Needs explicit multi-step planning before execution

Rules:
1. If the request is ambiguous or missing critical information,
   set needs_clarification = true.
2. If the task is a simple question or single-action request,
   use execution_strategy = "direct".
3. If the task clearly needs multiple distinct steps (e.g. create
   a file, then run tests, then commit), use execution_strategy =
   "planned".
4. All coding, research, document analysis, browser, external
   integration, and multi_step tasks route to the existing Agent
   runtime with its available tools.
5. Do NOT invent specialist agents that do not exist. Route
   everything not explicitly planned to the existing Agent.

Respond with JSON only:
{
  "task_category": "<category>",
  "execution_strategy": "direct" | "planned",
  "needs_clarification": true | false,
  "reasoning": "brief explanation",
  "suggested_steps": ["step 1", "step 2", ...]  // only if planned
}
"""


# ---------------------------------------------------------------------------
# Supervisor node
# ---------------------------------------------------------------------------


class Supervisor:
    """Classifies requests and decides execution strategy."""

    def __init__(self, llm_client) -> None:
        self.llm_client = llm_client

    async def __call__(self, state: AMOSState) -> AMOSState:
        """Run the supervisor and update state."""
        logger.info("Supervisor: classifying task %s", state["task_id"])

        user_request = state["user_request"]

        messages = [
            SystemMessage(content=SUPERVISOR_SYSTEM),
            HumanMessage(content=user_request),
        ]

        # Ask the LLM for classification
        result = await self._chat(messages)

        classification = self._parse_classification(result)

        # Update state
        state["task_category"] = classification["task_category"]
        state["execution_strategy"] = classification["execution_strategy"]
        state["needs_clarification"] = classification["needs_clarification"]
        if classification["needs_clarification"]:
            state["task_status"] = "pending"
        else:
            state["task_status"] = "running"
        state["next_node"] = (
            "clarify" if classification["needs_clarification"]
            else "planner" if classification["execution_strategy"] == "planned"
            else "executor"
        )

        logger.info(
            "Supervisor: category=%s strategy=%s clarify=%s",
            state["task_category"],
            state["execution_strategy"],
            state["needs_clarification"],
        )

        return state

    # -- internal helpers ------------------------------------------------

    async def _chat(self, messages: list) -> str:
        """Send messages to the LLM and return the raw text."""
        from client.response import StreamEventType

        msgs = []
        for message in messages:
            role = message.type if hasattr(message, "type") else message.role
            msgs.append(
                {
                    "role": "user" if role == "human" else role,
                    "content": message.content,
                }
            )

        chunks = []
        # Use non-streaming for classification (more reliable than streaming)
        try:
            event = await asyncio.wait_for(
                self.llm_client._non_stream_response(
                    self.llm_client._get_primary(),
                    {
                        "model": self.llm_client.config.model_name,
                        "messages": msgs,
                        "stream": False,
                        "tools": None,
                        "tool_choice": "none",
                    },
                ),
                timeout=30,
            )
            if event.type == StreamEventType.TEXT_DELTA and event.text_delta:
                chunks.append(event.text_delta.content)
            elif event.type == StreamEventType.ERROR:
                logger.error("Supervisor LLM error: %s", event.error)
        except asyncio.TimeoutError:
            logger.error("Supervisor LLM call timed out after 30s")
        except Exception as e:
            logger.error("Supervisor LLM call failed: %s", e)

        return "".join(chunks)

    def _parse_classification(self, raw: str) -> dict[str, Any]:
        """Parse the supervisor's JSON response."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: try to extract JSON from markdown code blocks
            data = self._extract_json(raw)

        return {
            "task_category": data.get("task_category", "general_question"),
            "execution_strategy": data.get("execution_strategy", "direct"),
            "needs_clarification": bool(data.get("needs_clarification", False)),
            "reasoning": data.get("reasoning", ""),
            "suggested_steps": data.get("suggested_steps", []),
        }

    @staticmethod
    def _extract_json(raw: str) -> dict[str, Any]:
        """Best-effort JSON extraction from text."""
        import re

        # Try to find a JSON block
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        # Ultimate fallback
        return {
            "task_category": "general_question",
            "execution_strategy": "direct",
            "needs_clarification": False,
        }


# ---------------------------------------------------------------------------
# Clarify node (simple placeholder)
# ---------------------------------------------------------------------------


async def clarify_node(state: AMOSState) -> AMOSState:
    """Handle clarification requests by pausing and asking the user."""
    logger.info("Clarify: task %s needs clarification", state["task_id"])
    state["task_status"] = "pending"
    state["approval_status"] = "pending"
    state["next_node"] = None  # Wait for user input
    state["final_response"] = (
        "I need clarification before proceeding. "
        "Please provide more details about: "
        + state.get("user_request", "")
    )
    return state


__all__ = ["Supervisor", "clarify_node", "SUPERVISOR_SYSTEM"]
