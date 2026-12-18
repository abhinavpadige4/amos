"""AMOS Stage 5 - Planner Node

Breaks complex requests into executable steps with structured JSON output.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ambos_backend.orchestration.state import (
    AMOSState,
    ExecutionStep,
)

logger = logging.getLogger(__name__)


PLANNER_SYSTEM = """You are the AMOS Planner. Break complex requests into
executable steps.

Each step must have:
- step_id: unique identifier (e.g. "step_1")
- description: human-readable description
- tool: tool name if tool-driven, else null
- tool_params: parameters for the tool, else null
- depends_on: list of step_ids this step depends on
- status: always "pending" initially

Rules:
1. Only create steps that are genuinely needed. Simple requests
   should have 1-2 steps at most.
2. Each step must map to an available tool or a clear agent action.
3. Steps must be ordered by dependency.
4. Do not invent tools that do not exist.
5. Respond with JSON only.

Output schema:
{
  "steps": [
    {
      "step_id": "step_1",
      "description": "...",
      "tool": "write_file" | "shell" | "grep" | ... | null,
      "tool_params": {...} | null,
      "depends_on": [],
      "status": "pending"
    }
  ],
  "reasoning": "brief explanation of the plan"
}
"""


class Planner:
    """Breaks complex requests into executable steps."""

    def __init__(
        self,
        llm_client,
        available_tools: list[dict[str, Any]] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.available_tools = available_tools or []

    async def __call__(self, state: AMOSState) -> AMOSState:
        """Generate an execution plan and store it in state."""
        logger.info("Planner: planning task %s", state["task_id"])

        user_request = state["user_request"]
        category = state.get("task_category", "general_question")

        messages = [
            SystemMessage(
                content=(
                    PLANNER_SYSTEM
                    + (
                        "\nAvailable connected integration tools and schemas:\n"
                        + json.dumps(self.available_tools, ensure_ascii=False)
                        if self.available_tools
                        else ""
                    )
                )
            ),
            HumanMessage(
                content=(
                    f"Task category: {category}\n"
                    f"User request: {user_request}\n"
                    "Generate an execution plan."
                )
            ),
        ]

        result = await self._chat(messages)
        plan_data = self._parse_plan(result)

        # Convert to ExecutionStep objects
        steps = []
        for i, s in enumerate(plan_data.get("steps", [])):
            step = ExecutionStep(
                step_id=s.get("step_id", f"step_{i+1}"),
                description=s.get("description", ""),
                tool=s.get("tool"),
                tool_params=s.get("tool_params"),
                depends_on=s.get("depends_on", []),
                status="pending",
            )
            steps.append(step)

        state["execution_plan"] = [step.model_dump() for step in steps]
        state["current_step"] = steps[0].step_id if steps else None
        state["execution_strategy"] = "planned"
        state["next_node"] = "executor"

        logger.info(
            "Planner: created %d steps for task %s",
            len(steps),
            state["task_id"],
        )

        return state

    # -- internal -------------------------------------------------------

    async def _chat(self, messages: list) -> str:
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
        async for event in self.llm_client.chat_completion(
            messages=msgs,
            tools=None,
            stream=True,
        ):
            if event.type == StreamEventType.TEXT_DELTA and event.text_delta:
                chunks.append(event.text_delta.content)
            elif event.type == StreamEventType.ERROR:
                logger.error("Planner LLM error: %s", event.error)
                break

        return "".join(chunks)

    def _parse_plan(self, raw: str) -> dict[str, Any]:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            import re
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        return {"steps": [], "reasoning": "failed to parse plan"}


__all__ = ["Planner", "PLANNER_SYSTEM"]
