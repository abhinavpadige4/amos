"""AMOS Stage 7 - Dynamic Agent Router

Routes tasks to appropriate specialist agents based on:
1. Supervisor classification
2. Required tools
3. Workspace/project context
4. LLM-based selection when deterministic routing is ambiguous
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ambos_backend.orchestration.state import AMOSState
from agent.types import RoutingDecision as AgentRoutingDecision, AgentType, get_agent_registry

logger = logging.getLogger(__name__)


ROUTER_SYSTEM = """You are the AMOS Dynamic Router. Your job is to select the best agent type for a task.

## Agent Types Available
- general: General questions, miscellaneous tasks
- coding: Code generation, debugging, refactoring, testing
- research: Web research, technical investigation, document analysis
- browser: Browser automation and website interactions
- integration: MCP tools, GitHub, APIs and external integrations

## Routing Criteria
1. Task category from supervisor classification
2. Required tools needed to complete the task
3. Project/workspace context (code project, web research, API integration)
4. Confidence level in the selection

## Output Format (JSON only)
{
    "selected_agent": "<agent_type>",
    "reason": "explanation of why this agent was selected",
    "confidence": 0.0-1.0,
    "suggested_steps": ["step1", "step2"],
    "required_tools": ["tool1", "tool2"]
}

Rules:
1. If task clearly requires coding tools -> coding agent
2. If task clearly requires browser tools -> browser agent
3. If task clearly requires API/integration tools -> integration agent
4. If task is web research or document analysis -> research agent
5. Otherwise -> general agent

Consider sequential agent workflows if multiple capabilities are needed."""


class DynamicRouter:
    def __init__(self, max_turns: int = 100):
        self.max_turns = max_turns

    async def __call__(self, state: AMOSState) -> AMOSState:
        logger.info("Router: routing task %s", state["task_id"])

        task_category = state.get("task_category", "general_question")
        user_request = state["user_request"]
        project_path = state.get("project_path")
        memory_context = state.get("retrieved_memories", [])

        registry = get_agent_registry()

        deterministic_decision = self._deterministic_route(
            task_category, user_request, project_path, memory_context
        )

        if deterministic_decision and deterministic_decision.confidence >= 0.8:
            decision = deterministic_decision
        else:
            decision = await self._llm_route(state, registry)

        state["selected_agent"] = decision.selected_agent
        state["agent_selection_reason"] = decision.reason
        state["route_confidence"] = decision.confidence
        state["agent_tool_allowlist"] = decision.required_tools

        next_route = state.get("next_node", "executor")
        if next_route in ("planner", "executor"):
            state["next_node"] = f"agent_{decision.selected_agent}"

        logger.info(
            "Router: task %s -> agent %s (confidence=%s)",
            state["task_id"],
            decision.selected_agent,
            decision.confidence,
        )

        return state

    def _deterministic_route(
        self,
        task_category: str,
        user_request: str,
        project_path: str | None,
        memory_context: list,
    ) -> AgentRoutingDecision | None:
        task_lower = task_category.lower() if task_category else ""
        request_lower = user_request.lower() if user_request else ""
        project_lower = project_path.lower() if project_path else ""

        if task_lower in ("browser_task",):
            return self._return_decision(
                selected_agent="browser",
                reason=f"Task classified as '{task_category}'",
                confidence=0.95,
                required_tools=["browser_*"],
            )

        if task_lower in ("external_integration_task",):
            return self._return_decision(
                selected_agent="integration",
                reason=f"Task classified as '{task_category}'",
                confidence=0.9,
                required_tools=["github_*", "mcp_*", "api_*"],
            )

        code_indicators = [
            "code", "function", "class", "method", "script", "test",
            "bug", "fix", "refactor", "write", "edit", "compile", "build",
            ".py", ".js", ".ts", ".java", ".go", ".cpp", ".md",
            "create a file", "generate code", "debug", "implement"
        ]
        if any(ind in request_lower for ind in code_indicators):
            if project_path:
                return self._return_decision(
                    selected_agent="coding",
                    reason=f"Coding task with project context",
                    confidence=0.9,
                    required_tools=["write_file", "edit", "shell", "read_file"],
                )

        web_indicators = ["research", "find", "search", "web", "website", "scrape"]
        if any(ind in request_lower for ind in web_indicators):
            return self._return_decision(
                selected_agent="research",
                reason=f"Research task detected",
                confidence=0.85,
                required_tools=["search_web", "read_file"],
            )

        return None

    def _return_decision(
        self,
        selected_agent: str,
        reason: str,
        confidence: float = 0.5,
        suggested_steps: list[str] = None,
        required_tools: list[str] = None,
    ) -> AgentRoutingDecision:
        if suggested_steps is None:
            suggested_steps = []
        if required_tools is None:
            required_tools = []
        return AgentRoutingDecision(
            selected_agent=selected_agent,
            reason=reason,
            confidence=confidence,
            suggested_steps=suggested_steps,
            required_tools=required_tools,
        )

    async def _llm_route(
        self, state: AMOSState, registry: Any
    ) -> AgentRoutingDecision:
        user_request = state.get("user_request", "")
        task_category = state.get("task_category", "general_question")
        project_path = state.get("project_path", "")

        messages = [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(
                content=f"Task Category: {task_category}\n"
                f"Project Path: {project_path or 'None'}\n"
                f"User Request: {user_request}\n\n"
                f"Route this task to the best agent type. "
                f"Respond with JSON only."
            ),
        ]

        try:
            from client.llm_client import LLMClient
            from config.config import Config

            config = Config()
            client = LLMClient(config=config)

            chunks = []
            async for event in client.chat_completion(
                messages=messages,
                tools=None,
                stream=True,
            ):
                if hasattr(event, "text_delta") and event.text_delta:
                    chunks.append(event.text_delta.content)
                elif hasattr(event, "error") and event.error:
                    logger.error("Router LLM error: %s", event.error)

            raw_response = "".join(chunks)
            return self._parse_decision(raw_response)

        except Exception as e:
            logger.error("Router LLM failed, using fallback: %s", e)
            return self._fallback_route(task_category)

    def _parse_decision(self, raw: str) -> AgentRoutingDecision:
        try:
            data = json.loads(raw)
            return self._return_decision(
                selected_agent=data.get("selected_agent", "general"),
                reason=data.get("reason", "LLM routing"),
                confidence=min(1.0, max(0.0, float(data.get("confidence", 0.5)))),
                suggested_steps=data.get("suggested_steps", []),
                required_tools=data.get("required_tools", []),
            )
        except json.JSONDecodeError:
            json_match = re.search(r"\{[^}]*\"selected_agent\"[^}]*\}", raw)
            if json_match:
                try:
                    data = json.loads(json_match.group())
                    return self._return_decision(
                        selected_agent=data.get("selected_agent", "general"),
                        reason=data.get("reason", "Parsed from response"),
                        confidence=0.6,
                        suggested_steps=[],
                        required_tools=data.get("required_tools", []),
                    )
                except json.JSONDecodeError:
                    pass

            return self._return_decision(
                selected_agent="general",
                reason="Failed to parse LLM response, using default",
                confidence=0.3,
            )

    def _fallback_route(self, task_category: str) -> AgentRoutingDecision:
        fallback_map = {
            "coding": ("coding", 0.6),
            "research": ("research", 0.55),
            "browser_task": ("browser", 0.7),
            "external_integration_task": ("integration", 0.65),
            "document_analysis": ("research", 0.5),
            "general_question": ("general", 0.5),
        }
        agent_type, confidence = fallback_map.get(
            task_category, ("general", 0.3)
        )
        return self._return_decision(
            selected_agent=agent_type,
            reason=f"Fallback routing for '{task_category}'",
            confidence=confidence,
        )


def get_router() -> DynamicRouter:
    return DynamicRouter()