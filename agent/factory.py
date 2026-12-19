"""Agent Factory - Creates specialized agent instances with isolated contexts."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from agent.agent import Agent
from agent.types import AgentDefinition, AgentType, get_agent_registry
from config.config import Config
from agent.prompts import get_agent_prompt


class AgentFactory:
    """Factory for creating specialized agent instances."""

    def __init__(self, base_config: Config):
        self.base_config = base_config
        self.registry = get_agent_registry()

    def create_agent(
        self,
        agent_type: AgentType,
        cwd: Optional[Path] = None,
        project_path: Optional[str] = None,
        execution_plan: Optional[list] = None,
        memory_context: Optional[str] = None,
    ) -> Agent:
        """Create a specialized agent instance with isolated context."""
        agent_def = self.registry.get_agent(agent_type)
        if not agent_def:
            agent_def = self.registry.get_agent("general")

        config = self._build_agent_config(
            agent_type=agent_type,
            agent_def=agent_def,
            cwd=cwd or self.base_config.cwd,
            project_path=project_path,
            execution_plan=execution_plan,
            memory_context=memory_context,
        )

        return Agent(config)

    def _build_agent_config(
        self,
        agent_type: AgentType,
        agent_def: AgentDefinition,
        cwd: Path,
        project_path: Optional[str],
        execution_plan: Optional[list],
        memory_context: Optional[str],
    ) -> Config:
        """Build a Config object for a specialized agent."""
        config_dict = self.base_config.model_copy().to_dict()

        config_dict["cwd"] = str(cwd)
        config_dict["max_turns"] = agent_def.max_turns

        system_prompt = self._build_system_prompt(
            agent_type=agent_type,
            agent_def=agent_def,
            project_path=project_path,
            execution_plan=execution_plan,
            memory_context=memory_context,
        )

        config_dict["developer_instructions"] = system_prompt

        config_dict["allowed_tools"] = agent_def.allowed_tools

        # ponytail: per-agent Ollama model picks only apply to Ollama; other
        # providers must keep their configured model (env or saved provider).
        config_dict["model_name_override"] = (
            self.base_config.model_name_override
            or (
                self._get_model_for_agent(agent_type)
                if self.base_config.provider == "ollama"
                else None
            )
        )

        new_config = Config(**config_dict)
        new_config.tool_allowlist = agent_def.allowed_tools

        return new_config

    def _build_system_prompt(
        self,
        agent_type: AgentType,
        agent_def: AgentDefinition,
        project_path: Optional[str],
        execution_plan: Optional[list],
        memory_context: Optional[str],
    ) -> str:
        """Build the system prompt for an agent."""
        prompt = get_agent_prompt(agent_type)

        if project_path:
            prompt += f"\n\n## Project Context\nWorking in: {project_path}"

        if execution_plan:
            import json
            plan_str = json.dumps(execution_plan, ensure_ascii=False, indent=2)
            prompt += f"\n\n## Execution Plan\n{plan_str}"

        if memory_context:
            prompt += f"\n\n## Relevant Memory\n{memory_context}"

        return prompt

    def _get_model_for_agent(self, agent_type: AgentType) -> str:
        """Get the optimal model for an agent type."""
        model_map = {
            "coding": "qwen3:32b",
            "research": "qwen3:72b",
            "browser": "qwen3:8b",
            "integration": "qwen3:32b",
            "general": "qwen3:8b",
        }
        return model_map.get(agent_type, "qwen3:8b")

    def get_agent_identity(self, agent_type: AgentType) -> dict:
        """Get identity information for an agent."""
        agent_def = self.registry.get_agent(agent_type)
        if not agent_def:
            return {"name": "GeneralAgent", "agent_id": str(uuid.uuid4())}

        return {
            "name": agent_def.name,
            "agent_type": agent_type,
            "agent_id": str(uuid.uuid4()),
        }


def create_agent_factory(base_config: Config) -> AgentFactory:
    """Create an AgentFactory instance."""
    return AgentFactory(base_config)