"""Tests for multi-agent routing and execution."""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from agent.types import (
    AgentType,
    AgentDefinition,
    RoutingDecision,
    get_agent_registry,
)
from ambos_backend.orchestration.state import AMOSState, initial_state
from agent.factory import AgentFactory
from config.config import Config


class TestAgentRegistry:
    """Tests for AgentRegistry functionality."""

    def setup_method(self):
        registry = get_agent_registry()
        if hasattr(registry, '_initialized') and registry._initialized:
            registry._agents.clear()
            registry._initialized = False

    def test_get_agent_returns_definition(self):
        registry = get_agent_registry()
        coding_agent = registry.get_agent("coding")
        assert coding_agent is not None
        assert coding_agent.agent_type == "coding"
        assert "read_file" in coding_agent.allowed_tools
        assert "write_file" in coding_agent.allowed_tools

    def test_get_all_agents_returns_all(self):
        registry = get_agent_registry()
        agents = registry.get_all_agents()
        assert "general" in agents
        assert "coding" in agents
        assert "research" in agents
        assert "browser" in agents
        assert "integration" in agents