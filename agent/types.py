"""Agent types, capabilities, and registry for multi-agent routing."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


AgentType = Literal["general", "coding", "research", "browser", "integration"]


AGENT_CAPABILITIES = {
    "general": {
        "description": "General questions and miscellaneous tasks",
        "allowed_tools": [
            "read_file", "grep", "glob", "list_dir", "shell",
            "write_file", "edit", "memory", "think"
        ],
        "system_prompt": (
            "You are the General Agent. Handle miscellaneous tasks, "
            "questions, and tasks that don't fit specialized agents. "
            "You have access to most tools but should prefer simpler approaches first."
        ),
        "max_turns": 100,
    },
    "coding": {
        "description": "Code generation, debugging, refactoring, and testing",
        "allowed_tools": [
            "read_file", "grep", "glob", "list_dir", "shell",
            "write_file", "edit", "edit_file", "shell", "memory", "think"
        ],
        "system_prompt": (
            "You are the Coding Agent. Your job is software engineering tasks: "
            "writing code, fixing bugs, refactoring, and testing. "
            "Prioritize reading existing code before making changes. "
            "Follow project conventions and AGENTS.md if present."
        ),
        "max_turns": 150,
    },
    "research": {
        "description": "Web research, technical investigation, document analysis",
        "allowed_tools": [
            "read_file", "grep", "glob", "list_dir", "search_web", "memory", "think"
        ],
        "system_prompt": (
            "You are the Research Agent. Your job is to investigate topics, "
            "find and summarize information, and analyze documents. "
            "Use search tools to find relevant information and "
            "summarize findings clearly and concisely."
        ),
        "max_turns": 100,
    },
    "browser": {
        "description": "Browser automation and website interactions",
        "allowed_tools": [
            "browser_navigate", "browser_click", "browser_type",
            "browser_scrape", "read_file", "grep", "shell", "memory"
        ],
        "system_prompt": (
            "You are the Browser Agent. Your job is web navigation, "
            "browser automation, and website interactions. "
            "Use browser tools to complete tasks requiring web access."
        ),
        "max_turns": 80,
    },
    "integration": {
        "description": "MCP tools, GitHub, APIs and external integrations",
        "allowed_tools": [
            "read_file", "grep", "glob", "list_dir", "shell",
            "memory", "think", "github_*", "mcp_*", "api_*"
        ],
        "system_prompt": (
            "You are the Integration Agent. Your job is working with "
            "external services, APIs, GitHub, MCP servers, and integrations. "
            "Handle authentication, data exchange, and external tool operations."
        ),
        "max_turns": 120,
    },
}


class AgentDefinition(BaseModel):
    name: str
    agent_type: AgentType
    description: str
    system_prompt: str
    allowed_tools: list[str] = Field(default_factory=list)
    max_turns: int = Field(default=100)
    timeout_seconds: int = Field(default=300)
    requires_tools: list[str] = Field(default_factory=list)
    tool_categories: list[str] = Field(default_factory=list)


class RoutingDecision(BaseModel):
    selected_agent: AgentType = "general"
    reason: str = ""
    suggested_steps: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class _AgentRegistry:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._agents: dict[str, AgentDefinition] = {}
            cls._instance._initialized = False
        return cls._instance

    def _initialize(self):
        if self._initialized:
            return
        for agent_type, config in AGENT_CAPABILITIES.items():
            self._agents[agent_type] = AgentDefinition(
                name=f"{agent_type.capitalize()}Agent",
                agent_type=agent_type,
                description=config["description"],
                system_prompt=config["system_prompt"],
                allowed_tools=config["allowed_tools"],
                max_turns=config["max_turns"],
                timeout_seconds=300,
                tool_categories=self._get_tool_categories(agent_type),
            )
        self._initialized = True

    def _get_tool_categories(self, agent_type: AgentType) -> list[str]:
        categories = {
            "general": [],
            "coding": ["file_ops", "shell", "testing"],
            "research": ["search", "document"],
            "browser": ["browser"],
            "integration": ["api", "mcp", "github"],
        }
        return categories.get(agent_type, [])

    def get_agent(self, agent_type: AgentType) -> AgentDefinition | None:
        self._initialize()
        return self._agents.get(agent_type)

    def get_all_agents(self) -> dict[str, AgentDefinition]:
        self._initialize()
        return self._agents.copy()

    def get_agents_by_tool(self, tool_name: str) -> list[AgentDefinition]:
        self._initialize()
        result = []
        for agent in self._agents.values():
            if agent.allowed_tools and any(
                t.replace("*", "") in tool_name.replace("*", "")
                for t in agent.allowed_tools
            ):
                result.append(agent)
        return result

    def get_routing_decision(self, task_category: str, tools_needed: list[str] = None) -> RoutingDecision:
        if task_category == "coding":
            return RoutingDecision(
                selected_agent="coding",
                reason=f"Task classified as '{task_category}'",
                required_tools=tools_needed or [],
                confidence=0.9,
            )
        if task_category == "research":
            return RoutingDecision(
                selected_agent="research",
                reason=f"Task classified as '{task_category}'",
                required_tools=tools_needed or [],
                confidence=0.85,
            )
        if task_category == "browser_task":
            return RoutingDecision(
                selected_agent="browser",
                reason=f"Task classified as '{task_category}'",
                required_tools=tools_needed or ["browser_*"],
                confidence=0.9,
            )
        if task_category == "external_integration_task":
            return RoutingDecision(
                selected_agent="integration",
                reason=f"Task classified as '{task_category}'",
                required_tools=tools_needed or [],
                confidence=0.85,
            )
        return RoutingDecision(
            selected_agent="general",
            reason=f"Default routing for '{task_category}'",
            required_tools=tools_needed or [],
            confidence=0.7,
        )


def get_agent_registry() -> _AgentRegistry:
    return _AgentRegistry()