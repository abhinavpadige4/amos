"""AMOS Stage 5 - LangGraph Shared State

Defines the typed state schema for the LangGraph workflow orchestration layer.
All nodes read from and write to this shared AMOSState.
"""

from typing import TypedDict, List, Optional, Any, Literal
from datetime import datetime
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Structured sub-schemas
# ---------------------------------------------------------------------------


class ExecutionStep(BaseModel):
    """A single step in an execution plan."""

    step_id: str
    description: str
    tool: Optional[str] = None          # tool name if tool-driven
    tool_params: Optional[dict[str, Any]] = None
    depends_on: List[str] = Field(default_factory=list)
    status: Literal["pending", "in_progress", "completed", "failed", "skipped"] = "pending"
    result: Optional[str] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    artifacts: List[str] = Field(default_factory=list)


class AgentResult(BaseModel):
    """Result from the existing Agent runtime."""

    tool_calls: List[str] = Field(default_factory=list)
    final_response: Optional[str] = None
    error: Optional[str] = None
    turn_count: int = 0
    events: List[dict[str, Any]] = Field(default_factory=list)
    success: bool = False


class TaskError(BaseModel):
    """Structured error information."""

    code: str
    message: str
    step_id: Optional[str] = None
    recoverable: bool = True
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class PlanValidation(BaseModel):
    """Validation outcome for a generated plan."""

    valid: bool
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Shared AMOSState (TypedDict for LangGraph)
# ---------------------------------------------------------------------------


class AMOSState(TypedDict, total=False):
    """Shared state carried through the LangGraph workflow.

    All nodes read from and write to this dictionary.  Fields marked
    total=False allow partial updates from individual nodes.
    """

    # ---- Identifiers ----
    task_id: str
    user_request: str
    project_path: Optional[str]
    project_id: Optional[str]
    agent_id: Optional[str]

    # ---- Classification / strategy ----
    task_category: Optional[Literal[
        "general_question",
        "coding",
        "research",
        "document_analysis",
        "browser_task",
        "external_integration_task",
        "multi_step_task",
    ]]
    execution_strategy: Optional[Literal["direct", "planned"]]
    execution_plan: Optional[List[ExecutionStep]]
    current_step: Optional[str]

    # ---- Results ----
    messages: List[dict[str, Any]]
    agent_results: Optional[AgentResult]
    tool_results: List[dict[str, Any]]
    artifacts: List[dict[str, Any]]
    errors: List[TaskError]

    # ---- Control flow ----
    retry_count: int
    max_retries: int
    approval_status: Optional[Literal["pending", "approved", "rejected"]]
    task_status: Optional[Literal[
        "pending", "running", "completed", "failed", "cancelled",
    ]]
    final_response: Optional[str]

    # ---- Workflow control ----
    next_node: Optional[str]
    needs_clarification: bool
    plan_valid: Optional[PlanValidation]

    # ---- Memory (Stage 6) ----
    retrieved_memories: Optional[list[dict[str, Any]]]
    memory_retrieved_at: Optional[str]
    memory_error: Optional[str]
    memory_extracted: Optional[bool]
    memory_extraction_error: Optional[str]
    project_id: Optional[str]

    # ---- Multi-Agent Selection (Stage 7) ----
    selected_agent: Optional[str]
    agent_selection_reason: Optional[str]
    route_confidence: float
    agent_tool_allowlist: list[str] = Field(default_factory=list)
    sequential_agents: list[str] = Field(default_factory=list)
    agent_handoff_from: Optional[str]
    agent_turn_count: int = Field(default=0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def initial_state(
    task_id: str,
    user_request: str,
    max_retries: int = 3,
    project_id: str | None = None,
    project_path: str | None = None,
) -> AMOSState:
    """Create a fresh AMOSState for a new task."""
    return AMOSState(
        task_id=task_id,
        user_request=user_request,
        project_path=project_path,
        project_id=project_id,
        task_category=None,
        execution_strategy=None,
        execution_plan=None,
        current_step=None,
        messages=[],
        agent_results=None,
        tool_results=[],
        artifacts=[],
        errors=[],
        retry_count=0,
        max_retries=max_retries,
        approval_status=None,
        task_status="pending",
        final_response=None,
        next_node=None,
        needs_clarification=False,
        plan_valid=None,
        # Memory fields
        retrieved_memories=None,
        memory_retrieved_at=None,
        memory_error=None,
        memory_extracted=None,
        memory_extraction_error=None,

        # Multi-agent fields
        selected_agent="general",
        agent_selection_reason="default",
        route_confidence=0.5,
        agent_tool_allowlist=[],
        sequential_agents=[],
        agent_handoff_from=None,
        agent_turn_count=0,
    )


def step_to_dict(step: ExecutionStep) -> dict[str, Any]:
    """Convert an ExecutionStep to a plain dict for state storage."""
    return step.model_dump()


def dict_to_step(d: dict[str, Any]) -> ExecutionStep:
    """Convert a plain dict back to an ExecutionStep."""
    return ExecutionStep(**d)
