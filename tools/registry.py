from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from config.config import Config
from hooks.hook_system import HookSystem
from safety.approval import ApprovalContext, ApprovalDecision, ApprovalManager
from tools.base import Tool, ToolInvocation, ToolResult, PermissionLevel
import logging
import time
from tools.builtin import ReadFileTool, get_all_builtin_tools
from tools.subagents import SubagentTool, get_default_subagent_definitions
from tools.integrations import create_integration_tools

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(self, config: Config):
        self._tools: dict[str, Tool] = {}
        self._mcp_tools: dict[str, Tool] = {}
        self.config = config
        self._audit_log: list[dict[str, Any]] = []

    @property
    def connected_mcp_servers(self) -> list[Tool]:
        return self._mcp_tools.values()

    @property
    def audit_log(self) -> list[dict[str, Any]]:
        return self._audit_log

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            logger.warning(f"Overwriting existing tool: {tool.name}")

        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")

    def register_mcp_tool(self, tool: Tool) -> None:
        self._mcp_tools[tool.name] = tool
        logger.debug(f"Registered MCP tool: {tool.name}")

    def unregister(self, name: str) -> bool:
        if name in self._tools:
            del self._tools[name]
            return True

        return False

    def get(self, name: str) -> Tool | None:
        if name in self._tools:
            return self._tools[name]
        elif name in self._mcp_tools:
            return self._mcp_tools[name]

        return None

    def get_tools(self) -> list[Tool]:
        tools: list[Tool] = []

        for tool in self._tools.values():
            tools.append(tool)

        for mcp_tool in self._mcp_tools.values():
            tools.append(mcp_tool)

        if self.config.allowed_tools is not None:
            allowed_set = set(self.config.allowed_tools)
            tools = [t for t in tools if t.name in allowed_set]

        return tools

    def get_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self.get_tools()]

    def _check_permission(self, tool: Tool) -> str | None:
        """Check if tool requires permission that is not granted.
        Returns error message if blocked, None if allowed."""
        if tool.permission_level == PermissionLevel.BLOCKED:
            return f"Tool '{tool.name}' is blocked from execution"
        return None

    async def invoke(
        self,
        name: str,
        params: dict[str, Any],
        cwd: Path,
        hook_system: HookSystem,
        approval_manager: ApprovalManager | None = None,
    ) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            result = ToolResult.error_result(
                f"Unknown tool: {name}",
                metadata={"tool_name": name},
            )
            await hook_system.trigger_after_tool(name, params, result)
            self._record_audit(name, params, result, 0.0, "unknown_tool")
            return result

        permission_error = self._check_permission(tool)
        if permission_error:
            result = ToolResult.error_result(
                permission_error,
                metadata={"tool_name": name, "permission_denied": True},
            )
            await hook_system.trigger_after_tool(name, params, result)
            self._record_audit(name, params, result, 0.0, "permission_denied")
            return result

        validation_errors = tool.validate_params(params)
        if validation_errors:
            result = ToolResult.error_result(
                f"Invalid parameters: {'; '.join(validation_errors)}",
                metadata={
                    "tool_name": name,
                    "validation_errors": validation_errors,
                },
            )

            await hook_system.trigger_after_tool(name, params, result)
            self._record_audit(name, params, result, 0.0, "validation_error")
            return result

        await hook_system.trigger_before_tool(name, params)
        invocation = ToolInvocation(
            params=params,
            cwd=cwd,
        )
        if approval_manager:
            confirmation = await tool.get_confirmation(invocation)
            if confirmation:
                context = ApprovalContext(
                    tool_name=name,
                    params=params,
                    is_mutating=tool.is_mutating(params),
                    affected_paths=confirmation.affected_paths,
                    command=confirmation.command,
                    is_dangerous=confirmation.is_dangerous,
                )

                decision = await approval_manager.check_approval(context)
                if decision == ApprovalDecision.REJECTED:
                    result = ToolResult.error_result(
                        "Operation rejected by safety policy"
                    )
                    await hook_system.trigger_after_tool(name, params, result)
                    self._record_audit(name, params, result, 0.0, "rejected")
                    return result
                elif decision == ApprovalDecision.NEEDS_CONFIRMATION:
                    approved = approval_manager.request_confirmation(confirmation)

                    if not approved:
                        result = ToolResult.error_result("User rejected the operation")
                        await hook_system.trigger_after_tool(name, params, result)
                        self._record_audit(name, params, result, 0.0, "user_rejected")
                        return result

        start_time = time.time()
        last_error: str | None = None
        result: ToolResult | None = None

        # Bounded retries only for explicitly retryable operations
        max_attempts = tool.max_retries if tool.retryable else 1

        try:
            for attempt in range(max_attempts):
                try:
                    result = await tool.execute(invocation)
                    last_error = None
                    if result.success:
                        break
                    last_error = result.error or "Tool execution failed"
                    if attempt < max_attempts - 1:
                        logger.warning(
                            f"Tool {name} attempt {attempt + 1} failed: {last_error}, retrying"
                        )
                except Exception as e:
                    logger.exception(f"Tool {name} raised unexpected error")
                    last_error = str(e)
                    result = ToolResult.error_result(
                        f"Internal error: {str(e)}",
                        metadata={
                            "tool_name": name,
                        },
                    )
                    if attempt < max_attempts - 1:
                        logger.warning(
                            f"Tool {name} attempt {attempt + 1} raised exception: {last_error}, retrying"
                        )
        finally:
            execution_time = time.time() - start_time
            if result is not None:
                result.execution_time = execution_time
                result.tool_name = name

        await hook_system.trigger_after_tool(name, params, result if result else ToolResult.error_result(last_error or "Unknown error"))
        final_result = result if result else ToolResult.error_result(last_error or "Unknown error")
        final_result.execution_time = execution_time
        final_result.tool_name = name

        self._record_audit(name, params, final_result, execution_time, "executed")
        return final_result

    def _record_audit(
        self,
        tool_name: str,
        params: dict[str, Any],
        result: ToolResult,
        execution_time: float,
        action: str,
    ) -> None:
        entry = {
            "tool_name": tool_name,
            "action": action,
            "params": params,
            "success": result.success,
            "error": result.error,
            "execution_time": execution_time,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._audit_log.append(entry)
        # Keep only last 1000 entries
        if len(self._audit_log) > 1000:
            self._audit_log = self._audit_log[-1000:]


def create_default_registry(config: Config) -> ToolRegistry:
    registry = ToolRegistry(config)

    for tool_class in get_all_builtin_tools():
        registry.register(tool_class(config))

    for subagent_def in get_default_subagent_definitions():
        registry.register(SubagentTool(config, subagent_def))

    for tool in create_integration_tools(config):
        registry.register(tool)

    return registry
