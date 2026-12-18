from typing import Any
from config.config import Config
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult
from tools.mcp.client import MCPClient, MCPToolInfo
from utils.paths import resolve_path


class MCPTool(Tool):

    def __init__(
        self,
        config: Config,
        client: MCPClient,
        tool_info: MCPToolInfo,
        name: str,
    ) -> None:
        super().__init__(config)
        self._tool_info = tool_info
        self._client = client
        self.name = name
        self.description = self._tool_info.description

    @property
    def schema(self) -> dict[str, Any]:
        input_schema = self._tool_info.input_schema or {}
        return {
            "type": "object",
            "properties": input_schema.get("properties", {}),
            "required": input_schema.get("required", []),
        }

    def is_mutating(self, params) -> bool:
        return True

    kind = ToolKind.MCP

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        try:
            result = await self._client.call_tool(
                self._tool_info.name,
                invocation.params,
            )
            output = result.get("output", "")
            secrets = list(self._client.config.headers.values()) + list(
                self._client.config.env.values()
            )
            for secret in secrets:
                candidates = [secret, secret.rsplit(" ", 1)[-1]]
                for candidate in candidates:
                    if len(candidate) >= 8:
                        output = output.replace(candidate, "[REDACTED]")
            is_error = result.get("is_error", False)

            if is_error:
                return ToolResult.error_result(output)

            return ToolResult.success_result(output)
        except Exception as exc:
            return ToolResult.error_result(
                f"MCP tool failed ({type(exc).__name__})."
            )
