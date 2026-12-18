import asyncio
import hashlib
import re
from typing import Any
from pathlib import Path
from config.config import Config, MCPServerConfig
from tools.mcp.client import MCPClient, MCPServerStatus
from tools.mcp.mcp_tool import MCPTool
from tools.registry import ToolRegistry


def get_default_mcp_servers(cwd: Path | None = None) -> dict[str, MCPServerConfig]:
    if cwd is None:
        cwd = Path.cwd()
    
    return {
        "filesystem": MCPServerConfig(
            enabled=False,
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", str(cwd.parent), "./"],
            startup_timeout_sec=10,
            env={},
        ),
        "git": MCPServerConfig(
            enabled=False,
            command="npx",
            args=["-y", "@modelcontextprotocol/server-git"],
            startup_timeout_sec=10,
            env={},
        ),
    }


class MCPManager:
    def __init__(self, config: Config):
        self.config = config
        self._clients: dict[str, MCPClient] = {}
        self._initialized = False

    async def initialize(self) -> None:
        if self._initialized:
            return

        mcp_configs = self.config.mcp_servers

        if not mcp_configs:
            return

        for name, server_config in mcp_configs.items():
            if not server_config.enabled:
                continue

            self._clients[name] = MCPClient(
                name=name,
                config=server_config,
                cwd=self.config.cwd,
            )

        connection_tasks = [
            asyncio.wait_for(
                client.connect(),
                timeout=client.config.startup_timeout_sec,
            )
            for name, client in self._clients.items()
        ]

        await asyncio.gather(*connection_tasks, return_exceptions=True)

        self._initialized = True

    def register_tools(self, registry: ToolRegistry) -> int:
        count = 0

        for client in self._clients.values():
            if client.status != MCPServerStatus.CONNECTED:
                continue

            for tool_info in client.tools:
                server_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", client.name).strip("_")
                tool_slug = re.sub(
                    r"[^A-Za-z0-9_-]+", "_", tool_info.name
                ).strip("_")
                suffix = hashlib.sha1(
                    f"{client.name}:{tool_info.name}".encode("utf-8")
                ).hexdigest()[:6]
                mcp_tool = MCPTool(
                    tool_info=tool_info,
                    client=client,
                    config=self.config,
                    name=f"mcp_{server_slug[:16]}_{tool_slug[:32]}_{suffix}",
                )
                registry.register_mcp_tool(mcp_tool)
                count += 1

        return count

    async def shutdown(self) -> None:
        disconnection_tasks = [client.disconnect() for client in self._clients.values()]

        await asyncio.gather(*disconnection_tasks, return_exceptions=True)

        self._clients.clear()
        self._initialized = False

    def get_all_servers(self) -> list[dict[str, Any]]:
        servers = []
        for name, client in self._clients.items():
            server_info = {
                "name": name,
                "status": client.status.value,
                "tools": len(client.tools),
            }
            servers.append(server_info)

        return servers
