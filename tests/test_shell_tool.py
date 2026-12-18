"""Tests for shell tool."""

import asyncio
import sys
import time

import pytest

from config.config import Config
from tools.base import ToolInvocation
from tools.builtin.shell import ShellTool


@pytest.mark.asyncio
async def test_background_command_returns_while_process_is_running(tmp_path):
    tool = ShellTool(Config())
    schema = tool.to_openai_schema()
    marker = tmp_path / "completed.txt"
    command = (
        "ping -n 3 127.0.0.1 > nul && echo done > completed.txt"
        if sys.platform == "win32"
        else "sleep 1 && echo done > completed.txt"
    )
    started = time.monotonic()

    result = await tool.execute(
        ToolInvocation(
            params={"command": command, "background": True},
            cwd=tmp_path,
        )
    )

    assert "background" in schema["parameters"]["properties"]
    assert result.success
    assert result.metadata["background"] is True
    assert isinstance(result.metadata["pid"], int)
    assert time.monotonic() - started < 1.5
    assert not marker.exists()

    deadline = time.monotonic() + 3
    while not marker.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.05)

    assert marker.read_text().strip() == "done"


@pytest.mark.asyncio
async def test_foreground_command_still_returns_output(tmp_path):
    tool = ShellTool(Config())
    command = f'"{sys.executable}" -c "print(\'foreground complete\')"'

    result = await tool.execute(
        ToolInvocation(params={"command": command}, cwd=tmp_path)
    )

    assert result.success
    assert "foreground complete" in result.output