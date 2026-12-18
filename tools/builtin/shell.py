import asyncio
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from tools.base import (
    Tool, ToolConfirmation, ToolInvocation, ToolKind, ToolResult,
    PermissionLevel,
)
from pydantic import BaseModel, Field
import fnmatch

BLOCKED_COMMANDS = {
    "rm -rf /",
    "rm -rf ~",
    "rm -rf /*",
    "dd if=/dev/zero",
    "dd if=/dev/random",
    "mkfs",
    "fdisk",
    "parted",
    ":(){ :|:& };:",  # Fork bomb
    "chmod 777 /",
    "chmod -R 777",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
    "init 0",
    "init 6",
}


class ShellParams(BaseModel):
    command: str = Field(..., description="The shell command to execute")
    timeout: int = Field(
        120, ge=1, le=600, description="Timeout in seconds (default: 120)"
    )
    cwd: str | None = Field(None, description="Working directory for the command")
    background: bool = Field(
        False,
        description=(
            "Start a long-running server or watcher in the background and return "
            "its PID immediately. Use foreground mode for commands whose output "
            "must be captured."
        ),
    )


class ShellTool(Tool):
    name = "shell"
    kind = ToolKind.SHELL
    permission_level = PermissionLevel.DANGEROUS
    description = (
        "Execute a shell command. Use background=true for servers and other "
        "long-running processes so the task can continue; verify they are ready "
        "with a bounded health check. Use foreground mode for one-shot commands."
    )

    schema = ShellParams

    async def get_confirmation(
        self, invocation: ToolInvocation
    ) -> ToolConfirmation | None:
        params = ShellParams(**invocation.params)

        for blocked in BLOCKED_COMMANDS:
            if blocked in params.command:
                return ToolConfirmation(
                    tool_name=self.name,
                    params=invocation.params,
                    description=f"Execute (BLOCKED): {params.command}",
                    command=params.command,
                    is_dangerous=True,
                )

        return ToolConfirmation(
            tool_name=self.name,
            params=invocation.params,
            description=f"Execute: {params.command}",
            command=params.command,
            is_dangerous=False,
        )

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = ShellParams(**invocation.params)

        command = params.command.lower().strip()
        for blocked in BLOCKED_COMMANDS:
            if blocked in command:
                return ToolResult.error_result(
                    f"Command blocked for safety: {params.command}",
                    metadata={"blocked": True},
                )

        if params.cwd:
            cwd = Path(params.cwd)
            if not cwd.is_absolute():
                cwd = invocation.cwd / cwd
        else:
            cwd = invocation.cwd

        if not cwd.exists():
            return ToolResult.error_result(f"Working directory doesn't exist: {cwd}")

        env = self._build_environment()
        process_options = {
            "cwd": cwd,
            "env": env,
        }
        if sys.platform == "win32":
            if params.background:
                process_options["creationflags"] = (
                    subprocess.DETACHED_PROCESS
                    | subprocess.CREATE_NEW_PROCESS_GROUP
                )
        else:
            process_options["start_new_session"] = True

        if params.background:
            process_options["stdin"] = subprocess.DEVNULL
            process_options["stdout"] = subprocess.DEVNULL
            process_options["stderr"] = subprocess.STDOUT
            process = await self._create_command_process(
                params.command, **process_options
            )
            return await self._background_result(process)

        process_options["stdout"] = asyncio.subprocess.PIPE
        process_options["stderr"] = asyncio.subprocess.PIPE
        process = await self._create_command_process(
            params.command, **process_options
        )

        try:
            stdout_data, stderr_data = await asyncio.wait_for(
                process.communicate(),
                timeout=params.timeout,
            )
        except asyncio.TimeoutError:
            if sys.platform != "win32":
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            else:
                process.kill()
            await process.wait()
            return ToolResult.error_result(f"Command timed out after {params.timeout}s")

        stdout = stdout_data.decode("utf-8", errors="replace")
        stderr = stderr_data.decode("utf-8", errors="replace")
        exit_code = process.returncode

        output = ""
        if stdout.strip():
            output += stdout.rstrip()

        if stderr.strip():
            output += "\n--- stderr ---\n"
            output += stderr.rstrip()

        if exit_code != 0:
            output += f"\nExit code: {exit_code}"

        if len(output) > 100 * 1024:
            output = output[: 100 * 1024] + "\n... [output truncated]"

        return ToolResult(
            success=exit_code == 0,
            output=output,
            error=stderr if exit_code != 0 else None,
            exit_code=exit_code,
        )

    async def _create_command_process(self, command: str, **options):
        if sys.platform == "win32":
            return await asyncio.create_subprocess_shell(command, **options)
        return await asyncio.create_subprocess_exec(
            "/bin/bash", "-c", command, **options
        )

    async def _background_result(
        self, process: asyncio.subprocess.Process
    ) -> ToolResult:
        started = time.monotonic()
        waiter = asyncio.create_task(process.wait())
        _BACKGROUND_PROCESS_WAITS.add(waiter)
        waiter.add_done_callback(_BACKGROUND_PROCESS_WAITS.discard)

        await asyncio.sleep(0.25)
        metadata = {"background": True, "pid": process.pid}
        execution_time = time.monotonic() - started

        if process.returncode is not None:
            exit_code = await waiter
            if exit_code != 0:
                return ToolResult.error_result(
                    (
                        f"Background command exited during startup with code "
                        f"{exit_code}; output was discarded. Rerun it in "
                        "foreground mode to inspect the error."
                    ),
                    metadata=metadata,
                    exit_code=exit_code,
                    execution_time=execution_time,
                    tool_name=self.name,
                )
            return ToolResult.success_result(
                "Command completed before the background startup check.",
                metadata=metadata,
                exit_code=exit_code,
                execution_time=execution_time,
                tool_name=self.name,
            )

        return ToolResult.success_result(
            f"Started background process with PID {process.pid}.",
            metadata=metadata,
            execution_time=execution_time,
            tool_name=self.name,
        )

    def _build_environment(self) -> dict[str, str]:
        env = os.environ.copy()

        shell_environment = self.config.shell_environment

        if not shell_environment.ignore_default_excludes:
            for pattern in shell_environment.exclude_patterns:
                keys_to_remove = [
                    k for k in env.keys() if fnmatch.fnmatch(k.upper(), pattern.upper())
                ]

                for k in keys_to_remove:
                    del env[k]

        if shell_environment.set_vars:
            env.update(shell_environment.set_vars)

        return env


_BACKGROUND_PROCESS_WAITS: set[asyncio.Task[int]] = set()
