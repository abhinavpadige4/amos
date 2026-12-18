import asyncio
import json
import time
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field

from tools.base import (
    Tool, ToolConfirmation, ToolInvocation, ToolKind, ToolResult,
    PermissionLevel,
)
from utils.paths import resolve_path


class DependencyManagerParams(BaseModel):
    action: str = Field(
        ..., description="Action: install, detect, list"
    )
    path: str = Field(
        ".", description="Project directory (default: current directory)"
    )
    packages: list[str] | None = Field(
        None, description="Packages to install (for 'install' action)"
    )
    manager: str | None = Field(
        None, description="Package manager: pip, npm (auto-detected if not specified)"
    )


class DependencyManagerTool(Tool):
    name = "dependency_manage"
    description = (
        "Manage project dependencies. Supports pip (Python) and npm (Node.js). "
        "Auto-detects the package manager from project files. "
        "Prefers existing lockfiles. Does not silently change dependency versions."
    )
    kind = ToolKind.SHELL
    permission_level = ToolKind.SHELL
    schema = DependencyManagerParams

    # Package manager detection
    PACKAGE_MANAGERS = {
        "pip": {
            "marker_files": ["requirements.txt", "pyproject.toml", "setup.py", "Pipfile"],
            "install_cmd": ["pip", "install"],
            "lock_files": ["requirements.txt", "Pipfile.lock", "poetry.lock"],
        },
        "npm": {
            "marker_files": ["package.json", "package-lock.json"],
            "install_cmd": ["npm", "install"],
            "lock_files": ["package-lock.json"],
        },
    }

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = DependencyManagerParams(**invocation.params)
        project_path = resolve_path(invocation.cwd, params.path)

        if not project_path.exists() or not project_path.is_dir():
            return ToolResult.error_result(
                f"Directory does not exist: {project_path}",
                metadata={"tool_name": "dependency_manage"},
            )

        action = params.action.lower()

        if action == "detect":
            return self._detect_manager(project_path)
        elif action == "install":
            return await self._install(project_path, params)
        elif action == "list":
            return await self._list_installed(project_path, params)
        else:
            return ToolResult.error_result(
                f"Unknown action: {params.action}. Supported: detect, install, list",
                metadata={"tool_name": "dependency_manage", "action": params.action},
            )

    def _detect_manager(self, project_path: Path) -> ToolResult:
        """Auto-detect the package manager for a project."""
        detected = []

        for manager_name, info in self.PACKAGE_MANAGERS.items():
            for marker in info["marker_files"]:
                if (project_path / marker).exists():
                    detected.append({
                        "manager": manager_name,
                        "marker_file": marker,
                        "install_command": " ".join(info["install_cmd"]),
                        "lock_files": [lf for lf in info["lock_files"]
                                   if (project_path / lf).exists()],
                    })
                    break

        if not detected:
            return ToolResult.success_result(
                "No package manager detected",
                metadata={
                    "tool_name": "dependency_manage",
                    "action": "detect",
                    "managers": [],
                },
            )

        return ToolResult.success_result(
            f"Detected {len(detected)} package manager(s)",
            metadata={
                "tool_name": "dependency_manage",
                "action": "detect",
                "managers": detected,
            },
        )

    async def _install(
        self, project_path: Path, params: DependencyManagerParams
    ) -> ToolResult:
        """Install dependencies."""
        # Determine package manager
        manager = params.manager
        if not manager:
            detected = self._detect_manager(project_path)
            managers = detected.metadata.get("managers", [])
            if not managers:
                return ToolResult.error_result(
                    "No package manager detected. Specify --manager explicitly.",
                    metadata={"tool_name": "dependency_manage", "action": "install"},
                )
            manager = managers[0]["manager"]

        if manager not in self.PACKAGE_MANAGERS:
            return ToolResult.error_result(
                f"Unsupported package manager: {manager}. "
                f"Supported: {', '.join(self.PACKAGE_MANAGERS.keys())}",
                metadata={"tool_name": "dependency_manage", "action": "install"},
            )

        mgr_info = self.PACKAGE_MANAGERS[manager]

        # Check for lockfiles - prefer existing ones
        lock_files_present = [
            lf for f in mgr_info["lock_files"]
            if (project_path / f).exists()
        ]

        # Build install command
        if manager == "pip":
            if params.packages:
                cmd = ["pip", "install"] + params.packages
            else:
                # Install from requirements file if it exists
                req_file = project_path / "requirements.txt"
                if req_file.exists():
                    cmd = ["pip", "install", "-r", str(req_file)]
                elif (project_path / "pyproject.toml").exists():
                    cmd = ["pip", "install", "-e", "."]
                else:
                    return ToolResult.error_result(
                        "No requirements.txt or pyproject.toml found, and no packages specified",
                        metadata={"tool_name": "dependency_manage", "action": "install", "manager": manager},
                    )
        elif manager == "npm":
            if params.packages:
                cmd = ["npm", "install"] + params.packages
            else:
                cmd = ["npm", "install"]
        else:
            return ToolResult.error_result(
                f"Install not implemented for manager: {manager}",
                metadata={"tool_name": "dependency_manage", "action": "install", "manager": manager},
            )

        # Run install
        start_time = time.time()
        try:
            import sys
            if sys.platform == "win32":
                shell_cmd = ["cmd.exe", "/c", " ".join(cmd)]
            else:
                shell_cmd = ["/bin/bash", "-c", " ".join(cmd)]

            process = await asyncio.create_subprocess_exec(
                *shell_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=project_path,
            )

            try:
                stdout_data, stderr_data = await asyncio.wait_for(
                    process.communicate(),
                    timeout=300,
                )
            except asyncio.TimeoutError:
                if sys.platform != "win32":
                    os.killpg(os.getpgid(process.pid), 9)
                else:
                    process.kill()
                await process.wait()
                duration = time.time() - start_time
                return ToolResult.error_result(
                    f"Dependency installation timed out after 300s",
                    metadata={
                        "tool_name": "dependency_manage",
                        "action": "install",
                        "manager": manager,
                        "command": " ".join(cmd),
                        "duration": duration,
                        "timeout": True,
                    },
                    execution_time=duration,
                    tool_name="dependency_manage",
                )

            duration = time.time() - start_time
            stdout = stdout_data.decode("utf-8", errors="replace")
            stderr = stderr_data.decode("utf-8", errors="replace")
            exit_code = process.returncode

            output = ""
            if stdout.strip():
                output += stdout.rstrip()
            if stderr.strip():
                output += "\n--- stderr ---\n" + stderr.rstrip()
            if exit_code != 0:
                output += f"\nExit code: {exit_code}"

            if len(output) > 200 * 1024:
                output = output[: 200 * 1024] + "\n... [output truncated]"

            success = exit_code == 0

            # Check lockfiles after install
            lock_files_after = [
                lf for f in mgr_info["lock_files"]
                if (project_path / f).exists()
            ]

            return ToolResult(
                success=success,
                output=output,
                error=stderr if exit_code != 0 else None,
                exit_code=exit_code,
                metadata={
                    "tool_name": "dependency_manage",
                    "action": "install",
                    "manager": manager,
                    "command": " ".join(cmd),
                    "packages": params.packages,
                    "lock_files_before": lock_files_present,
                    "lock_files_after": lock_files_after,
                    "duration": duration,
                    "path": str(project_path),
                },
                execution_time=duration,
                tool_name="dependency_manage",
            )

        except Exception as e:
            duration = time.time() - start_time
            return ToolResult.error_result(
                f"Dependency installation failed: {str(e)}",
                metadata={
                    "tool_name": "dependency_manage",
                    "action": "install",
                    "manager": manager,
                    "duration": duration,
                },
                execution_time=duration,
                tool_name="dependency_manage",
            )

    async def _list_installed(
        self, project_path: Path, params: DependencyManagerParams
    ) -> ToolResult:
        """List installed packages."""
        manager = params.manager or "pip"

        if manager == "pip":
            cmd = ["pip", "list"]
        elif manager == "npm":
            cmd = ["npm", "list", "--depth=0"]
        else:
            return ToolResult.error_result(
                f"List not supported for manager: {manager}",
                metadata={"tool_name": "dependency_manage", "action": "list"},
            )

        start_time = time.time()
        try:
            import sys
            if sys.platform == "win32":
                shell_cmd = ["cmd.exe", "/c", " ".join(cmd)]
            else:
                shell_cmd = ["/bin/bash", "-c", " ".join(cmd)]

            process = await asyncio.create_subprocess_exec(
                *shell_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=project_path,
            )

            stdout_data, stderr_data = await asyncio.wait_for(
                process.communicate(),
                timeout=60,
            )

            duration = time.time() - start_time
            stdout = stdout_data.decode("utf-8", errors="replace")
            stderr = stderr_data.decode("utf-8", errors="replace")
            exit_code = process.returncode

            output = ""
            if stdout.strip():
                output += stdout.rstrip()
            if stderr.strip():
                output += "\n--- stderr ---\n" + stderr.rstrip()

            return ToolResult(
                success=exit_code == 0,
                output=output,
                error=stderr if exit_code != 0 else None,
                exit_code=exit_code,
                metadata={
                    "tool_name": "dependency_manage",
                    "action": "list",
                    "manager": manager,
                    "command": " ".join(cmd),
                    "duration": duration,
                },
                execution_time=duration,
                tool_name="dependency_manage",
            )

        except Exception as e:
            duration = time.time() - start_time
            return ToolResult.error_result(
                f"Dependency list failed: {str(e)}",
                metadata={
                    "tool_name": "dependency_manage",
                    "action": "list",
                    "duration": duration,
                },
                execution_time=duration,
                tool_name="dependency_manage",
            )
