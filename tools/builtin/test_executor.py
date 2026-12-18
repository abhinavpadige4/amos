import asyncio
import time
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field

from tools.base import (
    Tool, ToolConfirmation, ToolInvocation, ToolKind, ToolResult,
    PermissionLevel,
)
from utils.paths import resolve_path


class TestExecutorParams(BaseModel):
    command: str | None = Field(
        None, description="Test command to run (auto-detected if not specified)"
    )
    path: str = Field(
        ".", description="Project directory (default: current directory)"
    )
    timeout: int = Field(
        300, ge=10, le=600, description="Timeout in seconds (default: 300)"
    )


class TestExecutorTool(Tool):
    name = "test_execute"
    description = (
        "Run project tests using auto-detected or specified test commands. "
        "Supports: pytest, unittest, npm test, npm run build, Maven, Gradle. "
        "Detects the test framework from project configuration."
    )
    kind = ToolKind.SHELL
    permission_level = ToolKind.SHELL
    schema = TestExecutorParams

    # Test framework detection: command -> [framework_names]
    TEST_FRAMEWORK_COMMANDS = {
        "pytest": ["pytest"],
        "unittest": ["python -m unittest", "python -m unittest discover"],
        "npm_test": ["npm test"],
        "npm_build": ["npm run build"],
        "maven_test": ["mvn test"],
        "maven_verify": ["mvn verify"],
        "gradle_test": ["gradle test"],
        "gradle_check": ["gradle check"],
    }

    # Project type -> test commands
    PROJECT_TEST_COMMANDS = {
        "python": ["pytest", "python -m unittest discover"],
        "node": ["npm test"],
        "nextjs": ["npm test"],
        "react": ["npm test"],
        "spring_boot": ["mvn test", "gradle test"],
        "java": ["mvn test", "gradle test"],
        "cpp": ["make test", "ctest"],
        "c": ["make test"],
        "dotnet": ["dotnet test"],
    }

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = TestExecutorParams(**invocation.params)
        project_path = resolve_path(invocation.cwd, params.path)

        if not project_path.exists() or not project_path.is_dir():
            return ToolResult.error_result(
                f"Directory does not exist: {project_path}",
                metadata={"tool_name": "test_execute"},
            )

        # Determine the test command
        command = params.command
        if not command:
            command = self._detect_test_command(project_path)

        if not command:
            return ToolResult.error_result(
                "No test command specified and no test framework detected. "
                "Specify a command manually or ensure the project has a recognized test framework.",
                metadata={"tool_name": "test_execute", "path": str(project_path)},
            )

        # Run the test command
        start_time = time.time()
        try:
            if __import__("sys").platform == "win32":
                shell_cmd = ["cmd.exe", "/c", command]
            else:
                shell_cmd = ["/bin/bash", "-c", command]

            process = await asyncio.create_subprocess_exec(
                *shell_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=project_path,
            )

            try:
                stdout_data, stderr_data = await asyncio.wait_for(
                    process.communicate(),
                    timeout=params.timeout,
                )
            except asyncio.TimeoutError:
                if __import__("sys").platform != "win32":
                    os.killpg(os.getpgid(process.pid), 9)
                else:
                    process.kill()
                await process.wait()
                duration = time.time() - start_time
                return ToolResult.error_result(
                    f"Test command timed out after {params.timeout}s",
                    metadata={
                        "tool_name": "test_execute",
                        "command": command,
                        "duration": duration,
                        "timeout": True,
                    },
                    execution_time=duration,
                    tool_name="test_execute",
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

            return ToolResult(
                success=success,
                output=output,
                error=stderr if exit_code != 0 else None,
                exit_code=exit_code,
                metadata={
                    "tool_name": "test_execute",
                    "command": command,
                    "path": str(project_path),
                    "duration": duration,
                },
                execution_time=duration,
                tool_name="test_execute",
            )

        except Exception as e:
            duration = time.time() - start_time
            return ToolResult.error_result(
                f"Test execution failed: {str(e)}",
                metadata={
                    "tool_name": "test_execute",
                    "command": command,
                    "duration": duration,
                },
                execution_time=duration,
                tool_name="test_execute",
            )

    def _detect_test_command(self, project_path: Path) -> str | None:
        """Auto-detect the appropriate test command based on project files."""
        # Check for Python project
        if (project_path / "pyproject.toml").exists() or \
           (project_path / "setup.py").exists() or \
           (project_path / "requirements.txt").exists():
            # Check if pytest is available
            if self._command_available("pytest"):
                return "pytest"
            return "python -m unittest discover"

        # Check for Node.js project
        if (project_path / "package.json").exists():
            return "npm test"

        # Check for Java/Maven
        if (project_path / "pom.xml").exists():
            if self._command_available("mvn"):
                return "mvn test"

        # Check for Java/Gradle
        if (project_path / "build.gradle").exists() or \
           (project_path / "build.gradle.kts").exists():
            if self._command_available("gradle"):
                return "gradle test"

        # Check for .NET
        if any(f.suffix == ".csproj" for f in project_path.iterdir() if f.is_file()):
            if self._command_available("dotnet"):
                return "dotnet test"

        # Check for C/C++
        if (project_path / "CMakeLists.txt").exists() or \
           (project_path / "Makefile").exists():
            if self._command_available("make"):
                return "make test"

        return None

    @staticmethod
    def _command_available(cmd: str) -> bool:
        """Check if a command is available on the system."""
        import shutil

        base_cmd = cmd.split()[0]
        return shutil.which(base_cmd) is not None
