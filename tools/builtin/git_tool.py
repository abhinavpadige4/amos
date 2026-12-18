import asyncio
import os
import subprocess
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field

from tools.base import (
    Tool, ToolConfirmation, ToolInvocation, ToolKind, ToolResult,
    PermissionLevel,
)
from utils.paths import resolve_path


class GitParams(BaseModel):
    action: str = Field(
        ..., description="Git action: status, diff, branch, log, commit"
    )
    path: str = Field(
        ".", description="Repository path (relative to working directory or absolute)"
    )
    message: str | None = Field(
        None, description="Commit message (required for 'commit' action)"
    )
    branch: str | None = Field(
        None, description="Branch name (for 'branch' action: create or checkout)"
    )
    limit: int = Field(
        10, ge=1, le=100, description="Max log entries (for 'log' action)"
    )


class GitTool(Tool):
    name = "git"
    description = (
        "Git operations within the configured workspace. "
        "Supports: status, diff, branch, log, commit. "
        "All operations are scoped to the repository at the given path."
    )
    kind = ToolKind.SHELL
    permission_level = PermissionLevel.DANGEROUS
    schema = GitParams

    retryable = False

    def __init__(self, config) -> None:
        super().__init__(config)
        self._git_available = None

    def validate_params(self, params: dict[str, Any]) -> list[str]:
        errors = super().validate_params(params)
        if params.get("action") == "commit" and not params.get("message"):
            errors.append("Parameter 'message': required for commit action")
        return errors

    def _is_git_repo(self, repo_path: Path) -> bool:
        """Check if path is a git repository."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=repo_path,
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result.returncode == 0 and "true" in result.stdout.strip()
        except Exception:
            return False

    def _run_git(
        self, repo_path: Path, args: list[str], timeout: int = 60
    ) -> tuple[int, str, str]:
        """Run a git command and return (returncode, stdout, stderr)."""
        try:
            result = subprocess.run(
                ["git"] + args,
                cwd=repo_path,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={k: v for k, v in os.environ.items() if not k.upper().endswith(("_TOKEN", "_KEY", "_SECRET", "_PASSWORD"))},
            )
            return result.returncode, result.stdout, result.stderr
        except subprocess.TimeoutExpired:
            return -1, "", f"Command timed out after {timeout}s"
        except Exception as e:
            return -1, "", str(e)

    async def get_confirmation(
        self, invocation: ToolInvocation
    ) -> ToolConfirmation | None:
        params = GitParams(**invocation.params)
        path = resolve_path(invocation.cwd, params.path)

        if params.action == "commit":
            return ToolConfirmation(
                tool_name=self.name,
                params=invocation.params,
                description=f"Git commit: {params.message or '(no message)'}",
                command=params.message,
                is_dangerous=True,
                affected_paths=[path],
            )

        return ToolConfirmation(
            tool_name=self.name,
            params=invocation.params,
            description=f"Git {params.action}: {params.path}",
            is_dangerous=False,
        )

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = GitParams(**invocation.params)
        repo_path = resolve_path(invocation.cwd, params.path)

        if not repo_path.exists():
            return ToolResult.error_result(
                f"Path does not exist: {repo_path}",
                metadata={"tool_name": "git", "action": params.action},
            )

        if not self._is_git_repo(repo_path):
            return ToolResult.error_result(
                f"Not a git repository: {repo_path}",
                metadata={"tool_name": "git", "action": params.action},
            )

        action = params.action.lower()

        if action == "status":
            return await self._git_status(repo_path)
        elif action == "diff":
            return await self._git_diff(repo_path)
        elif action == "branch":
            return await self._git_branch(repo_path, params.branch)
        elif action == "log":
            return await self._git_log(repo_path, params.limit)
        elif action == "commit":
            return await self._git_commit(repo_path, params.message)
        else:
            return ToolResult.error_result(
                f"Unknown git action: {params.action}. "
                f"Supported: status, diff, branch, log, commit",
                metadata={"tool_name": "git", "action": params.action},
            )

    async def _git_status(self, repo_path: Path) -> ToolResult:
        code, stdout, stderr = self._run_git(repo_path, ["status", "--porcelain"])
        if code != 0:
            return ToolResult.error_result(
                f"git status failed: {stderr or stdout}",
                metadata={"tool_name": "git", "action": "status"},
            )

        changed_files = []
        for line in stdout.strip().splitlines():
            if not line.strip():
                continue
            status_code = line[:2].strip()
            file_path = line[3:] if len(line) > 3 else line
            changed_files.append({"status": status_code, "path": file_path})

        output = stdout.strip() or "No changes (working tree clean)"
        return ToolResult.success_result(
            output,
            metadata={
                "tool_name": "git",
                "action": "status",
                "changed_files": changed_files,
                "is_clean": len(changed_files) == 0,
            },
        )

    async def _git_diff(self, repo_path: Path) -> ToolResult:
        code, stdout, stderr = self._run_git(repo_path, ["diff"])
        if code != 0:
            return ToolResult.error_result(
                f"git diff failed: {stderr or stdout}",
                metadata={"tool_name": "git", "action": "diff"},
            )

        return ToolResult.success_result(
            stdout or "No unstaged changes",
            metadata={"tool_name": "git", "action": "diff"},
        )

    async def _git_branch(self, repo_path: Path, branch_name: str | None) -> ToolResult:
        if branch_name:
            # Create or switch to branch
            code, stdout, stderr = self._run_git(
                repo_path, ["checkout", "-B", branch_name]
            )
            if code != 0:
                return ToolResult.error_result(
                    f"git branch failed: {stderr or stdout}",
                    metadata={"tool_name": "git", "action": "branch", "branch": branch_name},
                )
            return ToolResult.success_result(
                f"Switched to/created branch: {branch_name}",
                metadata={"tool_name": "git", "action": "branch", "branch": branch_name},
            )
        else:
            # List branches
            code, stdout, stderr = self._run_git(repo_path, ["branch", "-a"])
            if code != 0:
                return ToolResult.error_result(
                    f"git branch failed: {stderr or stdout}",
                    metadata={"tool_name": "git", "action": "branch"},
                )

            branches = []
            current = None
            for line in stdout.strip().splitlines():
                line = line.strip()
                if line.startswith("*"):
                    current = line[1:].strip()
                    branches.append({"name": current, "current": True})
                else:
                    branches.append({"name": line, "current": False})

            return ToolResult.success_result(
                stdout or "No branches",
                metadata={
                    "tool_name": "git",
                    "action": "branch",
                    "branches": branches,
                    "current": current,
                },
            )

    async def _git_log(self, repo_path: Path, limit: int) -> ToolResult:
        code, stdout, stderr = self._run_git(
            repo_path, ["log", f"--max-count={limit}", "--oneline"]
        )
        if code != 0:
            return ToolResult.error_result(
                f"git log failed: {stderr or stdout}",
                metadata={"tool_name": "git", "action": "log"},
            )

        commits = []
        for line in stdout.strip().splitlines():
            if not line.strip():
                continue
            parts = line.split(" ", 1)
            commit_hash = parts[0] if len(parts) > 0 else ""
            message = parts[1] if len(parts) > 1 else ""
            commits.append({"hash": commit_hash, "message": message})

        return ToolResult.success_result(
            stdout or "No commits",
            metadata={
                "tool_name": "git",
                "action": "log",
                "commits": commits,
                "count": len(commits),
            },
        )

    async def _git_commit(self, repo_path: Path, message: str | None) -> ToolResult:
        if not message:
            return ToolResult.error_result(
                "Commit message is required",
                metadata={"tool_name": "git", "action": "commit"},
            )

        # Stage all changes first
        code, stdout, stderr = self._run_git(repo_path, ["add", "-A"])
        if code != 0:
            return ToolResult.error_result(
                f"git add failed: {stderr or stdout}",
                metadata={"tool_name": "git", "action": "commit"},
            )

        # Commit
        code, stdout, stderr = self._run_git(
            repo_path, ["commit", "-m", message]
        )
        if code != 0:
            # Nothing to commit is not an error
            if "nothing to commit" in (stdout + stderr).lower():
                return ToolResult.success_result(
                    "Nothing to commit (working tree clean)",
                    metadata={"tool_name": "git", "action": "commit"},
                )
            return ToolResult.error_result(
                f"git commit failed: {stderr or stdout}",
                metadata={"tool_name": "git", "action": "commit"},
            )

        return ToolResult.success_result(
            f"Committed: {message}\n{stdout.strip()}",
            metadata={
                "tool_name": "git",
                "action": "commit",
                "message": message,
            },
        )
