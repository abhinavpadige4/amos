from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from typing import Any
from urllib.parse import quote

import httpx

from ambos_backend.credential_manager import (
    CredentialStoreUnavailable,
    get_provider_store,
)
from config.config import Config
from tools.base import PermissionLevel, Tool, ToolInvocation, ToolKind, ToolResult


SERVICE_URLS = {
    "github": "https://api.github.com",
    "slack": "https://slack.com/api",
    "notion": "https://api.notion.com/v1",
    "vercel": "https://api.vercel.com",
    "google-calendar": "https://www.googleapis.com/calendar/v3",
    "resend": "https://api.resend.com",
    "slack-webhook": "https://hooks.slack.com",
    "tavily": "https://api.tavily.com",
}

SERVICE_DESCRIPTIONS = {
    "github": "Read repositories and issues, create repositories or issues, or publish a Git workspace.",
    "slack": "Search messages, list channels, or send messages.",
    "notion": "Search and read Notion pages, or create a page in the configured database (or a provided parent page).",
    "vercel": "List projects and deployments, inspect deployments, or deploy a connected GitHub branch.",
    "google-calendar": "List calendar events or create calendar events.",
    "resend": "Send email using the configured Resend account.",
    "slack-webhook": "Send messages to the configured Slack webhook.",
    "tavily": "Search the web through the configured Tavily account.",
    "custom": "Call the configured custom API using its saved endpoint and credential.",
}

ACTION_FIELDS = {
    "github": {
        "list_repositories": [],
        "get_repository": ["owner", "repo"],
        "list_issues": ["owner", "repo"],
        "create_issue": ["owner", "repo", "title", "body"],
        "create_repository": ["name"],
        "push_workspace": ["owner", "repo", "commit_message"],
    },
    "slack": {
        "search_messages": ["query"],
        "list_channels": [],
        "send_message": ["channel", "text"],
    },
    "notion": {
        "search": ["query"],
        "get_page": ["page_id"],
        "create_page": ["title", "content"],
    },
    "vercel": {
        "list_projects": [],
        "list_deployments": [],
        "get_deployment": ["deployment_id"],
        "deploy_git_repository": ["owner", "repo", "branch"],
    },
    "google-calendar": {
        "list_events": [],
        "create_event": ["summary", "start", "end"],
    },
    "resend": {"send_email": ["to", "subject", "text"]},
    "slack-webhook": {"send_message": ["text"]},
    "tavily": {"search": ["query"]},
    "custom": {"request": ["method", "path"]},
}

READ_ONLY_ACTIONS = {
    "github": {"list_repositories", "get_repository", "list_issues"},
    "slack": {"search_messages", "list_channels"},
    "notion": {"search", "get_page"},
    "vercel": {"list_projects", "list_deployments", "get_deployment"},
    "google-calendar": {"list_events"},
    "tavily": {"search"},
    "custom": {"request"},
}

PARAMETERS: dict[str, dict[str, dict[str, Any]]] = {
    "github": {
        "owner": {"type": "string", "description": "Repository owner."},
        "repo": {"type": "string", "description": "Repository name."},
        "query": {"type": "string", "description": "Optional repository search query."},
        "state": {"type": "string", "enum": ["open", "closed", "all"]},
        "title": {"type": "string"},
        "body": {"type": "string"},
        "name": {"type": "string", "description": "New repository name."},
        "description": {"type": "string", "description": "Optional repository description."},
        "private": {"type": "boolean", "description": "Create a private repository; defaults to true."},
        "commit_message": {"type": "string", "description": "Commit message for publishing the workspace."},
        "branch": {"type": "string", "description": "Branch to publish to or deploy."},
    },
    "slack": {
        "query": {"type": "string", "description": "Slack message search query."},
        "channel": {"type": "string", "description": "Channel ID or name."},
        "text": {"type": "string", "description": "Message text to send."},
    },
    "notion": {
        "query": {"type": "string", "description": "Search query."},
        "page_id": {"type": "string", "description": "Notion page ID."},
        "parent_page_id": {"type": "string", "description": "Optional parent page ID; otherwise use the configured database."},
        "parent_database_id": {"type": "string", "description": "Optional database ID override."},
        "title": {"type": "string"},
        "content": {"type": "string"},
    },
    "vercel": {
        "deployment_id": {"type": "string", "description": "Deployment ID or URL."},
        "owner": {"type": "string", "description": "GitHub account or organization."},
        "repo": {"type": "string", "description": "GitHub repository name."},
        "project_id": {"type": "string", "description": "Optional existing Vercel project ID."},
        "branch": {"type": "string", "description": "GitHub branch to deploy."},
        "target": {"type": "string", "enum": ["preview", "production"], "description": "Optional deployment target; production publishes to the production environment."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
    },
    "google-calendar": {
        "time_min": {"type": "string", "description": "Optional RFC3339 start of event range."},
        "time_max": {"type": "string", "description": "Optional RFC3339 end of event range."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
        "summary": {"type": "string", "description": "Event title."},
        "description": {"type": "string", "description": "Optional event description."},
        "start": {"type": "string", "description": "RFC3339 event start datetime."},
        "end": {"type": "string", "description": "RFC3339 event end datetime."},
    },
    "resend": {
        "to": {"type": "string", "description": "Recipient email address."},
        "subject": {"type": "string"},
        "text": {"type": "string", "description": "Plain-text email body."},
    },
    "slack-webhook": {
        "text": {"type": "string", "description": "Message text to post to the configured Slack channel."},
    },
    "tavily": {
        "query": {"type": "string", "description": "Search query."},
        "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
    },
    "custom": {
        "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
        "path": {"type": "string", "description": "Relative path under the saved API base URL."},
        "query": {"type": "object", "additionalProperties": True},
        "body": {"type": "object", "additionalProperties": True},
    },
}


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if any(
                marker in str(key).lower()
                for marker in ("token", "secret", "password", "api_key", "authorization", "credential")
            ):
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _format_response(response: httpx.Response, credential: str) -> str:
    try:
        payload = _redact(response.json())
        text = json.dumps(payload, ensure_ascii=False)
    except ValueError:
        text = response.text
    if len(credential) >= 8:
        text = text.replace(credential, "[REDACTED]")
    return text[:12000]


class IntegrationTool(Tool):
    kind = ToolKind.NETWORK
    permission_level = PermissionLevel.DANGEROUS
    retryable = False

    def __init__(
        self,
        config: Config,
        integration_id: str,
        integration_name: str,
        service: str,
    ) -> None:
        super().__init__(config)
        slug = re.sub(r"[^a-z0-9]+", "_", integration_name.lower()).strip("_")
        self.integration_id = integration_id
        self.integration_name = integration_name
        self.service = service
        self.name = f"{service}_{slug[:24] or 'account'}_{integration_id[:6]}"
        self.description = (
            f"{SERVICE_DESCRIPTIONS[service]} Connected account: {integration_name}."
        )

    @property
    def schema(self) -> dict[str, Any]:
        properties: dict[str, Any] = {
            "action": {
                "type": "string",
                "enum": list(ACTION_FIELDS[self.service]),
                "description": "Operation to perform.",
            }
        }
        properties.update(PARAMETERS[self.service])
        return {
            "type": "object",
            "properties": properties,
            "required": ["action"],
            "additionalProperties": False,
        }

    def is_mutating(self, params: dict[str, Any]) -> bool:
        action = params.get("action")
        if self.service == "custom":
            return str(params.get("method", "GET")).upper() != "GET"
        return action not in READ_ONLY_ACTIONS[self.service]

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = invocation.params
        action = params.get("action")
        if action not in ACTION_FIELDS[self.service]:
            return ToolResult.error_result("Unsupported integration action.")
        missing = [
            field
            for field in ACTION_FIELDS[self.service][action]
            if params.get(field) is None or params.get(field) == ""
        ]
        if missing:
            return ToolResult.error_result(
                f"Missing required fields: {', '.join(missing)}."
            )

        try:
            integration = get_provider_store().get_runtime_integration(
                self.integration_id
            )
        except CredentialStoreUnavailable:
            return ToolResult.error_result(
                "The operating-system credential store is unavailable."
            )
        if integration is None:
            return ToolResult.error_result("This integration was removed.")
        credential = integration.get("credential")
        if not credential:
            return ToolResult.error_result(
                "No credential is saved for this integration."
            )

        base_url = (
            integration.get("base_url") or SERVICE_URLS.get(self.service) or ""
        ).rstrip("/")
        if not base_url:
            return ToolResult.error_result("Configure a base URL for this integration.")
        headers = self._headers(credential, integration)
        try:
            async with httpx.AsyncClient(
                base_url=base_url,
                headers=headers,
                timeout=30,
                follow_redirects=False,
            ) as client:
                response = await self._request(
                    client,
                    action,
                    params,
                    credential,
                    integration,
                    invocation.cwd,
                )
        except ValueError as exc:
            return ToolResult.error_result(str(exc))
        except httpx.TimeoutException:
            return ToolResult.error_result("The integration request timed out.")
        except httpx.RequestError as exc:
            return ToolResult.error_result(
                f"Could not connect to the integration ({type(exc).__name__})."
            )
        if response.is_error:
            return ToolResult.error_result(
                f"{self.service.title()} returned HTTP {response.status_code}."
            )
        output = _format_response(response, credential)
        if self.service == "slack":
            try:
                if response.json().get("ok") is False:
                    return ToolResult.error_result(
                        f"Slack rejected the operation: {response.json().get('error', 'unknown error')}."
                    )
            except ValueError:
                pass
        if self.service == "slack-webhook":
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            if response.text.strip().lower() != "ok" and payload.get("ok") is not True:
                return ToolResult.error_result(
                    f"Slack webhook returned HTTP {response.status_code} without confirming delivery."
                )
        return ToolResult.success_result(output)

    def _headers(
        self, credential: str, integration: dict[str, Any]
    ) -> dict[str, str]:
        if self.service == "github":
            return {
                "Authorization": f"Bearer {credential}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        if self.service == "slack":
            return {"Authorization": f"Bearer {credential}"}
        if self.service == "slack-webhook":
            return {}
        if self.service == "notion":
            return {
                "Authorization": f"Bearer {credential}",
                "Notion-Version": "2022-06-28",
            }
        if self.service == "vercel":
            return {"Authorization": f"Bearer {credential}"}
        if self.service == "tavily":
            return {"content-type": "application/json"}
        configuration = integration.get("configuration") or {}
        header_name = configuration.get("auth_header", "Authorization")
        prefix = configuration.get("auth_prefix", "Bearer ")
        return {header_name: f"{prefix}{credential}"}

    async def _request(
        self,
        client: httpx.AsyncClient,
        action: str,
        params: dict[str, Any],
        credential: str,
        integration: dict[str, Any],
        cwd,
    ) -> httpx.Response:
        if self.service == "github":
            if action == "list_repositories":
                return await client.get(
                    "/user/repos",
                    params={"sort": "updated", "per_page": min(params.get("limit", 20), 50)},
                )
            owner, repo = quote(params.get("owner", ""), safe=""), quote(params.get("repo", ""), safe="")
            if action == "get_repository":
                return await client.get(f"/repos/{owner}/{repo}")
            if action == "list_issues":
                return await client.get(
                    f"/repos/{owner}/{repo}/issues",
                    params={
                        "state": params.get("state", "open"),
                        "per_page": min(params.get("limit", 20), 50),
                    },
                )
            if action == "create_issue":
                return await client.post(
                    f"/repos/{owner}/{repo}/issues",
                    json={"title": params["title"], "body": params["body"]},
                )
            if action == "create_repository":
                repository_name = params["name"].strip()
                if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", repository_name):
                    raise ValueError("Repository name contains unsupported characters.")
                owner_name = params.get("owner")
                if owner_name:
                    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", owner_name):
                        raise ValueError("Repository owner contains unsupported characters.")
                    path = f"/orgs/{quote(owner_name, safe='')}/repos"
                else:
                    path = "/user/repos"
                body = {
                    "name": repository_name,
                    "private": params.get("private", True),
                }
                if params.get("description"):
                    body["description"] = params["description"]
                return await client.post(path, json=body)
            if action == "push_workspace":
                return await self._push_workspace(client, params, cwd)
        if self.service == "slack":
            if action == "search_messages":
                return await client.get(
                    "/search.messages",
                    params={"query": params["query"], "count": min(params.get("limit", 20), 50)},
                )
            if action == "list_channels":
                return await client.get(
                    "/conversations.list",
                    params={"limit": min(params.get("limit", 100), 200)},
                )
            return await client.post(
                "/chat.postMessage",
                json={"channel": params["channel"], "text": params["text"]},
            )
        if self.service == "notion":
            if action == "search":
                return await client.post("/search", json={"query": params["query"]})
            if action == "get_page":
                return await client.get(f"/pages/{quote(params['page_id'], safe='')}")
            configuration = integration.get("configuration") or {}
            service_options = configuration.get("service_options") or {}
            parent_page_id = params.get("parent_page_id")
            requested_database_id = params.get("parent_database_id")
            if parent_page_id and requested_database_id:
                raise ValueError(
                    "Provide either a Notion parent page ID or database ID, not both."
                )
            database_id = requested_database_id or (
                service_options.get("database_id") if not parent_page_id else None
            )
            if bool(database_id) == bool(parent_page_id):
                raise ValueError(
                    "Configure a Notion database ID or provide exactly one parent page ID."
                )
            blocks = []
            if params["content"]:
                blocks.append(
                    {
                        "object": "block",
                        "type": "paragraph",
                        "paragraph": {
                            "rich_text": [
                                {"type": "text", "text": {"content": params["content"]}}
                            ]
                        },
                    }
                )
            parent = {"database_id": database_id} if database_id else {"page_id": parent_page_id}
            title_property = "title"
            if database_id:
                database_response = await client.get(
                    f"/databases/{quote(database_id, safe='')}"
                )
                if database_response.is_error:
                    return database_response
                database = database_response.json()
                title_property = next(
                    (
                        name
                        for name, value in (database.get("properties") or {}).items()
                        if value.get("type") == "title"
                    ),
                    "",
                )
                if not title_property:
                    raise ValueError("The configured Notion database has no title property.")
            return await client.post(
                "/pages",
                json={
                    "parent": parent,
                    "properties": {
                        title_property: {
                            "title": [{"text": {"content": params["title"]}}]
                        }
                    },
                    "children": blocks,
                },
            )
        if self.service == "vercel":
            limit = min(params.get("limit", 20), 50)
            if action == "list_projects":
                return await client.get("/v9/projects", params={"limit": limit})
            if action == "list_deployments":
                query = {"limit": limit}
                if params.get("project_id"):
                    query["projectId"] = params["project_id"]
                return await client.get("/v6/deployments", params=query)
            if action == "deploy_git_repository":
                owner = params["owner"].strip()
                repo = params["repo"].strip()
                branch = params["branch"].strip()
                if not all(
                    re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value)
                    for value in (owner, repo)
                ):
                    raise ValueError("GitHub owner and repository names are invalid.")
                if not branch or len(branch) > 250 or "\r" in branch or "\n" in branch:
                    raise ValueError("Git branch name is invalid.")
                body: dict[str, Any] = {
                    "name": repo.lower(),
                    "gitSource": {
                        "type": "github",
                        "org": owner,
                        "repo": repo,
                        "ref": branch,
                    },
                }
                if params.get("project_id"):
                    body["project"] = params["project_id"]
                if params.get("target"):
                    body["target"] = params["target"]
                return await client.post(
                    "/v13/deployments?skipAutoDetectionConfirmation=1",
                    json=body,
                )
            deployment_id = quote(params["deployment_id"], safe="")
            return await client.get(f"/v13/deployments/{deployment_id}")
        if self.service == "google-calendar":
            service_options = (
                integration.get("configuration") or {}
            ).get("service_options") or {}
            calendar_id = quote(
                service_options.get("calendar_id", "primary"), safe=""
            )
            path = f"/calendars/{calendar_id}/events"
            if action == "list_events":
                query = {"maxResults": min(params.get("limit", 20), 100)}
                if params.get("time_min"):
                    query["timeMin"] = params["time_min"]
                if params.get("time_max"):
                    query["timeMax"] = params["time_max"]
                return await client.get(path, params=query)
            event: dict[str, Any] = {
                "summary": params["summary"],
                "start": {"dateTime": params["start"]},
                "end": {"dateTime": params["end"]},
            }
            if params.get("description"):
                event["description"] = params["description"]
            return await client.post(path, json=event)
        if self.service == "resend":
            service_options = (
                integration.get("configuration") or {}
            ).get("service_options") or {}
            from_email = service_options.get("from_email")
            if not from_email:
                raise ValueError("Configure a verified Resend sender email first.")
            return await client.post(
                "/emails",
                json={
                    "from": from_email,
                    "to": [params["to"]],
                    "subject": params["subject"],
                    "text": params["text"],
                },
            )
        if self.service == "slack-webhook":
            if not credential.startswith("https://hooks.slack.com/services/"):
                raise ValueError("The saved Slack webhook URL is invalid.")
            return await client.post(credential, json={"text": params["text"]})
        if self.service == "tavily":
            return await client.post(
                "/search",
                json={
                    "api_key": credential,
                    "query": params["query"],
                    "max_results": min(params.get("max_results", 5), 10),
                },
            )
        method = params["method"].upper()
        path = params["path"].lstrip("/")
        if "://" in path or path.startswith("//") or ".." in path.split("/"):
            raise ValueError("Custom API path must be relative to the configured endpoint.")
        return await client.request(
            method,
            path,
            params=params.get("query"),
            json=params.get("body") if method in {"POST", "PUT"} else None,
        )

    async def _push_workspace(
        self,
        client: httpx.AsyncClient,
        params: dict[str, Any],
        cwd,
    ) -> httpx.Response:
        owner = params["owner"].strip()
        repo = params["repo"].strip()
        if not all(
            re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value)
            for value in (owner, repo)
        ):
            raise ValueError("GitHub owner and repository names are invalid.")

        workspace = os.fspath(cwd)
        try:
            process = await asyncio.create_subprocess_exec(
                "git",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
                cwd=workspace,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise ValueError("Git must be installed to publish this workspace.") from exc
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=15)
        except asyncio.TimeoutError as exc:
            process.kill()
            await process.wait()
            raise ValueError("Timed out while reading the Git workspace.") from exc
        if process.returncode != 0:
            raise ValueError(
                "The workspace must be a Git repository. Initialize Git and ignore files that should not be published."
            )

        root = os.path.realpath(workspace)
        relative_paths = [
            os.fsdecode(path) for path in stdout.split(b"\0") if path
        ]
        if not relative_paths:
            raise ValueError("No non-ignored files were found in the Git workspace.")
        if len(relative_paths) > 500:
            raise ValueError("Workspace contains more than 500 files; publish a smaller selection.")

        secret_files = []
        file_data: list[tuple[str, bytes, int]] = []
        total_size = 0
        for relative_path in relative_paths:
            normalized = relative_path.replace("\\", "/")
            parts = normalized.split("/")
            basename = parts[-1].lower()
            is_sensitive_file = (
                basename.startswith(".env")
                or basename.endswith(
                    (".pem", ".key", ".p12", ".pfx", ".sqlite", ".sqlite3", ".db")
                )
                or basename
                in {
                    ".npmrc",
                    ".pypirc",
                    "credentials",
                    "credentials.json",
                    "client_secret.json",
                    "service-account.json",
                    "secrets.json",
                    "secrets.toml",
                    "id_rsa",
                    "id_ecdsa",
                    "id_ed25519",
                }
                or (".aws" in parts[:-1] and basename == "credentials")
            )
            if is_sensitive_file:
                secret_files.append(normalized)
                continue
            source_path = os.path.join(root, relative_path)
            if os.path.islink(source_path):
                raise ValueError(
                    f"Refusing to publish a symbolic link: {normalized}"
                )
            absolute_path = os.path.realpath(source_path)
            if os.path.commonpath([root, absolute_path]) != root:
                raise ValueError("A Git workspace path resolves outside the project.")
            if not os.path.exists(absolute_path):
                file_data.append((normalized, b"", 0))
                continue
            if not os.path.isfile(absolute_path):
                raise ValueError(
                    f"Refusing to publish non-regular workspace path: {normalized}"
                )
            size = os.path.getsize(absolute_path)
            if size > 5 * 1024 * 1024:
                raise ValueError(
                    f"File exceeds the 5 MB per-file publish limit: {normalized}"
                )
            total_size += size
            if total_size > 20 * 1024 * 1024:
                raise ValueError("Workspace exceeds the 20 MB publish limit.")
            with open(absolute_path, "rb") as file:
                content = file.read()
            mode = (
                0o100755
                if os.stat(absolute_path).st_mode & 0o111
                else 0o100644
            )
            file_data.append((normalized, content, mode))

        if secret_files:
            raise ValueError(
                "Refusing to publish likely secret files: "
                + ", ".join(secret_files[:10])
            )

        api_repo = f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}"
        repository_response = await client.get(api_repo)
        if repository_response.is_error:
            raise ValueError(
                f"GitHub could not read repository {owner}/{repo} (HTTP {repository_response.status_code})."
            )
        repository = repository_response.json()
        branch = params.get("branch") or repository.get("default_branch") or "main"
        if len(branch) > 250 or "\r" in branch or "\n" in branch:
            raise ValueError("Git branch name is invalid.")
        branch_ref = quote(branch, safe="")
        ref_response = await client.get(f"{api_repo}/git/ref/heads/{branch_ref}")
        if ref_response.status_code == 404:
            parent_sha = None
            base_tree = None
        elif ref_response.is_error:
            raise ValueError(
                f"GitHub could not read branch {branch} (HTTP {ref_response.status_code})."
            )
        else:
            parent_sha = ref_response.json()["object"]["sha"]
            commit_response = await client.get(
                f"{api_repo}/git/commits/{quote(parent_sha, safe='')}"
            )
            if commit_response.is_error:
                raise ValueError(
                    f"GitHub could not read the latest commit (HTTP {commit_response.status_code})."
                )
            base_tree = commit_response.json()["tree"]["sha"]

        entries = []
        for relative_path, content, mode in file_data:
            if mode == 0:
                if parent_sha:
                    entries.append(
                        {
                            "path": relative_path,
                            "mode": "100644",
                            "type": "blob",
                            "sha": None,
                        }
                    )
                continue
            blob_response = await client.post(
                f"{api_repo}/git/blobs",
                json={
                    "content": base64.b64encode(content).decode("ascii"),
                    "encoding": "base64",
                },
            )
            if blob_response.is_error:
                raise ValueError(
                    f"GitHub could not upload {relative_path} (HTTP {blob_response.status_code})."
                )
            entries.append(
                {
                    "path": relative_path,
                    "mode": "100755" if mode == 0o100755 else "100644",
                    "type": "blob",
                    "sha": blob_response.json()["sha"],
                }
            )
        tree_body: dict[str, Any] = {"tree": entries}
        if base_tree:
            tree_body["base_tree"] = base_tree
        tree_response = await client.post(f"{api_repo}/git/trees", json=tree_body)
        if tree_response.is_error:
            raise ValueError(
                f"GitHub could not create the commit tree (HTTP {tree_response.status_code})."
            )
        commit_body: dict[str, Any] = {
            "message": params["commit_message"],
            "tree": tree_response.json()["sha"],
        }
        if parent_sha:
            commit_body["parents"] = [parent_sha]
        commit_response = await client.post(
            f"{api_repo}/git/commits", json=commit_body
        )
        if commit_response.is_error:
            raise ValueError(
                f"GitHub could not create the commit (HTTP {commit_response.status_code})."
            )
        new_commit_sha = commit_response.json()["sha"]
        if parent_sha:
            return await client.patch(
                f"{api_repo}/git/refs/heads/{branch_ref}",
                json={"sha": new_commit_sha, "force": False},
            )
        return await client.post(
            f"{api_repo}/git/refs",
            json={"ref": f"refs/heads/{branch}", "sha": new_commit_sha},
        )


def create_integration_tools(config: Config) -> list[Tool]:
    if not config.integration_ids:
        return []
    available = {
        integration["integration_id"]: integration
        for integration in get_provider_store().list_integrations()
    }
    tools = []
    for integration_id in config.integration_ids:
        integration = available.get(integration_id)
        if (
            integration
            and integration["has_credential"]
            and integration["service"] in SERVICE_DESCRIPTIONS
        ):
            tools.append(
                IntegrationTool(
                    config,
                    integration["integration_id"],
                    integration["name"],
                    integration["service"],
                )
            )
    return tools
