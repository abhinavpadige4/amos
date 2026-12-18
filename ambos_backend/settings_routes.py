"""Local settings APIs for LLM providers and integration credentials."""

from __future__ import annotations

import json
import logging
import re
from urllib.parse import urlsplit
from pathlib import Path
from typing import Literal
import sqlite3

import httpx
from fastapi import APIRouter, HTTPException, status
from openai import APIError
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

from ambos_backend.credential_manager import (
    CredentialStoreUnavailable,
    get_provider_store,
)
from config.config import Config, MCPServerConfig, ModelConfig

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/settings", tags=["settings"])

PROVIDER_CATALOG = [
    {
        "id": "openai",
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4.1-mini",
        "requires_api_key": True,
        "protocol": "openai-compatible",
    },
    {
        "id": "anthropic",
        "name": "Anthropic",
        "base_url": "https://api.anthropic.com",
        "default_model": "claude-sonnet-4-5",
        "requires_api_key": True,
        "protocol": "anthropic-messages",
    },
    {
        "id": "openrouter",
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openai/gpt-4.1-mini",
        "requires_api_key": True,
        "protocol": "openai-compatible",
    },
    {
        "id": "bedrock",
        "name": "Amazon Bedrock",
        "base_url": "https://bedrock-runtime.ap-southeast-2.amazonaws.com/openai/v1",
        "default_model": "openai.gpt-oss-120b-1:0",
        "requires_api_key": False,
        "protocol": "openai-compatible",
    },
    {
        "id": "groq",
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "requires_api_key": True,
        "protocol": "openai-compatible",
    },
    {
        "id": "nvidia-nim",
        "name": "NVIDIA NIM",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "default_model": "meta/llama-3.3-70b-instruct",
        "requires_api_key": True,
        "protocol": "openai-compatible",
    },
    {
        "id": "deepseek",
        "name": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "requires_api_key": True,
        "protocol": "openai-compatible",
    },
    {
        "id": "sensenova",
        "name": "SenseNova",
        "base_url": "https://api.sensenova.cn/compatible-mode/v2",
        "default_model": "SenseNova-V6-Pro",
        "requires_api_key": True,
        "protocol": "openai-compatible",
    },
    {
        "id": "ollama",
        "name": "Ollama",
        "base_url": "http://localhost:11434/v1",
        "default_model": "qwen3:8b",
        "requires_api_key": False,
        "protocol": "openai-compatible",
    },
    {
        "id": "openai-compatible",
        "name": "Custom OpenAI-compatible",
        "base_url": "",
        "default_model": "",
        "requires_api_key": True,
        "protocol": "openai-compatible",
    },
    ]

PROVIDER_TYPES = {provider["id"]: provider for provider in PROVIDER_CATALOG}


def _validate_http_url(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL must use http:// or https://.")
    if parsed.username or parsed.password:
        raise ValueError("Do not put credentials in the URL.")
    if parsed.query or parsed.fragment:
        raise ValueError("Put credentials in the credential field, not the URL.")
    return value.rstrip("/")


class ProviderInput(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    provider_type: str = Field(default="openai-compatible", min_length=1, max_length=40)
    base_url: str = Field(min_length=1, max_length=500)
    model_name: str = Field(min_length=1, max_length=160)
    api_key: SecretStr | None = None
    api_version: str | None = Field(default=None, max_length=80)
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=131072)
    timeout_seconds: int = Field(default=90, ge=5, le=600)
    is_default: bool = False

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        normalized = _validate_http_url(value)
        if normalized is None:
            raise ValueError("Base URL is required.")
        return normalized

    @field_validator("provider_type")
    @classmethod
    def validate_provider_type(cls, value: str) -> str:
        normalized = value.lower()
        if normalized not in PROVIDER_TYPES:
            raise ValueError("Select a supported provider type.")
        return normalized

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and any(char in value.get_secret_value() for char in "\r\n"):
            raise ValueError("API key cannot contain a newline.")
        return value

    def values(self) -> dict:
        values = self.model_dump(exclude={"api_key"})
        values["api_key"] = (
            self.api_key.get_secret_value() if self.api_key is not None else None
        )
        return values


class IntegrationInput(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    service: Literal[
        "github",
        "slack",
        "slack-webhook",
        "notion",
        "vercel",
        "google-calendar",
        "resend",
        "tavily",
        "custom",
    ]
    base_url: str | None = Field(default=None, max_length=500)
    notes: str = Field(default="", max_length=500)
    credential: SecretStr | None = None
    auth_header: str = Field(default="Authorization", min_length=1, max_length=80)
    auth_prefix: str = Field(default="Bearer ", max_length=80)
    service_options: dict[str, str] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        return _validate_http_url(value)

    @model_validator(mode="after")
    def validate_custom_endpoint(self) -> IntegrationInput:
        if self.service == "custom" and not self.base_url:
            raise ValueError("Custom APIs require a base URL.")
        allowed_options = {
            "notion": {"database_id"},
            "google-calendar": {"calendar_id"},
            "resend": {"from_email"},
        }.get(self.service, set())
        if set(self.service_options) - allowed_options:
            raise ValueError("Unsupported service-specific configuration field.")
        if any(
            len(value) > 320 or "\r" in value or "\n" in value
            for value in self.service_options.values()
        ):
            raise ValueError("Service-specific configuration is invalid.")
        if not re.fullmatch(r"[A-Za-z0-9-]+", self.auth_header):
            raise ValueError("Authentication header name is invalid.")
        if "\r" in self.auth_prefix or "\n" in self.auth_prefix:
            raise ValueError("Authentication prefix cannot contain a newline.")
        return self

    @field_validator("credential")
    @classmethod
    def validate_credential(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and any(char in value.get_secret_value() for char in "\r\n"):
            raise ValueError("Credential cannot contain a newline.")
        return value

    def values(self) -> dict:
        values = self.model_dump(exclude={"credential"})
        configuration = {
            "auth_header": values.pop("auth_header"),
            "auth_prefix": values.pop("auth_prefix"),
        }
        configuration["service_options"] = values.pop("service_options")
        values["configuration_json"] = json.dumps(configuration)
        values["credential"] = (
            self.credential.get_secret_value()
            if self.credential is not None
            else None
        )
        return values


class MCPServerInput(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    transport: Literal["stdio", "http"]
    http_transport: Literal["streamable_http", "sse"] = "streamable_http"
    command: str | None = Field(default=None, max_length=500)
    args: list[str] = Field(default_factory=list, max_length=40)
    url: str | None = Field(default=None, max_length=500)
    credential: SecretStr | None = None
    credential_header: str = Field(default="Authorization", min_length=1, max_length=80)
    credential_prefix: str = Field(default="Bearer ", max_length=80)
    credential_env_name: str = Field(default="MCP_API_KEY", min_length=1, max_length=80)
    enabled: bool = True
    startup_timeout_sec: float = Field(default=10, ge=1, le=120)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str | None) -> str | None:
        return _validate_http_url(value)

    @field_validator("credential_env_name")
    @classmethod
    def validate_env_name(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError("Use a valid environment variable name.")
        return value

    @field_validator("credential_header")
    @classmethod
    def validate_credential_header(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9-]+", value):
            raise ValueError("Credential header name is invalid.")
        return value

    @field_validator("credential_prefix", "credential")
    @classmethod
    def validate_header_credentials(cls, value):
        if isinstance(value, SecretStr):
            if any(char in value.get_secret_value() for char in "\r\n"):
                raise ValueError("Credential cannot contain a newline.")
        elif value is not None and ("\r" in value or "\n" in value):
            raise ValueError("Credential prefix cannot contain a newline.")
        return value

    @model_validator(mode="after")
    def validate_transport_config(self) -> MCPServerInput:
        if self.transport == "stdio":
            if not self.command or self.url:
                raise ValueError("stdio needs a command and cannot use a URL.")
        elif self.transport == "http":
            if not self.url or self.command:
                raise ValueError("HTTP needs a URL and cannot use a command.")
        else:
            raise ValueError("Transport must be stdio or http.")
        return self

    def values(self) -> dict:
        values = self.model_dump(exclude={"credential"})
        values["credential"] = (
            self.credential.get_secret_value() if self.credential is not None else None
        )
        return values


class ExecutionSettings(BaseModel):
    max_turns: int = Field(default=10, ge=1, le=100)
    retry_count: int = Field(default=3, ge=0, le=10)
    timeout_seconds: int = Field(default=90, ge=5, le=600)
    max_concurrent_tasks: int = Field(default=2, ge=1, le=8)


class PermissionsSettings(BaseModel):
    shell_policy: Literal["yolo", "never"] = "yolo"
    allow_integrations: bool = True
    allow_mcp: bool = True


class StorageSettings(BaseModel):
    workspace_root: str = Field(default="", max_length=1000)

    @field_validator("workspace_root")
    @classmethod
    def validate_workspace_root(cls, value: str) -> str:
        value = value.strip()
        if not value:
            return ""
        if "\0" in value:
            raise ValueError("Workspace path is invalid.")
        path = Path(value).expanduser()
        if path.exists() and not path.is_dir():
            raise ValueError("Workspace root must be a directory.")
        return str(path.resolve())


class ApplicationSettings(BaseModel):
    execution: ExecutionSettings = Field(default_factory=ExecutionSettings)
    permissions: PermissionsSettings = Field(default_factory=PermissionsSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)


def _store():
    try:
        return get_provider_store()
    except CredentialStoreUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/provider-catalog")
async def provider_catalog():
    return {"providers": PROVIDER_CATALOG}


@router.get("/app")
async def get_application_settings():
    try:
        return _store().get_app_settings()
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.put("/app")
async def update_application_settings(request: ApplicationSettings):
    try:
        return _store().save_app_settings(request.model_dump())
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/providers")
async def list_providers():
    try:
        return {"providers": _store().list_providers()}
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/providers", status_code=status.HTTP_201_CREATED)
async def create_provider(request: ProviderInput):
    values = request.values()
    if PROVIDER_TYPES[values["provider_type"]]["requires_api_key"] and not values["api_key"]:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="An API key is required for this provider.",
        )
    try:
        provider = _store().create_provider(values)
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"provider": provider}


@router.put("/providers/{provider_id}")
async def update_provider(provider_id: str, request: ProviderInput):
    values = request.values()
    if PROVIDER_TYPES[values["provider_type"]]["requires_api_key"] and not values["api_key"]:
        existing = _store().get_provider(provider_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Provider not found.")
        if not existing["has_api_key"]:
            raise HTTPException(
                status_code=422,
                detail="An API key is required for this provider.",
            )
    try:
        provider = _store().update_provider(provider_id, values)
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if provider is None:
        raise HTTPException(status_code=404, detail="Provider not found.")
    return {"provider": provider}


@router.delete("/providers/{provider_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_provider(provider_id: str):
    try:
        deleted = _store().delete_provider(provider_id)
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Provider not found.")


@router.post("/providers/{provider_id}/test")
async def test_provider(provider_id: str):
    store = _store()
    try:
        provider = store.get_runtime_provider(provider_id)
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if provider is None:
        raise HTTPException(status_code=404, detail="Provider not found.")
    api_key = provider["api_key"] or "ollama"
    if not provider["api_key"] and provider["provider_type"].lower() != "ollama":
        raise HTTPException(status_code=422, detail="No API key has been saved.")
    from client.llm_client import LLMClient

    llm_client = LLMClient(
        Config(
            provider_override=provider["provider_type"],
            api_key_override=api_key,
            base_url_override=provider["base_url"],
            model_name_override=provider["model_name"],
            api_version_override=provider.get("api_version"),
            timeout_seconds=provider["timeout_seconds"],
            model=ModelConfig(
                name=provider["model_name"],
                temperature=0,
                max_tokens=1,
            ),
        )
    )
    try:
        async for event in llm_client.chat_completion(
            [{"role": "user", "content": "Reply with OK."}],
            stream=False,
        ):
            if event.error:
                return {"success": False, "message": event.error}
    except (APIError, httpx.HTTPError, ValueError) as exc:
        logger.warning("Provider connection test failed: %s", type(exc).__name__)
        return {
            "success": False,
            "message": "Provider connection failed. Check the URL, model, and API key.",
        }
    finally:
        await llm_client.close()
    return {"success": True, "message": "Connection succeeded."}


@router.get("/integrations")
async def list_integrations():
    try:
        return {"integrations": _store().list_integrations()}
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/integrations", status_code=status.HTTP_201_CREATED)
async def create_integration(request: IntegrationInput):
    values = request.values()
    if not values["credential"]:
        raise HTTPException(status_code=422, detail="A credential is required.")
    try:
        integration = _store().create_integration(values)
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"integration": integration}


@router.put("/integrations/{integration_id}")
async def update_integration(integration_id: str, request: IntegrationInput):
    values = request.values()
    try:
        if not values["credential"]:
            existing = _store().get_integration(integration_id)
            if existing is None:
                raise HTTPException(status_code=404, detail="Integration not found.")
            if not existing["has_credential"]:
                raise HTTPException(status_code=422, detail="A credential is required.")
        integration = _store().update_integration(integration_id, values)
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if integration is None:
        raise HTTPException(status_code=404, detail="Integration not found.")
    return {"integration": integration}


@router.delete(
    "/integrations/{integration_id}", status_code=status.HTTP_204_NO_CONTENT
)
async def delete_integration(integration_id: str):
    try:
        deleted = _store().delete_integration(integration_id)
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Integration not found.")


async def _test_integration_connection(
    service: str,
    base_url: str,
    credential: str,
    configuration: dict[str, Any],
) -> str:
    headers: dict[str, str]
    if service == "github":
        headers = {
            "Authorization": f"Bearer {credential}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        path, method, body = "/user", "GET", None
    elif service == "slack":
        headers = {"Authorization": f"Bearer {credential}"}
        path, method, body = "/auth.test", "POST", {}
    elif service == "notion":
        headers = {
            "Authorization": f"Bearer {credential}",
            "Notion-Version": "2022-06-28",
        }
        path, method, body = "/users/me", "GET", None
    elif service == "vercel":
        headers = {"Authorization": f"Bearer {credential}"}
        path, method, body = "/v2/user", "GET", None
    elif service == "tavily":
        headers = {"content-type": "application/json"}
        path, method, body = "/search", "POST", {
            "api_key": credential,
            "query": "AMOS API connection test",
            "max_results": 1,
        }
    elif service == "slack-webhook":
        return "Slack webhooks have no read-only test endpoint. Send a message from an agent task to verify it."
    elif service == "google-calendar":
        headers = {"Authorization": f"Bearer {credential}"}
        path, method, body = "/users/me/calendarList?maxResults=1", "GET", None
    elif service == "resend":
        headers = {"Authorization": f"Bearer {credential}"}
        path, method, body = "/domains", "GET", None
    else:
        auth_header = configuration.get("auth_header", "Authorization")
        auth_prefix = configuration.get("auth_prefix", "Bearer ")
        headers = {auth_header: f"{auth_prefix}{credential}"}
        path, method, body = "/", "GET", None

    try:
        async with httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=15,
            follow_redirects=False,
        ) as client:
            response = await client.request(method, path, json=body)
    except httpx.TimeoutException:
        return "Connection test timed out."
    except httpx.RequestError as exc:
        logger.warning("Integration connection test failed: %s", type(exc).__name__)
        return f"Could not connect ({type(exc).__name__})."
    if response.is_error:
        return f"Service returned HTTP {response.status_code}."
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if service == "slack" and payload.get("ok") is False:
        return f"Slack rejected the credential: {payload.get('error', 'unknown error')}."
    return "Connection succeeded."


@router.post("/integrations/{integration_id}/test")
async def test_integration(integration_id: str):
    store = _store()
    try:
        integration = store.get_runtime_integration(integration_id)
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if integration is None:
        raise HTTPException(status_code=404, detail="Integration not found.")
    credential = integration.get("credential")
    if not credential:
        raise HTTPException(status_code=422, detail="No credential has been saved.")
    base_url = (
        integration.get("base_url")
        or {
            "github": "https://api.github.com",
            "slack": "https://slack.com/api",
            "notion": "https://api.notion.com/v1",
            "vercel": "https://api.vercel.com",
            "tavily": "https://api.tavily.com",
            "google-calendar": "https://www.googleapis.com/calendar/v3",
            "resend": "https://api.resend.com",
            "slack-webhook": "https://hooks.slack.com",
        }.get(integration["service"])
    )
    if not base_url:
        raise HTTPException(status_code=422, detail="Configure a base URL first.")
    message = await _test_integration_connection(
        integration["service"],
        base_url,
        credential,
        integration.get("configuration") or {},
    )
    return {"success": message == "Connection succeeded.", "message": message}


@router.get("/mcp-servers")
async def list_mcp_servers():
    try:
        return {"servers": _store().list_mcp_servers()}
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/mcp-servers", status_code=status.HTTP_201_CREATED)
async def create_mcp_server(request: MCPServerInput):
    try:
        server = _store().create_mcp_server(request.values())
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="An MCP server with this name already exists.") from exc
    return {"server": server}


@router.put("/mcp-servers/{server_id}")
async def update_mcp_server(server_id: str, request: MCPServerInput):
    try:
        server = _store().update_mcp_server(server_id, request.values())
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="An MCP server with this name already exists.") from exc
    if server is None:
        raise HTTPException(status_code=404, detail="MCP server not found.")
    return {"server": server}


@router.delete("/mcp-servers/{server_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_mcp_server(server_id: str):
    try:
        deleted = _store().delete_mcp_server(server_id)
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="MCP server not found.")


@router.post("/mcp-servers/{server_id}/test")
async def test_mcp_server(server_id: str):
    store = _store()
    try:
        server = store.get_mcp_server(server_id)
        runtime = store.get_runtime_mcp_servers()
    except CredentialStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if server is None:
        raise HTTPException(status_code=404, detail="MCP server not found.")
    server_values = runtime.get(server["name"])
    if server_values is None:
        raise HTTPException(status_code=422, detail="Enable this MCP server before testing.")
    config_values = {
        key: value
        for key, value in server_values.items()
        if key
        in {
            "enabled",
            "startup_timeout_sec",
            "headers",
            "http_transport",
            "command",
            "args",
            "env",
            "url",
        }
    }
    from tools.mcp.mcp_manager import MCPManager

    manager = MCPManager(
        Config(
            cwd=Path.cwd(),
            mcp_servers={
                server["name"]: MCPServerConfig(**config_values),
            },
        )
    )
    try:
        await manager.initialize()
        status_value = manager.get_all_servers()[0]["status"]
        return {
            "success": status_value == "connected",
            "status": status_value,
            "tools": manager.get_all_servers()[0]["tools"],
            "message": (
                "MCP server connected."
                if status_value == "connected"
                else "MCP server could not connect. Check its URL, command, and credential."
            ),
        }
    finally:
        await manager.shutdown()
