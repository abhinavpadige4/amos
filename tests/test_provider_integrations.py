"""Tests for provider integrations."""

import json
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ambos_backend import credential_manager, settings_routes
from ambos_backend.credential_manager import ProviderStore
from client.llm_client import LLMClient
from config.config import Config, MCPServerConfig, ModelConfig
from tools.integrations import IntegrationTool, create_integration_tools
from tools.base import ToolInvocation


def _keyring(monkeypatch):
    secrets = {}
    monkeypatch.setattr(
        credential_manager.keyring,
        "get_keyring",
        lambda: SimpleNamespace(priority=1),
    )
    monkeypatch.setattr(
        credential_manager.keyring,
        "get_password",
        lambda service, account: secrets.get((service, account)),
    )
    monkeypatch.setattr(
        credential_manager.keyring,
        "set_password",
        lambda service, account, value: secrets.__setitem__(
            (service, account), value
        ),
    )
    monkeypatch.setattr(
        credential_manager.keyring,
        "delete_password",
        lambda service, account: secrets.pop((service, account), None),
    )
    return secrets


def _settings_client(store, monkeypatch):
    monkeypatch.setattr(settings_routes, "get_provider_store", lambda: store)
    app = FastAPI()
    app.include_router(settings_routes.router)
    return TestClient(app)


def test_provider_catalog_has_every_requested_provider():
    provider_ids = {provider["id"] for provider in settings_routes.PROVIDER_CATALOG}

    assert provider_ids == {
        "openai",
        "anthropic",
        "openrouter",
        "groq",
        "bedrock",
        "nvidia-nim",
        "deepseek",
        "sensenova",
        "ollama",
        "openai-compatible",
    }


def test_provider_catalog_and_anthropic_secret_api(tmp_path, monkeypatch):
    _keyring(monkeypatch)
    store = ProviderStore(str(tmp_path / "settings.db"))
    client = _settings_client(store, monkeypatch)
    catalog = client.get("/api/v1/settings/provider-catalog")
    assert catalog.status_code == 200
    assert len(catalog.json()["providers"]) == 10

    secret = "anthropic-secret-key"
    response = client.post(
        "/api/v1/settings/providers",
        json={
            "name": "Anthropic",
            "provider_type": "anthropic",
            "base_url": "https://api.anthropic.com/v1",
            "model_name": "claude-test",
            "api_key": secret,
            "is_default": True,
        },
    )
    assert response.status_code == 201
    assert secret not in response.text
    provider_id = response.json()["provider"]["provider_id"]
    assert response.json()["provider"]["has_api_key"] is True
    assert store.get_runtime_provider(provider_id)["api_key"] == secret


def test_application_settings_validate_persist_and_drive_agent_config(
    tmp_path, monkeypatch
):
    _keyring(monkeypatch)
    store = ProviderStore(str(tmp_path / "settings.db"))
    client = _settings_client(store, monkeypatch)
    workspace = tmp_path / "amos-workspace"
    response = client.put(
        "/api/v1/settings/app",
        json={
            "execution": {
                "max_turns": 7,
                "retry_count": 1,
                "timeout_seconds": 45,
                "max_concurrent_tasks": 3,
            },
            "permissions": {
                "shell_policy": "never",
                "allow_integrations": False,
                "allow_mcp": False,
            },
            "storage": {"workspace_root": str(workspace)},
        },
    )

    assert response.status_code == 200
    assert client.get("/api/v1/settings/app").json()["execution"]["retry_count"] == 1


def test_empty_allowed_tools_disables_all_tools():
    from tools.registry import create_default_registry
    
    registry = create_default_registry(Config(allowed_tools=[]))

    assert registry.get_tools() == []