"""Tests for credential management."""

import json
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient

from ambos_backend import credential_manager
from ambos_backend import settings_routes
from ambos_backend.credential_manager import ProviderStore


def _client(tmp_path, monkeypatch):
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
    store = ProviderStore(str(tmp_path / "settings.db"))
    monkeypatch.setattr(settings_routes, "get_provider_store", lambda: store)
    app = FastAPI()
    app.include_router(settings_routes.router)
    return TestClient(app), store


def test_provider_secret_is_stored_outside_sqlite_and_not_returned(
    tmp_path, monkeypatch
):
    client, store = _client(tmp_path, monkeypatch)
    secret = "provider-secret-not-for-database"
    response = client.post(
        "/api/v1/settings/providers",
        json={
            "name": "Test provider",
            "provider_type": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model_name": "test-model",
            "api_key": secret,
            "is_default": True,
        },
    )

    assert response.status_code == 201
    assert secret not in response.text
    provider_id = response.json()["provider"]["provider_id"]
    assert response.json()["provider"]["has_api_key"] is True
    assert store.get_runtime_provider(provider_id)["api_key"] == secret

    with sqlite3.connect(store.db_path) as connection:
        database_dump = json.dumps(connection.execute(
            "SELECT * FROM provider_configs"
        ).fetchall())
    assert secret not in database_dump