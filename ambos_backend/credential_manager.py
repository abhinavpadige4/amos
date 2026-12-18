"""Local provider settings with secrets kept in the operating-system keyring."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import keyring
from keyring.errors import KeyringError


class CredentialStoreUnavailable(RuntimeError):
    """Raised when no secure operating-system credential store is available."""


class ProviderStore:
    def __init__(self, db_path: str = "data/amos.db") -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _initialize(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS provider_configs (
                    provider_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    provider_type TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    api_version TEXT,
                    temperature REAL NOT NULL,
                    max_tokens INTEGER,
                    timeout_seconds INTEGER NOT NULL,
                    is_default INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            provider_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(provider_configs)")
            }
            if "api_version" not in provider_columns:
                connection.execute(
                    "ALTER TABLE provider_configs ADD COLUMN api_version TEXT"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS integration_configs (
                    integration_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    service TEXT NOT NULL,
                    base_url TEXT,
                    configuration_json TEXT NOT NULL DEFAULT '{}',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            integration_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(integration_configs)")
            }
            if "configuration_json" not in integration_columns:
                connection.execute(
                    "ALTER TABLE integration_configs ADD COLUMN configuration_json TEXT NOT NULL DEFAULT '{}'"
                )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS mcp_server_configs (
                    server_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    transport TEXT NOT NULL,
                    command TEXT,
                    args_json TEXT NOT NULL DEFAULT '[]',
                    url TEXT,
                    http_transport TEXT NOT NULL DEFAULT 'streamable_http',
                    credential_header TEXT NOT NULL DEFAULT 'Authorization',
                    credential_prefix TEXT NOT NULL DEFAULT 'Bearer ',
                    credential_env_name TEXT NOT NULL DEFAULT 'MCP_API_KEY',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    startup_timeout_sec REAL NOT NULL DEFAULT 10,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            mcp_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(mcp_server_configs)")
            }
            if "http_transport" not in mcp_columns:
                connection.execute(
                    "ALTER TABLE mcp_server_configs ADD COLUMN http_transport TEXT NOT NULL DEFAULT 'streamable_http'"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS application_settings (
                    settings_id INTEGER PRIMARY KEY CHECK (settings_id = 1),
                    settings_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def default_app_settings() -> dict[str, Any]:
        return {
            "execution": {
                "max_turns": 10,
                "retry_count": 3,
                "timeout_seconds": 90,
                "max_concurrent_tasks": 2,
            },
            "permissions": {
                "shell_policy": "yolo",
                "allow_integrations": True,
                "allow_mcp": True,
            },
            "storage": {"workspace_root": ""},
        }

    def get_app_settings(self) -> dict[str, Any]:
        defaults = self.default_app_settings()
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT settings_json FROM application_settings WHERE settings_id = 1"
            ).fetchone()
        if row is None:
            return defaults

        stored = json.loads(row[0])
        return {
            section: {**defaults[section], **stored.get(section, {})}
            for section in defaults
        }

    def save_app_settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO application_settings (settings_id, settings_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(settings_id) DO UPDATE SET
                    settings_json = excluded.settings_json,
                    updated_at = excluded.updated_at
                """,
                (
                    json.dumps(settings),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return self.get_app_settings()

    @staticmethod
    def _check_keyring() -> None:
        try:
            backend = keyring.get_keyring()
            if getattr(backend, "priority", 0) <= 0:
                raise CredentialStoreUnavailable(
                    "No operating-system credential store is available."
                )
        except KeyringError as exc:
            raise CredentialStoreUnavailable(
                "The operating-system credential store could not be opened."
            ) from exc

    @classmethod
    def _get_secret(cls, account: str) -> str | None:
        cls._check_keyring()
        try:
            return keyring.get_password("AMOS", account)
        except KeyringError as exc:
            raise CredentialStoreUnavailable(
                "The operating-system credential store could not be read."
            ) from exc

    @classmethod
    def _set_secret(cls, account: str, secret: str) -> None:
        cls._check_keyring()
        try:
            keyring.set_password("AMOS", account, secret)
        except KeyringError as exc:
            raise CredentialStoreUnavailable(
                "The operating-system credential store could not save the credential."
            ) from exc

    @classmethod
    def _delete_secret(cls, account: str) -> None:
        cls._check_keyring()
        try:
            if keyring.get_password("AMOS", account) is not None:
                keyring.delete_password("AMOS", account)
        except KeyringError as exc:
            raise CredentialStoreUnavailable(
                "The operating-system credential store could not delete the credential."
            ) from exc

    @staticmethod
    def _provider_account(provider_id: str) -> str:
        return f"provider:{provider_id}"

    @staticmethod
    def _integration_account(integration_id: str) -> str:
        return f"integration:{integration_id}"

    @staticmethod
    def _mcp_account(server_id: str) -> str:
        return f"mcp:{server_id}"

    def list_providers(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT * FROM provider_configs
                ORDER BY is_default DESC, created_at ASC, name COLLATE NOCASE
                """
            ).fetchall()

        providers = []
        for row in rows:
            provider = dict(row)
            provider["is_default"] = bool(provider["is_default"])
            provider["has_api_key"] = (
                self._get_secret(self._provider_account(provider["provider_id"]))
                is not None
            )
            providers.append(provider)
        return providers

    def get_provider(self, provider_id: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM provider_configs WHERE provider_id = ?",
                (provider_id,),
            ).fetchone()
        if row is None:
            return None
        provider = dict(row)
        provider["is_default"] = bool(provider["is_default"])
        provider["has_api_key"] = (
            self._get_secret(self._provider_account(provider_id)) is not None
        )
        return provider

    def get_runtime_provider(
        self, provider_id: str | None = None
    ) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            if provider_id:
                row = connection.execute(
                    "SELECT * FROM provider_configs WHERE provider_id = ?",
                    (provider_id,),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM provider_configs WHERE is_default = 1 LIMIT 1"
                ).fetchone()
        if row is None:
            return None

        provider = dict(row)
        provider["api_key"] = self._get_secret(
            self._provider_account(provider["provider_id"])
        )
        return provider

    def get_runtime_providers(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT provider_id FROM provider_configs
                ORDER BY is_default DESC, created_at ASC, name COLLATE NOCASE
                """
            ).fetchall()
        providers = []
        for row in rows:
            provider = self.get_runtime_provider(row["provider_id"])
            if provider is not None:
                providers.append(provider)
        return providers

    def create_provider(self, values: dict[str, Any]) -> dict[str, Any]:
        provider_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        api_key = values.pop("api_key", None)
        if api_key:
            self._set_secret(self._provider_account(provider_id), api_key)

        try:
            with sqlite3.connect(self.db_path) as connection:
                if values["is_default"]:
                    connection.execute("UPDATE provider_configs SET is_default = 0")
                connection.execute(
                    """
                    INSERT INTO provider_configs (
                        provider_id, name, provider_type, base_url, model_name, api_version,
                        temperature, max_tokens, timeout_seconds, is_default,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        provider_id,
                        values["name"],
                        values["provider_type"],
                        values["base_url"],
                        values["model_name"],
                        values.get("api_version"),
                        values["temperature"],
                        values["max_tokens"],
                        values["timeout_seconds"],
                        int(values["is_default"]),
                        now,
                        now,
                    ),
                )
        except sqlite3.Error:
            if api_key:
                self._delete_secret(self._provider_account(provider_id))
            raise

        provider = self.get_provider(provider_id)
        if provider is None:
            raise RuntimeError("Provider was saved but could not be loaded.")
        return provider

    def update_provider(
        self, provider_id: str, values: dict[str, Any]
    ) -> dict[str, Any] | None:
        existing = self.get_provider(provider_id)
        if existing is None:
            return None

        api_key = values.pop("api_key", None)
        account = self._provider_account(provider_id)
        previous_key = self._get_secret(account) if api_key else None
        if api_key:
            self._set_secret(account, api_key)

        try:
            with sqlite3.connect(self.db_path) as connection:
                if values["is_default"]:
                    connection.execute("UPDATE provider_configs SET is_default = 0")
                connection.execute(
                    """
                    UPDATE provider_configs
                    SET name = ?, provider_type = ?, base_url = ?, model_name = ?,
                        api_version = ?,
                        temperature = ?, max_tokens = ?, timeout_seconds = ?,
                        is_default = ?, updated_at = ?
                    WHERE provider_id = ?
                    """,
                    (
                        values["name"],
                        values["provider_type"],
                        values["base_url"],
                        values["model_name"],
                        values.get("api_version"),
                        values["temperature"],
                        values["max_tokens"],
                        values["timeout_seconds"],
                        int(values["is_default"]),
                        datetime.now(timezone.utc).isoformat(),
                        provider_id,
                    ),
                )
        except sqlite3.Error:
            if api_key:
                if previous_key is None:
                    self._delete_secret(account)
                else:
                    self._set_secret(account, previous_key)
            raise

        return self.get_provider(provider_id)

    def delete_provider(self, provider_id: str) -> bool:
        provider = self.get_provider(provider_id)
        if provider is None:
            return False
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "DELETE FROM provider_configs WHERE provider_id = ?",
                (provider_id,),
            )
        try:
            self._delete_secret(self._provider_account(provider_id))
        except CredentialStoreUnavailable:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT INTO provider_configs (
                        provider_id, name, provider_type, base_url, model_name,
                        api_version, temperature, max_tokens, timeout_seconds,
                        is_default, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        provider_id,
                        provider["name"],
                        provider["provider_type"],
                        provider["base_url"],
                        provider["model_name"],
                        provider["api_version"],
                        provider["temperature"],
                        provider["max_tokens"],
                        provider["timeout_seconds"],
                        int(provider["is_default"]),
                        provider["created_at"],
                        provider["updated_at"],
                    ),
                )
            raise
        return True

    def list_integrations(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM integration_configs ORDER BY name COLLATE NOCASE"
            ).fetchall()

        integrations = []
        for row in rows:
            integration = dict(row)
            integration["configuration"] = json.loads(
                integration.pop("configuration_json", "{}")
            )
            integration["has_credential"] = (
                self._get_secret(
                    self._integration_account(integration["integration_id"])
                )
                is not None
            )
            integrations.append(integration)
        return integrations

    def create_integration(self, values: dict[str, Any]) -> dict[str, Any]:
        integration_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        credential = values.pop("credential", None)
        if credential:
            self._set_secret(self._integration_account(integration_id), credential)

        try:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT INTO integration_configs (
                        integration_id, name, service, base_url,
                        configuration_json, notes,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        integration_id,
                        values["name"],
                        values["service"],
                        values.get("base_url"),
                        values.get("configuration_json", "{}"),
                        values.get("notes", ""),
                        now,
                        now,
                    ),
                )
        except sqlite3.Error:
            if credential:
                self._delete_secret(self._integration_account(integration_id))
            raise

        integration = self.get_integration(integration_id)
        if integration is None:
            raise RuntimeError("Integration was saved but could not be loaded.")
        return integration

    def get_integration(self, integration_id: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM integration_configs WHERE integration_id = ?",
                (integration_id,),
            ).fetchone()
        if row is None:
            return None
        integration = dict(row)
        integration["configuration"] = json.loads(
            integration.pop("configuration_json", "{}")
        )
        integration["has_credential"] = (
            self._get_secret(self._integration_account(integration_id)) is not None
        )
        return integration

    def update_integration(
        self, integration_id: str, values: dict[str, Any]
    ) -> dict[str, Any] | None:
        if self.get_integration(integration_id) is None:
            return None

        credential = values.pop("credential", None)
        account = self._integration_account(integration_id)
        previous_credential = self._get_secret(account) if credential else None
        if credential:
            self._set_secret(account, credential)

        try:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    """
                    UPDATE integration_configs
                    SET name = ?, service = ?, base_url = ?, configuration_json = ?,
                        notes = ?, updated_at = ?
                    WHERE integration_id = ?
                    """,
                    (
                        values["name"],
                        values["service"],
                        values.get("base_url"),
                        values.get("configuration_json", "{}"),
                        values.get("notes", ""),
                        datetime.now(timezone.utc).isoformat(),
                        integration_id,
                    ),
                )
        except sqlite3.Error:
            if credential:
                if previous_credential is None:
                    self._delete_secret(account)
                else:
                    self._set_secret(account, previous_credential)
            raise

        return self.get_integration(integration_id)

    def delete_integration(self, integration_id: str) -> bool:
        integration = self.get_integration(integration_id)
        if integration is None:
            return False
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "DELETE FROM integration_configs WHERE integration_id = ?",
                (integration_id,),
            )
        try:
            self._delete_secret(self._integration_account(integration_id))
        except CredentialStoreUnavailable:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT INTO integration_configs (
                        integration_id, name, service, base_url,
                        configuration_json, notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        integration_id,
                        integration["name"],
                        integration["service"],
                        integration["base_url"],
                        json.dumps(integration["configuration"]),
                        integration["notes"],
                        integration["created_at"],
                        integration["updated_at"],
                    ),
                )
            raise
        return True

    def list_runtime_integrations(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM integration_configs ORDER BY name COLLATE NOCASE"
            ).fetchall()
        integrations = []
        for row in rows:
            integration = dict(row)
            integration["configuration"] = json.loads(
                integration.pop("configuration_json", "{}")
            )
            integrations.append(integration)
        return integrations

    def get_runtime_integration(self, integration_id: str) -> dict[str, Any] | None:
        integration = self.get_integration(integration_id)
        if integration is None:
            return None
        integration["credential"] = self._get_secret(
            self._integration_account(integration_id)
        )
        return integration

    def list_mcp_servers(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM mcp_server_configs ORDER BY name COLLATE NOCASE"
            ).fetchall()
        servers = []
        for row in rows:
            server = dict(row)
            server["args"] = json.loads(server.pop("args_json"))
            server["enabled"] = bool(server["enabled"])
            server["has_credential"] = (
                self._get_secret(self._mcp_account(server["server_id"])) is not None
            )
            servers.append(server)
        return servers

    def get_runtime_mcp_servers(self) -> dict[str, dict[str, Any]]:
        servers: dict[str, dict[str, Any]] = {}
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM mcp_server_configs WHERE enabled = 1"
            ).fetchall()
        for row in rows:
            server = dict(row)
            server["args"] = json.loads(server.pop("args_json"))
            credential = self._get_secret(self._mcp_account(server["server_id"]))
            if server["transport"] == "http" and credential:
                server["headers"] = {
                    server.pop("credential_header"): (
                        f"{server.pop('credential_prefix')}{credential}"
                    )
                }
            elif server["transport"] == "stdio" and credential:
                server["env"] = {
                    server.pop("credential_env_name"): credential
                }
            servers[server["name"]] = server
        return servers

    def create_mcp_server(self, values: dict[str, Any]) -> dict[str, Any]:
        server_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        credential = values.pop("credential", None)
        if credential:
            self._set_secret(self._mcp_account(server_id), credential)
        try:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT INTO mcp_server_configs (
                        server_id, name, transport, command, args_json, url,
                        http_transport, credential_header, credential_prefix, credential_env_name,
                        enabled, startup_timeout_sec, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        server_id,
                        values["name"],
                        values["transport"],
                        values.get("command"),
                        json.dumps(values.get("args", [])),
                        values.get("url"),
                        values["http_transport"],
                        values["credential_header"],
                        values["credential_prefix"],
                        values["credential_env_name"],
                        int(values["enabled"]),
                        values["startup_timeout_sec"],
                        now,
                        now,
                    ),
                )
        except sqlite3.Error:
            if credential:
                self._delete_secret(self._mcp_account(server_id))
            raise
        server = self.get_mcp_server(server_id)
        if server is None:
            raise RuntimeError("MCP server was saved but could not be loaded.")
        return server

    def get_mcp_server(self, server_id: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM mcp_server_configs WHERE server_id = ?",
                (server_id,),
            ).fetchone()
        if row is None:
            return None
        server = dict(row)
        server["args"] = json.loads(server.pop("args_json"))
        server["enabled"] = bool(server["enabled"])
        server["has_credential"] = (
            self._get_secret(self._mcp_account(server_id)) is not None
        )
        return server

    def update_mcp_server(
        self, server_id: str, values: dict[str, Any]
    ) -> dict[str, Any] | None:
        if self.get_mcp_server(server_id) is None:
            return None
        credential = values.pop("credential", None)
        account = self._mcp_account(server_id)
        previous = self._get_secret(account) if credential else None
        if credential:
            self._set_secret(account, credential)
        try:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    """
                    UPDATE mcp_server_configs
                    SET name = ?, transport = ?, command = ?, args_json = ?, url = ?,
                        http_transport = ?, credential_header = ?, credential_prefix = ?,
                        credential_env_name = ?, enabled = ?, startup_timeout_sec = ?,
                        updated_at = ?
                    WHERE server_id = ?
                    """,
                    (
                        values["name"],
                        values["transport"],
                        values.get("command"),
                        json.dumps(values.get("args", [])),
                        values.get("url"),
                        values["http_transport"],
                        values["credential_header"],
                        values["credential_prefix"],
                        values["credential_env_name"],
                        int(values["enabled"]),
                        values["startup_timeout_sec"],
                        datetime.now(timezone.utc).isoformat(),
                        server_id,
                    ),
                )
        except sqlite3.Error:
            if credential:
                if previous is None:
                    self._delete_secret(account)
                else:
                    self._set_secret(account, previous)
            raise
        return self.get_mcp_server(server_id)

    def delete_mcp_server(self, server_id: str) -> bool:
        server = self.get_mcp_server(server_id)
        if server is None:
            return False
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "DELETE FROM mcp_server_configs WHERE server_id = ?",
                (server_id,),
            )
        try:
            self._delete_secret(self._mcp_account(server_id))
        except CredentialStoreUnavailable:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT INTO mcp_server_configs (
                        server_id, name, transport, command, args_json, url,
                        http_transport, credential_header, credential_prefix,
                        credential_env_name, enabled, startup_timeout_sec,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        server_id,
                        server["name"],
                        server["transport"],
                        server["command"],
                        json.dumps(server["args"]),
                        server["url"],
                        server["http_transport"],
                        server["credential_header"],
                        server["credential_prefix"],
                        server["credential_env_name"],
                        int(server["enabled"]),
                        server["startup_timeout_sec"],
                        server["created_at"],
                        server["updated_at"],
                    ),
                )
            raise
        return True


_provider_store: ProviderStore | None = None


def get_provider_store(db_path: str = "data/amos.db") -> ProviderStore:
    global _provider_store
    if _provider_store is None or _provider_store.db_path != db_path:
        _provider_store = ProviderStore(db_path)
    return _provider_store
