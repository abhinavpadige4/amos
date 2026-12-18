from __future__ import annotations
from enum import Enum
import os
from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator


class ModelConfig(BaseModel):
    name: str = "qwen3:8b"
    temperature: float = Field(default=1, ge=0.0, le=2.0)
    context_window: int = 131_072
    max_tokens: int | None = Field(default=None, ge=1)


class ShellEnvironmentPolicy(BaseModel):
    ignore_default_excludes: bool = False
    exclude_patterns: list[str] = Field(
        default_factory=lambda: ["*KEY*", "*TOKEN*", "*SECRET*"]
    )
    set_vars: dict[str, str] = Field(default_factory=dict)


class MCPServerConfig(BaseModel):
    enabled: bool = True
    startup_timeout_sec: float = 10
    headers: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)
    http_transport: Literal["streamable_http", "sse"] = "streamable_http"

    # stdio transport
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)
    cwd: Path | None = None

    # http/sse transport
    url: str | None = None

    @model_validator(mode="after")
    def validate_transport(self) -> MCPServerConfig:
        has_command = self.command is not None
        has_url = self.url is not None

        if not has_command and not has_url:
            raise ValueError(
                "MCP Server must have either 'command' (stdio) or 'url' (http/sse)"
            )

        if has_command and has_url:
            raise ValueError(
                "MCP Server cannot have both 'command' (stdio) and 'url' (http/sse)"
            )

        return self


class ApprovalPolicy(str, Enum):
    ON_REQUEST = "on-request"
    ON_FAILURE = "on-failure"
    AUTO = "auto"
    AUTO_EDIT = "auto-edut"
    NEVER = "never"
    YOLO = "yolo"


class ProviderType(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    SENSENOVA = "sensenova"
    BEDROCK = "bedrock"
    GROQ = "groq"
    OPENROUTER = "openrouter"
    DEEPSEEK = "deepseek"
    FIREWORKS = "fireworks"
    TOGETHER = "together"
    NVIDIA = "nvidia"
    CUSTOM = "openai-compatible"


class HookTrigger(str, Enum):
    BEFORE_AGENT = "before_agent"
    AFTER_AGENT = "after_agent"
    BEFORE_TOOL = "before_tool"
    AFTER_TOOL = "after_tool"
    ON_ERROR = "on_error"


class HookConfig(BaseModel):
    name: str
    trigger: HookTrigger
    command: str | None = None  # python3 tests.py
    script: str | None = None  # *.sh
    timeout_sec: float = 30
    enabled: bool = True

    @model_validator(mode="after")
    def validate_hook(self) -> HookConfig:
        if not self.command and not self.script:
            raise ValueError("Hook must either have 'command' or 'script'")
        return self


class Config(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    cwd: Path = Field(default_factory=Path.cwd)
    shell_environment: ShellEnvironmentPolicy = Field(
        default_factory=ShellEnvironmentPolicy
    )
    hooks_enabled: bool = False
    hooks: list[HookConfig] = Field(default_factory=list)
    approval: ApprovalPolicy = ApprovalPolicy.ON_REQUEST
    max_turns: int = 100
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)
    integration_ids: list[str] = Field(default_factory=list, exclude=True)
    fallback_providers: list[dict[str, Any]] = Field(
        default_factory=list, exclude=True, repr=False
    )

    allowed_tools: list[str] | None = Field(
        None,
        description="If set, only these tools will be available to the agent",
    )

    tool_allowlist: list[str] | None = Field(
        None,
        description="Alias for allowed_tools for multi-agent compatibility",
    )

    developer_instructions: str | None = None
    user_instructions: str | None = None

    debug: bool = False
    retry_count: int = Field(default=3, ge=0, le=10)
    provider_override: str | None = Field(default=None, exclude=True, repr=False)
    api_key_override: str | None = Field(default=None, exclude=True, repr=False)
    base_url_override: str | None = Field(default=None, exclude=True, repr=False)
    model_name_override: str | None = Field(default=None, exclude=True, repr=False)
    api_version_override: str | None = Field(default=None, exclude=True, repr=False)
    timeout_seconds: int = Field(default=90, ge=5, le=600)

    PROVIDER_DEFAULTS: dict[str, str] = {
        "ollama": "http://localhost:11434/v1",
        "anthropic": "https://api.anthropic.com/v1",
        "sensenova": "https://token.sensenova.ai/v1",
        "bedrock": "https://bedrock-runtime.ap-southeast-2.amazonaws.com/openai/v1",
        "groq": "https://api.groq.com/openai/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "deepseek": "https://api.deepseek.com/v1",
        "fireworks": "https://api.fireworks.ai",
        "together": "https://api.together.ai/v1",
        "nvidia": "https://api.nvcr.io/v1",
    }

    SENSENOVA_MODELS: dict[str, str] = {
        "flash-lite": "sensenova-v6-8-flash-lite",
        "pro": "sensenova-v6-8-pro",
        "max": "sensenova-v6-8-max",
    }

    @property
    def provider(self) -> str:
        return self.provider_override or os.environ.get("LLM_PROVIDER", "ollama")

    @property
    def api_key(self) -> str | None:
        if self.api_key_override is not None:
            return self.api_key_override
        provider = self.provider.lower()
        if provider == "ollama":
            return os.environ.get("API_KEY", "ollama")
        return os.environ.get("API_KEY")

    @property
    def base_url(self) -> str | None:
        if self.base_url_override is not None:
            return self.base_url_override
        provider = self.provider.lower()
        if provider == "ollama":
            return os.environ.get("OLLAMA_BASE_URL", self.PROVIDER_DEFAULTS.get("ollama", "http://localhost:11434/v1"))
        if provider in self.PROVIDER_DEFAULTS:
            return os.environ.get("BASE_URL", self.PROVIDER_DEFAULTS.get(provider))
        return os.environ.get("BASE_URL")

    @property
    def model_name(self) -> str:
        if self.model_name_override is not None:
            return self.model_name_override
        provider = self.provider.lower()
        if provider == "ollama":
            return os.environ.get("OLLAMA_MODEL", "qwen3:8b")
        env_model = os.environ.get("MODEL_NAME")
        if env_model:
            return env_model
        default_models = {
            "ollama": "qwen3:8b",
            "anthropic": "claude-3-5-sonnet-20241022",
            "sensenova": "sensenova-6.8-flash-lite",
            "bedrock": "openai.gpt-oss-120b-1:0",
            "groq": "openai/gpt-oss-120b",
            "openrouter": "qwen/qwen3-coder",
            "deepseek": "deepseek-chat",
            "fireworks": "firefunction-v1",
            "together": "Qwen/Qwen2.5-72B-Instruct",
            "nvidia": "gpt-oss-120b",
            "openai": "gpt-4o",
        }
        return default_models.get(provider, self.model.name)

    @property
    def api_version(self) -> str:
        if self.api_version_override is not None:
            return self.api_version_override
        return "2024-10-21"

    @model_name.setter
    def model_name(self, value: str) -> None:
        self.model.name = value

    @property
    def temperature(self) -> float:
        return self.model.temperature

    @temperature.setter
    def temperature(self, value: float) -> None:
        self.model.temperature = value

    def validate(self) -> list[str]:
        errors: list[str] = []

        provider = self.provider.lower()
        
        if provider == "bedrock":
            creds = self.api_key or os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
            if not creds:
                errors.append("No AWS credentials found for provider 'bedrock'. Set API_KEY, AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY, or AWS_BEARER_TOKEN_BEDROCK")
        elif provider not in ("ollama", "openai-compatible"):
            if not self.api_key:
                errors.append(f"No API key found for provider '{provider}'. Set API_KEY environment variable")
        
        if not self.cwd.exists():
            errors.append(f"Working directory does not exist: {self.cwd}")

        return errors

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
