import asyncio
import json
import logging
import os
import re
from typing import Any, AsyncGenerator
import httpx
from openai import (
    APIConnectionError,
    APIError,
    AsyncOpenAI,
    RateLimitError,
)

try:
    import boto3
    from botocore.exceptions import BotoCoreError, NoCredentialsError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False

from client.response import (
    StreamEventType,
    StreamEvent,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    parse_tool_call_arguments,
)
from config.config import Config

logger = logging.getLogger(__name__)

_RATE_LIMIT_WAIT_CAP = 120.0


def _parse_rate_limit_reset(raw: str | None) -> float | None:
    if not raw:
        return None
    raw = raw.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", raw)
    if not parts:
        return None
    total = 0.0
    for num, unit in parts:
        total += float(num) * {"ms": 0.001, "h": 3600.0, "m": 60.0, "s": 1.0}[unit]
    return total


def _rate_limit_wait(e: RateLimitError, attempt: int) -> float:
    # ponytail: capped wait — if a provider's hourly quota is exhausted, retries
    # still fail after bounded attempts instead of sleeping out the full window
    headers = getattr(getattr(e, "response", None), "headers", None)
    if headers:
        for key in (
            "retry-after",
            "x-ratelimit-reset-tokens",
            "x-ratelimit-reset-requests",
        ):
            parsed = _parse_rate_limit_reset(headers.get(key))
            if parsed is not None:
                return min(parsed + 1.0, _RATE_LIMIT_WAIT_CAP)
    return min(2**attempt, 30.0)


class BedrockClient:
    def __init__(self, config: Config) -> None:
        self.config = config
        self._client = None
        if BOTO3_AVAILABLE:
            region = os.environ.get('AWS_DEFAULT_REGION', 'us-east-1')
            bearer_token = os.environ.get('AWS_BEARER_TOKEN_BEDROCK')
            
            if bearer_token and bearer_token.startswith('ABS'):
                # Use bearer token auth
                from botocore import auth
                from botocore.endpoint import Endpoint
                
                # Create client with region
                self._client = boto3.client('bedrock-runtime', region_name=region)
                self._bearer_token = bearer_token
            else:
                self._client = boto3.client('bedrock-runtime', region_name=region)
                self._bearer_token = None
    
    def is_available(self) -> bool:
        return self._client is not None
    
    def get_bearer_token(self) -> str | None:
        return getattr(self, '_bearer_token', None)


class LLMClient:
    def __init__(self, config: Config) -> None:
        self._primary: AsyncOpenAI | None = None
        self._fallback_clients: list[AsyncOpenAI] = []
        self._bedrock_client: BedrockClient | None = None
        self.config = config
        self._max_retries = config.retry_count

    def _get_bedrock_client(self) -> BedrockClient:
        if self._bedrock_client is None:
            self._bedrock_client = BedrockClient(self.config)
        return self._bedrock_client

    @staticmethod
    def _create_provider_client(
        provider_type: str,
        api_key: str | None,
        base_url: str | None,
        api_version: str | None,
        timeout_seconds: int,
    ) -> AsyncOpenAI:
        provider_lower = provider_type.lower() if provider_type else ""
        
        if provider_lower == "anthropic":
            return AsyncOpenAI(
                api_key=api_key or "",
                base_url=base_url or "https://api.anthropic.com",
                timeout=timeout_seconds,
                max_retries=0,
            )
        
        if provider_lower == "sensenova":
            return AsyncOpenAI(
                api_key=api_key or "",
                base_url=base_url or "https://api.sensenova.com/v1",
                timeout=timeout_seconds,
                max_retries=0,
            )
        
        if provider_lower == "bedrock":
            region = os.environ.get('AWS_DEFAULT_REGION', 'us-east-1')
            bearer_token = os.environ.get('AWS_BEARER_TOKEN_BEDROCK') or api_key
            
            if BOTO3_AVAILABLE and (os.environ.get('AWS_ACCESS_KEY_ID') or os.environ.get('AWS_SECRET_ACCESS_KEY')):
                endpoint = f"https://bedrock.{region}.amazonaws.com"
                return AsyncOpenAI(
                    api_key=os.environ.get('AWS_ACCESS_KEY_ID', ''),
                    base_url=endpoint,
                    timeout=timeout_seconds,
                    max_retries=0,
                )
            
            if bearer_token and not bearer_token.startswith('AMSK'):
                endpoint = f"https://bedrock.{region}.amazonaws.com"
                return AsyncOpenAI(
                    api_key=bearer_token,
                    base_url=endpoint,
                    timeout=timeout_seconds,
                    max_retries=0,
                )
            
            logger.warning("Bedrock requires AWS credentials via AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or AWS_BEARER_TOKEN_BEDROCK environment variable.")
            return AsyncOpenAI(
                api_key=bearer_token or "",
                base_url=base_url or f"https://bedrock.{region}.amazonaws.com",
                timeout=timeout_seconds,
                max_retries=0,
            )
        
        if provider_lower == "groq":
            return AsyncOpenAI(
                api_key=api_key or "",
                base_url=base_url or "https://api.groq.com/openai/v1",
                timeout=timeout_seconds,
                max_retries=0,
            )
        
        if provider_lower == "openrouter":
            return AsyncOpenAI(
                api_key=api_key or "",
                base_url=base_url or "https://openrouter.ai/api/v1",
                timeout=timeout_seconds,
                max_retries=0,
            )
        
        if provider_lower in ("deepseek", "fireworks", "together"):
            return AsyncOpenAI(
                api_key=api_key or "",
                base_url=base_url,
                timeout=timeout_seconds,
                max_retries=0,
            )
        
        if provider_lower == "nvidia":
            return AsyncOpenAI(
                api_key=api_key or "",
                base_url=base_url or "https://api.nvcr.io/v1",
                timeout=timeout_seconds,
                max_retries=0,
            )
        
        return AsyncOpenAI(
            api_key=api_key or "",
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )

    def _get_primary(self) -> AsyncOpenAI:
        if self._primary is None:
            self._primary = self._create_provider_client(
                self.config.provider,
                self.config.api_key,
                self.config.base_url,
                self.config.api_version,
                self.config.timeout_seconds,
            )
        return self._primary

    def _get_fallbacks(self) -> list[tuple[dict[str, Any], AsyncOpenAI]]:
        providers = list(self.config.fallback_providers)
        if (
            not providers
            and self.config.provider == "ollama"
            and not self.config.provider_override
        ):
            api_key = os.environ.get("API_KEY", "")
            if api_key:
                providers.append(
                    {
                        "provider_type": os.environ.get("LLM_PROVIDER", "openai-compatible"),
                        "api_key": api_key,
                        "base_url": os.environ.get(
                            "BASE_URL", "https://openrouter.ai/api/v1"
                        ),
                        "model_name": os.environ.get("MODEL_NAME", self.config.model_name),
                        "api_version": None,
                        "timeout_seconds": self.config.timeout_seconds,
                        "temperature": self.config.temperature,
                        "max_tokens": self.config.model.max_tokens,
                    }
                )
        while len(self._fallback_clients) < len(providers):
            provider = providers[len(self._fallback_clients)]
            self._fallback_clients.append(
                self._create_provider_client(
                    provider["provider_type"],
                    provider.get("api_key"),
                    provider.get("base_url"),
                    provider.get("api_version"),
                    provider.get("timeout_seconds", self.config.timeout_seconds),
                )
            )
        return list(zip(providers, self._fallback_clients))

    def get_client(self) -> AsyncOpenAI:
        return self._get_primary()

    async def close(self) -> None:
        if self._primary:
            await self._primary.close()
            self._primary = None
        for client in self._fallback_clients:
            await client.close()
        self._fallback_clients.clear()

    def _build_tools(self, tools: list[dict[str, Any]]):
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get(
                        "parameters",
                        {
                            "type": "object",
                            "properties": {},
                        },
                    ),
                },
            }
            for tool in tools
        ]

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = True,
    ) -> AsyncGenerator[StreamEvent, None]:
        kwargs = {
            "model": self.config.model_name,
            "messages": messages,
            "stream": stream,
            "temperature": self.config.temperature,
        }
        if self.config.model.max_tokens is not None:
            kwargs["max_tokens"] = self.config.model.max_tokens

        if tools:
            kwargs["tools"] = self._build_tools(tools)
            kwargs["tool_choice"] = "auto"

        if self.config.provider.lower() == "anthropic":
            async for event in self._anthropic_completion(messages, tools, stream):
                yield event
            return

        candidates = [
            (
                self._get_primary(),
                {
                    **kwargs,
                    "model": self.config.model_name,
                    "temperature": self.config.temperature,
                },
                self.config.provider,
            )
        ]
        for fallback, client in self._get_fallbacks():
            fallback_kwargs = {
                **kwargs,
                "model": fallback["model_name"],
                "temperature": fallback.get("temperature", self.config.temperature),
            }
            if fallback.get("max_tokens") is None:
                fallback_kwargs.pop("max_tokens", None)
            else:
                fallback_kwargs["max_tokens"] = fallback["max_tokens"]
            candidates.append((client, fallback_kwargs, fallback["provider_type"]))

        failures: list[str] = []
        for client, provider_kwargs, provider_name in candidates:
            for attempt in range(self._max_retries + 1):
                emitted_events = False
                try:
                    if stream:
                        async for event in self._stream_response(client, provider_kwargs):
                            emitted_events = True
                            yield event
                    else:
                        event = await self._non_stream_response(client, provider_kwargs)
                        yield event
                    return
                except RateLimitError as e:
                    failures.append(f"{provider_name}: {type(e).__name__}")
                    if emitted_events:
                        yield StreamEvent(
                            type=StreamEventType.ERROR,
                            error="The provider failed after sending a partial response.",
                        )
                        return
                    if attempt < self._max_retries:
                        wait_time = _rate_limit_wait(e, attempt)
                        logger.info(
                            "Rate limited by %s, waiting %.1fs (attempt %s/%s)",
                            provider_name,
                            wait_time,
                            attempt + 1,
                            self._max_retries,
                        )
                        await asyncio.sleep(wait_time)
                        continue
                    break
                except APIConnectionError as e:
                    failures.append(f"{provider_name}: {type(e).__name__}")
                    if emitted_events:
                        yield StreamEvent(
                            type=StreamEventType.ERROR,
                            error="The provider connection failed after sending a partial response.",
                        )
                        return
                    break
                except APIError as e:
                    failures.append(f"{provider_name}: {type(e).__name__}")
                    if emitted_events:
                        yield StreamEvent(
                            type=StreamEventType.ERROR,
                            error="The provider failed after sending a partial response.",
                        )
                        return
                    break
        if failures:
            logger.warning("All configured LLM providers failed: %s", ", ".join(failures))
            yield StreamEvent(
                type=StreamEventType.ERROR,
                error="All configured LLM providers failed. Check provider URLs, models, keys, or availability.",
            )

    @staticmethod
    def _anthropic_messages(
        messages: list[dict[str, Any]],
    ) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        index = 0
        while index < len(messages):
            message = messages[index]
            role = message.get("role")
            content = message.get("content") or ""
            if role == "system":
                if content:
                    system_parts.append(str(content))
                index += 1
                continue
            if role == "tool":
                results = []
                while index < len(messages) and messages[index].get("role") == "tool":
                    tool_message = messages[index]
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_message.get("tool_call_id", ""),
                            "content": str(tool_message.get("content") or ""),
                        }
                    )
                    index += 1
                converted.append({"role": "user", "content": results})
                continue
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if content:
                    blocks.append({"type": "text", "text": str(content)})
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    arguments = parse_tool_call_arguments(
                        function.get("arguments") or ""
                    )
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call.get("id", ""),
                            "name": function.get("name", ""),
                            "input": arguments,
                        }
                    )
                converted.append({"role": "assistant", "content": blocks or " "})
            else:
                converted.append({"role": "user", "content": str(content)})
            index += 1
        return ("\n\n".join(system_parts) or None, converted)

    async def _anthropic_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        stream: bool,
    ) -> AsyncGenerator[StreamEvent, None]:
        system, provider_messages = self._anthropic_messages(messages)
        body: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": provider_messages,
            "max_tokens": self.config.model.max_tokens or 1024,
            "temperature": self.config.temperature,
            "stream": stream,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                }
                for tool in tools
            ]
        base_url = (self.config.base_url or "https://api.anthropic.com").rstrip("/")
        endpoint = (
            f"{base_url}/messages"
            if base_url.endswith("/v1")
            else f"{base_url}/v1/messages"
        )
        headers = {
            "x-api-key": self.config.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        timeout = httpx.Timeout(self.config.timeout_seconds)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                if stream:
                    async with client.stream(
                        "POST", endpoint, headers=headers, json=body
                    ) as response:
                        if response.is_error:
                            yield StreamEvent(
                                type=StreamEventType.ERROR,
                                error=f"Anthropic request failed (HTTP {response.status_code}).",
                            )
                            return
                        async for event in self._read_anthropic_stream(response):
                            yield event
                    return

                response = await client.post(endpoint, headers=headers, json=body)
                if response.is_error:
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        error=f"Anthropic request failed (HTTP {response.status_code}).",
                    )
                    return
                result = response.json()
        except httpx.TimeoutException:
            yield StreamEvent(
                type=StreamEventType.ERROR,
                error="Anthropic request timed out.",
            )
            return
        except httpx.RequestError as exc:
            logger.warning("Anthropic connection failed: %s", type(exc).__name__)
            yield StreamEvent(
                type=StreamEventType.ERROR,
                error="Could not connect to Anthropic.",
            )
            return

        text = "".join(
            block.get("text", "")
            for block in result.get("content", [])
            if block.get("type") == "text"
        )
        for block in result.get("content", []):
            if block.get("type") == "tool_use":
                yield StreamEvent(
                    type=StreamEventType.TOOL_CALL_COMPLETE,
                    tool_call=ToolCall(
                        call_id=block["id"],
                        name=block["name"],
                        arguments=block.get("input") or {},
                    ),
                )
        usage_data = result.get("usage") or {}
        input_tokens = usage_data.get("input_tokens", 0)
        output_tokens = usage_data.get("output_tokens", 0)
        yield StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            text_delta=TextDelta(text) if text else None,
            finish_reason=result.get("stop_reason"),
            usage=TokenUsage(
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )

    async def _read_anthropic_stream(
        self,
        response: httpx.Response,
    ) -> AsyncGenerator[StreamEvent, None]:
        calls: dict[int, dict[str, Any]] = {}
        input_tokens = 0
        output_tokens = 0
        finish_reason: str | None = None
        event_type = ""
        data_lines: list[str] = []
        async for line in response.aiter_lines():
            if line.startswith("event:"):
                event_type = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
            elif not line and data_lines:
                raw_data = "\n".join(data_lines)
                data_lines.clear()
                try:
                    payload = json.loads(raw_data)
                except json.JSONDecodeError:
                    event_type = ""
                    continue
                current_type = payload.get("type", event_type)
                if current_type == "message_start":
                    input_tokens = (
                        payload.get("message", {}).get("usage") or {}
                    ).get("input_tokens", 0)
                elif current_type == "content_block_start":
                    block = payload.get("content_block") or {}
                    if block.get("type") == "tool_use":
                        index = payload["index"]
                        calls[index] = {
                            "id": block["id"],
                            "name": block["name"],
                            "arguments": "",
                        }
                        yield StreamEvent(
                            type=StreamEventType.TOOL_CALL_START,
                            tool_call_delta=ToolCallDelta(
                                call_id=block["id"],
                                name=block["name"],
                            ),
                        )
                elif current_type == "content_block_delta":
                    delta = payload.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        yield StreamEvent(
                            type=StreamEventType.TEXT_DELTA,
                            text_delta=TextDelta(delta.get("text", "")),
                        )
                    elif delta.get("type") == "input_json_delta":
                        call = calls.get(payload["index"])
                        if call:
                            fragment = delta.get("partial_json", "")
                            call["arguments"] += fragment
                            yield StreamEvent(
                                type=StreamEventType.TOOL_CALL_DELTA,
                                tool_call_delta=ToolCallDelta(
                                    call_id=call["id"],
                                    name=call["name"],
                                    arguments_delta=fragment,
                                ),
                            )
                elif current_type == "message_delta":
                    output_tokens = (payload.get("usage") or {}).get(
                        "output_tokens", 0
                    )
                    finish_reason = (payload.get("delta") or {}).get("stop_reason")
                event_type = ""
        for call in calls.values():
            yield StreamEvent(
                type=StreamEventType.TOOL_CALL_COMPLETE,
                tool_call=ToolCall(
                    call_id=call["id"],
                    name=call["name"],
                    arguments=parse_tool_call_arguments(call["arguments"]),
                ),
            )
        yield StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            finish_reason=finish_reason,
            usage=TokenUsage(
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )

    async def _stream_response(
        self,
        client: AsyncOpenAI,
        kwargs: dict[str, Any],
    ) -> AsyncGenerator[StreamEvent, None]:
        response = await client.chat.completions.create(**kwargs)

        finish_reason: str | None = None
        usage: TokenUsage | None = None
        tool_calls: dict[int, dict[str, Any]] = {}

        logger.debug(
            "LLM stream started: model=%s provider=%s tools=%s",
            self.config.model_name,
            self.config.provider,
            bool(kwargs.get("tools")),
        )

        async for chunk in response:
            if hasattr(chunk, "usage") and chunk.usage:
                prompt_tokens_details = getattr(chunk.usage, "prompt_tokens_details", None) or {}
                usage = TokenUsage(
                    prompt_tokens=chunk.usage.prompt_tokens,
                    completion_tokens=chunk.usage.completion_tokens,
                    total_tokens=chunk.usage.total_tokens,
                    cached_tokens=getattr(prompt_tokens_details, "cached_tokens", 0) or 0,
                )

            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            if choice.finish_reason:
                finish_reason = choice.finish_reason

            if delta.content:
                yield StreamEvent(
                    type=StreamEventType.TEXT_DELTA,
                    text_delta=TextDelta(delta.content),
                )

            if delta.tool_calls:
                for tool_call_delta in delta.tool_calls:
                    idx = tool_call_delta.index

                    func = getattr(tool_call_delta, "function", None)
                    logger.debug(
                        "TOOL_CALL_DELTA chunk: idx=%s id=%r function.name=%r has_arguments=%s",
                        idx,
                        getattr(tool_call_delta, "id", None),
                        getattr(func, "name", None) if func else None,
                        bool(getattr(func, "arguments", None)) if func else False,
                    )

                    if idx not in tool_calls:
                        tool_calls[idx] = {
                            "id": tool_call_delta.id or "",
                            "name": "",
                            "arguments": "",
                        }

                        if func:
                            if func.name:
                                tool_calls[idx]["name"] = func.name
                                yield StreamEvent(
                                    type=StreamEventType.TOOL_CALL_START,
                                    tool_call_delta=ToolCallDelta(
                                        call_id=tool_calls[idx]["id"],
                                        name=tool_calls[idx]["name"],
                                    ),
                                )

                    if func and func.arguments:
                        tool_calls[idx]["arguments"] += func.arguments

                        yield StreamEvent(
                            type=StreamEventType.TOOL_CALL_DELTA,
                            tool_call_delta=ToolCallDelta(
                                call_id=tool_calls[idx]["id"],
                                name=tool_calls[idx]["name"],
                                arguments_delta=func.arguments,
                            ),
                        )

        for idx, tc in tool_calls.items():
            parsed_args = parse_tool_call_arguments(tc["arguments"])
            logger.debug(
                "TOOL_CALL_COMPLETE: idx=%s id=%r name=%r argument_keys=%s finish_reason=%s",
                idx,
                tc["id"],
                tc["name"],
                sorted(parsed_args.keys()),
                finish_reason,
            )
            yield StreamEvent(
                type=StreamEventType.TOOL_CALL_COMPLETE,
                tool_call=ToolCall(
                    call_id=tc["id"],
                    name=tc["name"],
                    arguments=parsed_args,
                ),
            )

        yield StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            finish_reason=finish_reason,
            usage=usage,
        )

    async def _non_stream_response(
        self,
        client: AsyncOpenAI,
        kwargs: dict[str, Any],
    ) -> StreamEvent:
        response = await client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        message = choice.message

        text_delta = None
        if message.content:
            text_delta = TextDelta(content=message.content)

        tool_calls: list[ToolCall] = []
        if message.tool_calls:
            for tc in message.tool_calls:
                tool_calls.append(
                    ToolCall(
                        call_id=tc.id,
                        name=tc.function.name,
                        arguments=parse_tool_call_arguments(tc.function.arguments),
                    )
                )

        usage = None
        if response.usage:
            prompt_tokens_details = getattr(response.usage, "prompt_tokens_details", None) or {}
            usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
                cached_tokens=getattr(prompt_tokens_details, "cached_tokens", 0) or 0,
            )

        return StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            text_delta=text_delta,
            finish_reason=choice.finish_reason,
            usage=usage,
        )
