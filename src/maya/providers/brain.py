from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlsplit

import httpx

from maya.config import Settings
from maya.contracts import ProviderEvent

logger = logging.getLogger(__name__)


class BrainProviderError(RuntimeError):
    def __init__(self, message: str, *, code: str = "provider_error"):
        super().__init__(message)
        self.code = code


class GLMBrainProvider:
    supports_usage_context = True
    supports_web_search = True
    supports_json_generation_options = True
    supports_json_streaming = True

    def __init__(self, settings: Settings, usage: Any | None = None):
        self.api_key = settings.zai_api_key
        self.base_url = settings.zai_base_url.rstrip("/")
        self.model = settings.zai_model
        self.usage = usage

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        reasoning: dict[str, Any] | None = None,
        usage_context: dict[str, Any] | None = None,
        web_search: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        if not self.configured:
            yield ProviderEvent(
                type="error",
                data={
                    "code": "brain_unconfigured",
                    "message": "MAYA_PUBLIC_ZAI_API_KEY is not configured.",
                },
            )
            return
        reasoning = reasoning or {"type": "disabled", "effort": None}
        thinking_type = (
            "enabled" if reasoning.get("type") == "enabled" else "disabled"
        )
        provider_tools = [dict(tool) for tool in (tools or [])]
        if web_search:
            provider_tools.append(
                {"type": "web_search", "web_search": dict(web_search)}
            )
        has_function_tools = any(
            tool.get("type") == "function" for tool in provider_tools
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "thinking": {
                "type": thinking_type,
                "clear_thinking": not (
                    thinking_type == "enabled" and bool(provider_tools)
                ),
            },
        }
        if max_output_tokens is not None:
            payload["max_tokens"] = max(1, int(max_output_tokens))
        if thinking_type == "enabled":
            payload["reasoning_effort"] = str(reasoning.get("effort") or "high")
        if provider_tools:
            payload["tools"] = provider_tools
            payload["tool_choice"] = "auto"
        if has_function_tools:
            payload["tool_stream"] = True
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        provider_request_id: str | None = None
        response_model = self.model
        try:
            async with (
                httpx.AsyncClient(timeout=httpx.Timeout(120, connect=20)) as client,
                client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                ) as response,
            ):
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    yield ProviderEvent(
                        type="error",
                        data={
                            "code": self._http_error_code(response.status_code),
                            "status": response.status_code,
                            "message": body[:2000],
                        },
                    )
                    return
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    event = json.loads(data)
                    if event.get("id"):
                        provider_request_id = str(event["id"])
                    if event.get("model"):
                        response_model = str(event["model"])
                    choice = (event.get("choices") or [{}])[0]
                    finish_reason = choice.get("finish_reason")
                    delta = choice.get("delta") or choice.get("message") or {}
                    web_results = event.get("web_search") or delta.get("web_search")
                    if isinstance(web_results, list) and web_results:
                        yield ProviderEvent(
                            type="web_search_results",
                            data={"results": web_results},
                        )
                    if reasoning_content := delta.get("reasoning_content"):
                        yield ProviderEvent(
                            type="reasoning_delta",
                            data={"text": reasoning_content},
                        )
                    if content := delta.get("content"):
                        yield ProviderEvent(type="text_delta", data={"text": content})
                    if tool_calls := delta.get("tool_calls"):
                        yield ProviderEvent(type="tool_call", data={"toolCalls": tool_calls})
                    if finish_reason:
                        if finish_reason == "sensitive":
                            yield ProviderEvent(
                                type="error",
                                data={
                                    "code": "provider_sensitive",
                                    "message": "Z.ai terminated the response as sensitive.",
                                },
                            )
                            return
                        yield ProviderEvent(
                            type="complete",
                            data={"finishReason": finish_reason},
                        )
                    if usage := event.get("usage"):
                        self._record_usage(
                            usage_context,
                            usage,
                            provider_request_id=provider_request_id,
                            model=response_model,
                        )
                        yield ProviderEvent(type="usage", data=usage)
        except httpx.TimeoutException as error:
            yield ProviderEvent(
                type="error",
                data={"code": "provider_timeout", "message": str(error)},
            )
        except httpx.HTTPError as error:
            yield ProviderEvent(
                type="error",
                data={"code": "provider_network", "message": str(error)},
            )

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        schema_hint: dict[str, Any] | None = None,
        usage_context: dict[str, Any] | None = None,
        reasoning: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        stream_response: bool = False,
    ) -> dict[str, Any]:
        if not self.configured:
            raise BrainProviderError(
                "MAYA_PUBLIC_ZAI_API_KEY is not configured.",
                code="brain_unconfigured",
            )
        if schema_hint:
            messages = [
                *messages,
                {
                    "role": "system",
                    "content": (
                        "Return one JSON object matching this structural hint:\n"
                        + json.dumps(schema_hint, ensure_ascii=False)
                    ),
                },
            ]
        thinking_type = (
            "enabled"
            if reasoning is None or reasoning.get("type") == "enabled"
            else "disabled"
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream_response,
            "temperature": 0.8,
            "top_p": 0.95,
            "thinking": {"type": thinking_type, "clear_thinking": True},
            "response_format": {"type": "json_object"},
        }
        if (
            thinking_type == "enabled"
            and reasoning is not None
            and reasoning.get("effort")
        ):
            payload["reasoning_effort"] = str(reasoning["effort"])
        if max_output_tokens is not None:
            payload["max_tokens"] = max(1, int(max_output_tokens))
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if stream_response:
            headers["Accept"] = "text/event-stream"
        request_timeout = (
            max(1.0, float(request_timeout_seconds))
            if request_timeout_seconds is not None
            else 300.0
        )
        request_url = f"{self.base_url}/chat/completions"
        request_started = time.perf_counter()
        response: httpx.Response | None = None
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(request_timeout, connect=20),
            ) as client, client.stream(
                "POST",
                request_url,
                headers=headers,
                json=payload,
            ) as response:
                if stream_response and response.status_code < 400:
                    body = await _collect_json_event_stream(response)
                else:
                    await response.aread()
                    body = None
        except httpx.TimeoutException as error:
            logger.exception(
                "Z.AI JSON request timed out; diagnostics=%s",
                json.dumps(
                    _json_request_diagnostics(
                        error=error,
                        request_url=request_url,
                        request_started=request_started,
                        request_timeout=request_timeout,
                        response=response,
                        model=self.model,
                        messages=messages,
                        usage_context=usage_context,
                        thinking_type=thinking_type,
                        max_output_tokens=max_output_tokens,
                        streaming=stream_response,
                    ),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )
            raise BrainProviderError(
                "Provider request ended before returning its JSON response "
                f"({error.__class__.__name__}).",
                code="provider_timeout",
            ) from error
        except httpx.HTTPError as error:
            logger.exception(
                "Z.AI JSON request transport failure; diagnostics=%s",
                json.dumps(
                    _json_request_diagnostics(
                        error=error,
                        request_url=request_url,
                        request_started=request_started,
                        request_timeout=request_timeout,
                        response=response,
                        model=self.model,
                        messages=messages,
                        usage_context=usage_context,
                        thinking_type=thinking_type,
                        max_output_tokens=max_output_tokens,
                        streaming=stream_response,
                    ),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )
            raise BrainProviderError(
                str(error).strip() or error.__class__.__name__,
                code="provider_network",
            ) from error
        if response.status_code >= 400:
            raise BrainProviderError(
                response.text[:2000],
                code=self._http_error_code(response.status_code),
            )
        if body is None:
            body = response.json()
        if usage := body.get("usage"):
            self._record_usage(
                usage_context,
                usage,
                provider_request_id=(
                    str(body["id"]) if body.get("id") is not None else None
                ),
                model=str(body.get("model") or self.model),
            )
        choice = (body.get("choices") or [{}])[0]
        finish_reason = str(choice.get("finish_reason") or "unknown")
        if choice.get("finish_reason") == "sensitive":
            raise BrainProviderError(
                "Z.ai terminated the response as sensitive.",
                code="provider_sensitive",
            )
        message = choice.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            reasoning_was_present = bool(
                str(message.get("reasoning_content") or "").strip()
            )
            raise BrainProviderError(
                "Provider returned no JSON content "
                f"(finish reason: {finish_reason}"
                f"{'; reasoning was present' if reasoning_was_present else ''}).",
                code="provider_invalid_json",
            )
        try:
            return _parse_json_object(content)
        except (json.JSONDecodeError, ValueError) as error:
            raise BrainProviderError(
                "Provider returned content that was not one JSON object "
                f"(finish reason: {finish_reason}).",
                code="provider_invalid_json",
            ) from error

    def _record_usage(
        self,
        context: dict[str, Any] | None,
        raw_usage: dict[str, Any],
        *,
        provider_request_id: str | None,
        model: str,
    ) -> None:
        if (
            self.usage is None
            or context is None
            or not context.get("session_id")
        ):
            return
        self.usage.record_tokens(
            session_id=str(context["session_id"]),
            turn_id=context.get("turn_id"),
            operation_id=context.get("operation_id"),
            provider="z.ai",
            model=model,
            purpose=str(context["purpose"]),
            provider_request_id=provider_request_id,
            raw_usage=raw_usage,
        )

    @staticmethod
    def _http_error_code(status: int) -> str:
        if status == 429:
            return "provider_rate_limited"
        if status in {401, 403}:
            return "provider_auth"
        if status >= 500:
            return "provider_unavailable"
        return "provider_error"


class MockBrainProvider:
    """Deterministic development provider. It is never selected as a GLM fallback."""

    configured = True
    supports_usage_context = True
    supports_json_generation_options = True

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        reasoning: dict[str, Any] | None = None,
        usage_context: dict[str, Any] | None = None,
        web_search: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        del max_output_tokens
        user_message = next(
            (message["content"] for message in reversed(messages) if message["role"] == "user"),
            "",
        )
        yield ProviderEvent(
            type="text_delta",
            data={"text": f"[mock Maya] {user_message}"},
        )
        yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        schema_hint: dict[str, Any] | None = None,
        usage_context: dict[str, Any] | None = None,
        reasoning: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        if any(
            "TEMPORAL_SESSION_ACTIVATION_JSON" in str(message.get("content") or "")
            for message in messages
        ):
            return {
                "action": "wait",
                "messages": [],
                "nextWakeSeconds": None,
                "workingNote": "",
                "reason": "mock_temporal_wait",
            }
        return {"memories": [], "identityRevision": None}


def _parse_json_object(content: str) -> dict[str, Any]:
    """Decode strict JSON plus common provider fence/preamble variants."""

    stripped = content.strip()
    candidates = [stripped]
    fenced = re.fullmatch(
        r"```(?:json)?\s*(\{.*\})\s*```",
        stripped,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced is not None:
        candidates.append(fenced.group(1))
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    last_error: json.JSONDecodeError | None = None
    for candidate in dict.fromkeys(candidates):
        try:
            decoded = json.loads(candidate)
        except json.JSONDecodeError as error:
            last_error = error
            continue
        if not isinstance(decoded, dict):
            raise ValueError("Provider JSON root was not an object.")
        return decoded
    if last_error is not None:
        raise last_error
    raise ValueError("Provider JSON content was empty.")


async def _collect_json_event_stream(response: httpx.Response) -> dict[str, Any]:
    content_parts: list[str] = []
    reasoning_was_present = False
    finish_reason: str | None = None
    provider_request_id: str | None = None
    response_model: str | None = None
    usage: dict[str, Any] | None = None

    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except json.JSONDecodeError as error:
            raise BrainProviderError(
                "Provider returned an invalid JSON event while streaming "
                "the structured response.",
                code="provider_invalid_json",
            ) from error
        if event.get("id") is not None:
            provider_request_id = str(event["id"])
        if event.get("model") is not None:
            response_model = str(event["model"])
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        choice = (event.get("choices") or [{}])[0]
        delta = choice.get("delta") or choice.get("message") or {}
        reasoning_was_present = reasoning_was_present or bool(
            str(delta.get("reasoning_content") or "").strip()
        )
        content = delta.get("content")
        if isinstance(content, str):
            content_parts.append(content)
        if choice.get("finish_reason") is not None:
            finish_reason = str(choice["finish_reason"])

    return {
        "id": provider_request_id,
        "model": response_model,
        "choices": [
            {
                "message": {
                    "content": "".join(content_parts),
                    "reasoning_content": (
                        "streamed" if reasoning_was_present else ""
                    ),
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


def _json_request_diagnostics(
    *,
    error: BaseException,
    request_url: str,
    request_started: float,
    request_timeout: float,
    response: httpx.Response | None,
    model: str,
    messages: list[dict[str, Any]],
    usage_context: dict[str, Any] | None,
    thinking_type: str,
    max_output_tokens: int | None,
    streaming: bool,
) -> dict[str, Any]:
    parsed_url = urlsplit(request_url)
    provider_request_id = None
    provider_request_id_header = None
    if response is not None:
        for header_name in (
            "x-request-id",
            "request-id",
            "x-zai-request-id",
            "cf-ray",
        ):
            if header_value := response.headers.get(header_name):
                provider_request_id = header_value[:200]
                provider_request_id_header = header_name
                break
    return {
        "elapsedMs": round((time.perf_counter() - request_started) * 1000),
        "exceptionChain": _exception_chain(error),
        "host": parsed_url.hostname,
        "httpVersion": response.http_version if response is not None else None,
        "maxOutputTokens": max_output_tokens,
        "messageCount": len(messages),
        "method": "POST",
        "mappingRunId": (
            str(usage_context.get("mapping_run_id"))[:200]
            if usage_context and usage_context.get("mapping_run_id")
            else None
        ),
        "model": model,
        "operationId": (
            str(usage_context.get("operation_id"))[:200]
            if usage_context and usage_context.get("operation_id")
            else None
        ),
        "networkPeer": _network_peer(response),
        "path": parsed_url.path,
        "promptCharacters": len(json.dumps(messages, ensure_ascii=False)),
        "providerRequestId": provider_request_id,
        "providerRequestIdHeader": provider_request_id_header,
        "purpose": (
            str(usage_context.get("purpose"))[:100]
            if usage_context and usage_context.get("purpose")
            else None
        ),
        "responseBytesReceived": (
            response.num_bytes_downloaded if response is not None else 0
        ),
        "responseHeadersReceived": response is not None,
        "responseStatus": response.status_code if response is not None else None,
        "streaming": streaming,
        "thinkingType": thinking_type,
        "timeoutSeconds": request_timeout,
    }


def _network_peer(response: httpx.Response | None) -> str | None:
    if response is None:
        return None
    network_stream = response.extensions.get("network_stream")
    get_extra_info = getattr(network_stream, "get_extra_info", None)
    if not callable(get_extra_info):
        return None
    try:
        peer = get_extra_info("server_addr")
    except Exception:
        return None
    return str(peer)[:200] if peer is not None else None


def _exception_chain(error: BaseException) -> list[dict[str, str]]:
    chain: list[dict[str, str]] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(
            {
                "message": str(current).strip()[:1000],
                "module": current.__class__.__module__,
                "type": current.__class__.__name__,
            }
        )
        next_error = current.__cause__
        if next_error is None and not current.__suppress_context__:
            next_error = current.__context__
        current = next_error
    return chain


def build_brain_provider(
    settings: Settings,
    usage: Any | None = None,
    *,
    capture: Any | None = None,
):
    if settings.brain_mode.lower() == "mock":
        return MockBrainProvider()
    if settings.brain_mode.lower() == "glm":
        return GLMBrainProvider(settings, usage)
    from maya.providers.deepseek import DeepSeekBrainProvider

    return DeepSeekBrainProvider(settings, usage, capture=capture)
