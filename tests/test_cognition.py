from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from maya.cognition import CognitionService
from maya.config import Settings
from maya.providers.deepseek import (
    DeepSeekBackgroundReviewProvider,
    DeepSeekFastPathGateway,
    DeepSeekGatewayError,
    DeepSeekMaintenanceProvider,
    DeepSeekTemporalGate,
)
from maya.util import utc_now


@pytest.mark.asyncio
@pytest.mark.parametrize("uses_evi", [False, True], ids=["text", "evi"])
async def test_conversations_default_directly_to_glm(runtime, uses_evi: bool) -> None:
    identity = runtime.identity.active()
    session = runtime.sessions.start(identity["contentHash"])
    content = "Hey."
    user_turn = runtime.sessions.add_turn(session["id"], "user", content)
    evi_call_id = "evi_clm_direct_glm" if uses_evi else None
    if evi_call_id:
        with runtime.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO evi_clm_calls(
                    id, session_id, request_fingerprint, user_turn_id,
                    status, phase, prosody_json, created_at
                ) VALUES (?, ?, ?, ?, 'streaming', 'routing', '{}', ?)
                """,
                (
                    evi_call_id,
                    session["id"],
                    "direct-glm-fingerprint",
                    user_turn["id"],
                    utc_now(),
                ),
            )
    compiled = runtime.context.compile(
        session["id"],
        content,
        response_mode="spoken" if uses_evi else "text",
        exclude_turn_id=user_turn["id"],
    )

    class UnexpectedGateway:
        configured = True
        model = "deepseek-v4-flash"
        timeout_seconds = 8.0

        def __init__(self):
            self.calls = 0

        async def route(self, **request: Any) -> dict[str, Any]:
            self.calls += 1
            raise AssertionError("Conversation routing must not call DeepSeek.")

    gateway = UnexpectedGateway()
    cognition = CognitionService(
        runtime.settings.model_copy(update={"brain_mode": "glm"}),
        runtime.database,
        runtime.context,
        gateway=gateway,  # type: ignore[arg-type]
        usage=runtime.usage,
    )
    result = await cognition.route_turn(
        session_id=session["id"],
        user_turn_id=user_turn["id"],
        evi_call_id=evi_call_id,
        compiled=compiled,
        selected_brain="glm",
    )

    assert gateway.calls == 0
    assert result["authorProvider"] == "z.ai"
    assert result["authorModel"] == "glm-5.2"
    assert result["answer"] is None
    assert result["gateway"]["status"] == "bypassed"
    assert result["turnPlan"]["routeDecision"] == "conversation_primary_direct"
    with runtime.database.connect() as connection:
        route = connection.execute(
            "SELECT * FROM turn_routes WHERE user_turn_id = ?",
            (user_turn["id"],),
        ).fetchone()
        disclosures = connection.execute(
            "SELECT COUNT(*) AS count FROM external_disclosures "
            "WHERE provider = 'deepseek'"
        ).fetchone()
        usage = connection.execute(
            "SELECT COUNT(*) AS count FROM provider_usage_events "
            "WHERE provider = 'deepseek'"
        ).fetchone()
    assert route["status"] == "bypassed"
    assert route["selected_provider"] == "z.ai"
    assert route["selected_model"] == "glm-5.2"
    assert disclosures["count"] == 0
    assert usage["count"] == 0


@pytest.mark.asyncio
async def test_deepseek_fast_path_can_answer_with_full_context(runtime) -> None:
    identity = runtime.identity.active()
    session = runtime.sessions.start(identity["contentHash"])
    compiled = runtime.context.compile(session["id"], "Hey.", response_mode="spoken")
    user_turn = runtime.sessions.add_turn(session["id"], "user", "Hey.")

    class FakeGateway:
        configured = True
        model = "deepseek-v4-flash"
        timeout_seconds = 8.0

        async def route(self, **request: Any) -> dict[str, Any]:
            assert request["messages"][0]["role"] == "system"
            assert "ACTIVE_IDENTITY_JSON" in request["messages"][0]["content"]
            return {
                "route": "answer",
                "answer": "Hey. Good to see you.",
                "reasoningEffort": "none",
                "confidence": 0.94,
                "reasonCodes": ["simple_greeting"],
                "providerUsage": {
                    "prompt_tokens": 100,
                    "prompt_cache_hit_tokens": 20,
                    "prompt_cache_miss_tokens": 80,
                    "completion_tokens": 10,
                },
                "providerRequestId": "deepseek-request-1",
                "providerModel": "deepseek-v4-flash",
            }

    cognition = CognitionService(
        runtime.settings.model_copy(update={"brain_mode": "glm"}),
        runtime.database,
        runtime.context,
        gateway=FakeGateway(),  # type: ignore[arg-type]
        usage=runtime.usage,
    )
    result = await cognition.route_turn(
        session_id=session["id"],
        user_turn_id=user_turn["id"],
        evi_call_id=None,
        compiled=compiled,
        allow_deepseek_fast_path=True,
        selected_brain="glm",
    )

    assert result["authorProvider"] == "deepseek"
    assert result["answer"] == "Hey. Good to see you."
    with runtime.database.connect() as connection:
        route = connection.execute("SELECT * FROM turn_routes").fetchone()
        disclosure = connection.execute(
            "SELECT * FROM external_disclosures WHERE provider = 'deepseek'"
        ).fetchone()
        usage = connection.execute(
            "SELECT * FROM provider_usage_events WHERE provider = 'deepseek'"
        ).fetchone()
    assert route["selected_provider"] == "deepseek"
    assert disclosure["purpose"] == "fast_path_answer_or_defer"
    assert disclosure["identity_hash"] == compiled["identityHash"]
    assert usage["provider_request_id"] == "deepseek-request-1"
    assert usage["cost_usd"] == "0.000014056"


@pytest.mark.asyncio
async def test_evi_deepseek_circuit_breaker_uses_glm_after_two_errors(runtime) -> None:
    identity = runtime.identity.active()
    session = runtime.sessions.start(identity["contentHash"])

    class FailingGateway:
        configured = True
        model = "deepseek-v4-flash"
        timeout_seconds = 8.0

        def __init__(self):
            self.calls = 0

        async def route(self, **request: Any) -> dict[str, Any]:
            self.calls += 1
            raise RuntimeError("DeepSeek returned no routing JSON.")

    gateway = FailingGateway()
    cognition = CognitionService(
        runtime.settings.model_copy(update={"brain_mode": "glm"}),
        runtime.database,
        runtime.context,
        gateway=gateway,  # type: ignore[arg-type]
    )
    results = []
    for index in range(3):
        content = f"Simple spoken turn {index}."
        user_turn = runtime.sessions.add_turn(session["id"], "user", content)
        call_id = f"evi_clm_circuit_{index}"
        with runtime.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO evi_clm_calls(
                    id, session_id, request_fingerprint, user_turn_id,
                    status, phase, prosody_json, created_at
                ) VALUES (?, ?, ?, ?, 'streaming', 'routing', '{}', ?)
                """,
                (
                    call_id,
                    session["id"],
                    f"fingerprint-{index}",
                    user_turn["id"],
                    utc_now(),
                ),
            )
        compiled = runtime.context.compile(
            session["id"],
            content,
            response_mode="spoken",
            exclude_turn_id=user_turn["id"],
        )
        results.append(
            await cognition.route_turn(
                session_id=session["id"],
                user_turn_id=user_turn["id"],
                evi_call_id=call_id,
                compiled=compiled,
                allow_deepseek_fast_path=True,
                selected_brain="glm",
            )
        )

    assert gateway.calls == 2
    assert [result["gateway"]["status"] for result in results] == [
        "error",
        "error",
        "bypassed",
    ]
    assert "routing paused" in results[2]["gateway"]["error"]
    assert results[2]["authorModel"] == runtime.settings.zai_model


@pytest.mark.asyncio
async def test_deepseek_gateway_uses_nonthinking_json(tmp_path, monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "deepseek-request-2",
                "model": "deepseek-v4-flash",
                "usage": {
                    "prompt_tokens": 40,
                    "prompt_cache_hit_tokens": 10,
                    "prompt_cache_miss_tokens": 30,
                    "completion_tokens": 5,
                },
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "route": "answer",
                                    "answer": "You're welcome.",
                                    "reasoningEffort": "none",
                                    "confidence": 0.9,
                                    "reasonCodes": ["simple_turn"],
                                }
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    gateway = DeepSeekFastPathGateway(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
            deepseek_fast_path_enabled=True,
        )
    )
    result = await gateway.route(
        messages=[
            {"role": "system", "content": "HARD_GOVERNANCE\nYou are Maya."},
            {"role": "user", "content": "Thanks."},
        ],
        response_shape={
            "mode": "spoken",
            "tier": "brief",
            "targetMaximumWords": 55,
        },
        turn_plan={"routeHint": "deepseek_candidate"},
    )

    assert captured["model"] == "deepseek-v4-flash"
    assert captured["thinking"] == {"type": "disabled"}
    assert captured["response_format"] == {"type": "json_object"}
    assert "FAST_PATH_GATEWAY_CONTRACT" in captured["messages"][1]["content"]
    assert result["route"] == "answer"
    assert result["providerRequestId"] == "deepseek-request-2"
    assert result["providerUsage"]["completion_tokens"] == 5


@pytest.mark.asyncio
async def test_deepseek_background_review_uses_structured_nonthinking_json(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "deepseek-background-review",
                "model": "deepseek-v4-flash",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decisions": [
                                        {
                                            "memoryId": "memory-1",
                                            "memoryVersionId": "version-1",
                                            "reviewState": "unsure",
                                            "rationale": "Evidence is incomplete.",
                                            "evidenceRefs": [],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    reviewer = DeepSeekBackgroundReviewProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        )
    )

    result = await reviewer.complete_json(
        [
            {"role": "system", "content": "BACKGROUND_MEMORY_REVIEW"},
            {"role": "user", "content": "{}"},
        ],
        schema_hint={"decisions": []},
        maintenance_mode="memory_review",
    )

    assert captured["model"] == "deepseek-v4-flash"
    assert captured["thinking"] == {"type": "disabled"}
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["max_tokens"] == 8192
    assert "Maintenance mode: memory_review." in captured["messages"][-1]["content"]
    assert "structural hint" in captured["messages"][-1]["content"]
    assert result["decisions"][0]["reviewState"] == "unsure"


@pytest.mark.asyncio
async def test_deepseek_background_adapter_uses_explicit_modes_without_sniffing(
    tmp_path,
) -> None:
    maintenance = DeepSeekMaintenanceProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        )
    )
    observed: list[str] = []

    async def complete(
        _messages,
        *,
        mode,
        schema_hint=None,
        usage_context=None,
        max_output_tokens=None,
    ):
        del schema_hint, usage_context, max_output_tokens
        observed.append(mode)
        return {"data": {"mode": mode}}

    maintenance.complete = complete
    adapter = DeepSeekBackgroundReviewProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        ),
        maintenance=maintenance,
    )

    for mode in (
        "memory_review",
        "corpus_hygiene",
        "correction",
        "graph_adjudication",
    ):
        result = await adapter.complete_json(
            [
                {
                    "role": "system",
                    # Deliberately misleading: routing must not inspect this marker.
                    "content": "MEMORY_GRAPH BACKGROUND_CORPUS_HYGIENE",
                }
            ],
            maintenance_mode=mode,
        )
        assert result == {"mode": mode}

    assert observed == [
        "memory_review",
        "corpus_hygiene",
        "correction",
        "graph_adjudication",
    ]
    with pytest.raises(ValueError, match="explicit DeepSeek maintenance mode"):
        await adapter.complete_json(
            [{"role": "system", "content": "BACKGROUND_MEMORY_REVIEW"}]
        )


def test_deepseek_maintenance_profiles_report_actual_transport_bounds(
    tmp_path,
) -> None:
    provider = DeepSeekMaintenanceProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
            deepseek_background_review_timeout_seconds=90,
            deepseek_meditation_timeout_seconds=450,
        )
    )

    assert provider.mode_profile("memory_review") == {
        "provider": "deepseek",
        "model": "deepseek-v4-flash",
        "maintenanceMode": "memory_review",
        "reasoningEffort": "disabled",
        "outputTokenLimit": 8192,
        "timeoutSeconds": 90.0,
    }
    assert provider.mode_profile("corpus_hygiene")["reasoningEffort"] == (
        "disabled"
    )
    assert provider.mode_profile("correction")["outputTokenLimit"] == 8192
    assert provider.mode_profile("graph_mapping")["outputTokenLimit"] == (
        "provider_native"
    )
    assert provider.mode_profile("graph_mapping")["timeoutSeconds"] == 450.0
    assert provider.mode_profile("meditation")["outputTokenLimit"] == (
        "provider_native"
    )
    assert provider.mode_profile("graph_adjudication") == {
        "provider": "deepseek",
        "model": "deepseek-v4-flash",
        "maintenanceMode": "graph_adjudication",
        "reasoningEffort": "enabled",
        "outputTokenLimit": "provider_native",
        "timeoutSeconds": 450.0,
    }


@pytest.mark.asyncio
async def test_deepseek_maintenance_returns_receipt_and_records_sessionless_usage(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}
    usage_events: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "deepseek-maintenance-intake",
                "model": "deepseek-v4-flash",
                "usage": {
                    "prompt_tokens": 48,
                    "completion_tokens": 12,
                    "total_tokens": 60,
                },
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "candidates": [],
                                    "hasMore": False,
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = DeepSeekMaintenanceProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        ),
        maintenance_usage=usage_events.append,
    )

    result = await provider.complete(
        [{"role": "user", "content": "Review this stable exchange."}],
        mode="intake",
        schema_hint={"candidates": [], "hasMore": False},
        usage_context={
            "operation_id": "intake-operation-1",
            "purpose": "memory_intake",
        },
    )

    assert captured["thinking"] == {"type": "disabled"}
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["max_tokens"] == 8192
    assert "tools" not in captured
    assert "Maintenance mode: intake." in captured["messages"][-1]["content"]
    assert result == {
        "data": {"candidates": [], "hasMore": False},
        "provider": "deepseek",
        "model": "deepseek-v4-flash",
        "requestId": "deepseek-maintenance-intake",
        "rawUsage": {
            "prompt_tokens": 48,
            "completion_tokens": 12,
            "total_tokens": 60,
        },
        "finishReason": "stop",
        "mode": "intake",
    }
    assert usage_events == [
        {
            "provider": "deepseek",
            "model": "deepseek-v4-flash",
            "requestId": "deepseek-maintenance-intake",
            "rawUsage": {
                "prompt_tokens": 48,
                "completion_tokens": 12,
                "total_tokens": 60,
            },
            "finishReason": "stop",
            "mode": "intake",
            "purpose": "memory_intake",
            "operationId": "intake-operation-1",
            "sessionId": None,
            "intakeJobId": None,
            "backgroundRunId": None,
        }
    ]


@pytest.mark.asyncio
async def test_deepseek_maintenance_reasoning_modes_and_truncation_are_explicit(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "deepseek-maintenance-meditation",
                "model": "deepseek-v4-flash",
                "usage": {"completion_tokens": 32768},
                "choices": [
                    {
                        "message": {"content": '{"reflection":"unfinished'},
                        "finish_reason": "length",
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = DeepSeekMaintenanceProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        )
    )

    with pytest.raises(DeepSeekGatewayError) as caught:
        await provider.complete(
            [{"role": "user", "content": "Meditate."}],
            mode="meditation",
        )

    assert captured["thinking"] == {"type": "enabled"}
    assert "response_format" not in captured
    assert "max_tokens" not in captured
    assert caught.value.code == "provider_output_truncated"
    assert caught.value.mode == "meditation"
    assert caught.value.finish_reason == "length"


@pytest.mark.asyncio
async def test_deepseek_meditation_retries_reasoning_only_output_without_json_mode(
    tmp_path,
    monkeypatch,
) -> None:
    captured: list[dict[str, Any]] = []
    usage_events: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        captured.append(payload)
        attempt = len(captured)
        if attempt == 1:
            return httpx.Response(
                200,
                json={
                    "id": "deepseek-meditation-reasoning-only",
                    "model": "deepseek-v4-flash",
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 9000,
                        "completion_tokens_details": {
                            "reasoning_tokens": 9000
                        },
                        "total_tokens": 9100,
                    },
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "Completed analysis.",
                                "content": "",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "deepseek-meditation-retry",
                "model": "deepseek-v4-flash",
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 20,
                    "completion_tokens_details": {"reasoning_tokens": 10},
                    "total_tokens": 140,
                },
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Retry analysis.",
                            "content": '```json\n{"summary":"recovered"}\n```',
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = DeepSeekMaintenanceProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        ),
        maintenance_usage=usage_events.append,
    )

    result = await provider.complete(
        [{"role": "user", "content": "Meditate."}],
        mode="meditation",
        schema_hint={"summary": "short digest"},
        usage_context={
            "operation_id": "meditation-retry-test",
            "purpose": "maya_meditation_claim_extraction",
        },
    )

    assert len(captured) == 2
    assert all("response_format" not in payload for payload in captured)
    assert all(
        payload["thinking"] == {"type": "enabled"} for payload in captured
    )
    assert "MEDITATION_OUTPUT_RETRY" not in json.dumps(
        captured[0]["messages"]
    )
    assert "MEDITATION_OUTPUT_RETRY" in json.dumps(captured[1]["messages"])
    assert result["data"] == {"summary": "recovered"}
    assert result["retryCount"] == 1
    assert [event["requestId"] for event in usage_events] == [
        "deepseek-meditation-reasoning-only",
        "deepseek-meditation-retry",
    ]


@pytest.mark.asyncio
async def test_deepseek_temporal_gate_cannot_author(tmp_path, monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "deepseek-temporal-request",
                "model": "deepseek-v4-flash",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decision": "speak",
                                    "wakeScore": 0.72,
                                    "suggestedNextWakeSeconds": None,
                                    "confidence": 0.88,
                                    "reasonCodes": ["unfinished_thought"],
                                    "reason": "Primary consideration may add value.",
                                }
                            )
                        }
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    gate = DeepSeekTemporalGate(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        )
    )

    result = await gate.consider(
        attention_context={
            "activation": {"triggerKind": "assistant_completed"},
            "wakeThreshold": 0.55,
            "elapsedSinceLastAudibleTurnSeconds": 12,
            "lastAudibleTurn": {
                "role": "assistant",
                "createdAt": "2026-08-04T10:00:00Z",
            },
            "recentConversation": [
                {
                    "id": "turn-1",
                    "role": "assistant",
                    "content": "A trailing thought.",
                    "createdAt": "2026-08-04T10:00:00Z",
                }
            ],
        },
    )

    assert captured["thinking"] == {"type": "disabled"}
    assert captured["response_format"] == {"type": "json_object"}
    assert len(captured["messages"]) == 2
    contract = captured["messages"][0]["content"]
    assert "TEMPORAL_ATTENTION_GATE_CONTRACT" in contract
    assert "cannot speak to the user" in contract
    assert captured["messages"][1]["role"] == "user"
    assert "HARD_GOVERNANCE" not in json.dumps(captured["messages"])
    assert (
        "elapsedSinceLastAudibleTurnSeconds"
        in captured["messages"][1]["content"]
    )
    assert result["wakeScore"] == 0.72
    assert result["decision"] == "speak"
    assert "answer" not in result
