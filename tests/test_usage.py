from __future__ import annotations

import json

import httpx
import pytest

from maya.config import Settings
from maya.providers.brain import GLMBrainProvider
from maya.usage import UsageService


def test_usage_totals_price_cache_classes_and_continuation_lineage(runtime) -> None:
    identity = runtime.identity.active()
    parent = runtime.sessions.start(identity["contentHash"])
    parent_turn = runtime.sessions.add_turn(parent["id"], "user", "Parent")
    runtime.usage.record_tokens(
        session_id=parent["id"],
        turn_id=parent_turn["id"],
        provider="deepseek",
        model="deepseek-v4-flash",
        purpose="fast_path_answer_or_defer",
        raw_usage={
            "prompt_tokens": 100,
            "prompt_cache_hit_tokens": 20,
            "prompt_cache_miss_tokens": 80,
            "completion_tokens": 10,
        },
    )
    runtime.sessions.close(parent["id"])
    child = runtime.sessions.start(
        identity["contentHash"],
        continued_from_session_id=parent["id"],
    )
    runtime.usage.record_tokens(
        session_id=child["id"],
        provider="z.ai",
        model="glm-5.2",
        purpose="conversation",
        raw_usage={
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 40},
            "completion_tokens": 10,
        },
    )

    summary = runtime.usage.summary(child["id"])

    assert summary["direct"]["costUsd"] == "0.0001384"
    assert summary["lineage"]["costUsd"] == "0.000152456"
    assert summary["lineage"]["sessionIds"] == [child["id"], parent["id"]]
    deepseek = next(
        item for item in summary["lineage"]["providers"] if item["provider"] == "deepseek"
    )
    glm = next(item for item in summary["lineage"]["providers"] if item["provider"] == "z.ai")
    assert (deepseek["inputTokens"], deepseek["cachedInputTokens"]) == (80, 20)
    assert (glm["inputTokens"], glm["cachedInputTokens"]) == (60, 40)


def test_usage_totals_are_grouped_by_purpose(runtime) -> None:
    identity = runtime.identity.active()
    session = runtime.sessions.start(identity["contentHash"])
    runtime.usage.record_tokens(
        session_id=session["id"],
        provider="deepseek",
        model="deepseek-v4-flash",
        purpose="fast_path_answer_or_defer",
        raw_usage={
            "prompt_tokens": 100,
            "prompt_cache_hit_tokens": 20,
            "prompt_cache_miss_tokens": 80,
            "completion_tokens": 10,
        },
    )
    runtime.usage.record_tokens(
        session_id=session["id"],
        provider="z.ai",
        model="glm-5.2",
        purpose="conversation",
        raw_usage={
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 40},
            "completion_tokens": 10,
        },
    )
    runtime.usage.record_tokens(
        session_id=session["id"],
        provider="z.ai",
        model="glm-5.2",
        purpose="consolidation",
        raw_usage={
            "prompt_tokens": 200,
            "prompt_tokens_details": {"cached_tokens": 50},
            "completion_tokens": 20,
        },
    )

    purposes = {
        item["purpose"]: item
        for item in runtime.usage.summary(session["id"])["direct"]["purposes"]
    }

    assert set(purposes) == {
        "conversation",
        "consolidation",
        "fast_path_answer_or_defer",
    }
    assert purposes["fast_path_answer_or_defer"] == {
        "purpose": "fast_path_answer_or_defer",
        "callCount": 1,
        "eventCount": 1,
        "costUsd": "0.000014056",
        "hasUnpricedUsage": False,
        "inputTokens": 80,
        "cachedInputTokens": 20,
        "outputTokens": 10,
        "characters": 0,
        "durationSeconds": 0.0,
    }
    assert purposes["conversation"]["costUsd"] == "0.0001384"
    assert purposes["conversation"]["inputTokens"] == 60
    assert purposes["conversation"]["cachedInputTokens"] == 40
    assert purposes["consolidation"]["costUsd"] == "0.000311"
    assert purposes["consolidation"]["inputTokens"] == 150
    assert purposes["consolidation"]["cachedInputTokens"] == 50
    assert purposes["consolidation"]["outputTokens"] == 20


def test_hume_tracks_units_without_silently_assuming_a_plan(runtime) -> None:
    identity = runtime.identity.active()
    session = runtime.sessions.start(identity["contentHash"])
    assistant = runtime.sessions.add_turn(session["id"], "assistant", "Hello")

    runtime.usage.record_hume_tts(
        session_id=session["id"],
        turn_id=assistant["id"],
        model="octave-2",
        characters=5,
        operation_id="tts-test",
    )

    summary = runtime.usage.summary(session["id"])["direct"]
    hume = summary["providers"][0]
    assert summary["costUsd"] == "0"
    assert summary["hasUnpricedUsage"] is True
    assert hume["characters"] == 5
    assert hume["hasUnpricedUsage"] is True


def test_hume_plan_prices_tts_and_evi_usage_value(runtime) -> None:
    identity = runtime.identity.active()
    session = runtime.sessions.start(identity["contentHash"])
    assistant = runtime.sessions.add_turn(session["id"], "assistant", "x" * 1000)
    usage = UsageService(
        runtime.database,
        runtime.settings.model_copy(update={"hume_billing_plan": "creator"}),
    )

    usage.record_hume_tts(
        session_id=session["id"],
        turn_id=assistant["id"],
        model="octave-2",
        characters=1000,
        operation_id="tts-priced",
    )
    usage.record_hume_evi(
        session_id=session["id"],
        duration_ms=120_000,
        provider_request_id="hume-chat:connection:one",
    )

    summary = usage.summary(session["id"])["direct"]
    assert summary["costUsd"] == "0.145"
    assert summary["accuracy"] == "estimated"
    assert summary["hasUnpricedUsage"] is False
    assert summary["providers"][0]["durationSeconds"] == 120


def test_usage_survives_transcript_deletion_without_retaining_turn_content(runtime) -> None:
    identity = runtime.identity.active()
    session = runtime.sessions.start(identity["contentHash"])
    turn = runtime.sessions.add_turn(session["id"], "user", "Delete this content.")
    runtime.usage.record_tokens(
        session_id=session["id"],
        turn_id=turn["id"],
        provider="z.ai",
        model="glm-5.2",
        purpose="conversation",
        raw_usage={"prompt_tokens": 10, "completion_tokens": 1},
    )
    runtime.sessions.close(session["id"])

    assert runtime.sessions.delete_transcript(session["id"]) == 1

    with runtime.database.connect() as connection:
        usage_row = connection.execute(
            "SELECT turn_id, cost_usd FROM provider_usage_events"
        ).fetchone()
        content_count = connection.execute(
            "SELECT COUNT(*) FROM transcript_turns WHERE session_id = ?",
            (session["id"],),
        ).fetchone()[0]
    assert usage_row["turn_id"] is None
    assert usage_row["cost_usd"] == "0.0000184"
    assert content_count == 0


@pytest.mark.asyncio
async def test_glm_stream_persists_final_provider_usage(
    runtime,
    monkeypatch,
) -> None:
    identity = runtime.identity.active()
    session = runtime.sessions.start(identity["contentHash"])

    def handler(request: httpx.Request) -> httpx.Response:
        body = "\n".join(
            [
                'data: {"id":"glm-request-1","model":"glm-5.2",'
                '"choices":[{"delta":{"content":"Answer."},"finish_reason":"stop"}]}',
                'data: {"id":"glm-request-1","model":"glm-5.2","choices":[],'
                '"usage":{"prompt_tokens":100,"completion_tokens":10,'
                '"prompt_tokens_details":{"cached_tokens":40}}}',
                "data: [DONE]",
                "",
            ]
        )
        return httpx.Response(
            200,
            text=body,
            headers={"Content-Type": "text/event-stream"},
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.brain.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = GLMBrainProvider(
        Settings(
            _env_file=None,
            state_dir=runtime.settings.state_dir,
            zai_api_key="test-zai-key",
        ),
        runtime.usage,
    )

    events = [
        event
        async for event in provider.stream(
            [{"role": "user", "content": "Analyze this."}],
            usage_context={
                "session_id": session["id"],
                "purpose": "conversation",
                "operation_id": "job:round:0",
            },
        )
    ]

    assert [event.type for event in events] == ["text_delta", "complete", "usage"]
    with runtime.database.connect() as connection:
        row = connection.execute(
            """
            SELECT provider_request_id, input_tokens, cached_input_tokens,
                   output_tokens, cost_usd, raw_usage_json
            FROM provider_usage_events
            """
        ).fetchone()
    assert row["provider_request_id"] == "glm-request-1"
    assert (row["input_tokens"], row["cached_input_tokens"], row["output_tokens"]) == (
        60,
        40,
        10,
    )
    assert row["cost_usd"] == "0.0001384"
    assert json.loads(row["raw_usage_json"])["prompt_tokens"] == 100
