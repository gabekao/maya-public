from __future__ import annotations

import json

import httpx
import pytest

from maya.config import Settings
from maya.consolidation import Consolidator
from maya.providers.brain import GLMBrainProvider


def _start(runtime):
    return runtime.sessions.start(runtime.identity.active()["contentHash"])


def _make_temporal_due(runtime, session_id: str) -> None:
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            UPDATE temporal_activations
            SET due_at = ?
            WHERE session_id = ? AND status = 'queued'
            """,
            ("2000-01-01T00:00:00Z", session_id),
        )


def test_context_adds_bounded_temporal_provenance_without_private_history(
    runtime,
) -> None:
    session = _start(runtime)
    first = runtime.sessions.add_turn(session["id"], "user", "A prior audible turn.")
    assistant = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Heard. Unheard tail.",
        heard_through=len("Heard."),
        reasoning_content="private reasoning must remain absent",
    )
    current = runtime.sessions.add_turn(
        session["id"],
        "user",
        "The current audible turn.",
    )
    with runtime.database.transaction() as connection:
        connection.execute(
            "UPDATE sessions SET started_at = ? WHERE id = ?",
            ("2026-01-01T23:45:00Z", session["id"]),
        )
        connection.executemany(
            "UPDATE transcript_turns SET created_at = ? WHERE id = ?",
            [
                ("2026-01-01T23:50:00Z", first["id"]),
                ("2026-01-01T23:51:00Z", assistant["id"]),
                ("2026-01-02T05:00:00Z", current["id"]),
            ],
        )

    compiled = runtime.context.compile(
        session["id"],
        current["content"],
        exclude_turn_id=current["id"],
    )
    system = compiled["messages"][0]["content"]
    temporal_block = system.split("TEMPORAL_CONTEXT_JSON\n", 1)[1]
    temporal_json = next(
        line for line in temporal_block.splitlines() if line.startswith("{")
    )
    temporal = json.loads(temporal_json)

    assert temporal["sessionStartedAt"] == "2026-01-01T23:45:00Z"
    assert temporal["currentTurn"] == {
        "id": current["id"],
        "createdAt": "2026-01-02T05:00:00Z",
        "source": "transcript_turn.created_at",
    }
    assert temporal["significantIntervals"] == [
        {
            "fromTurnId": assistant["id"],
            "fromCreatedAt": "2026-01-01T23:51:00Z",
            "toTurnId": current["id"],
            "toCreatedAt": "2026-01-02T05:00:00Z",
            "elapsedMinutes": 309,
            "crossedUtcDate": True,
        }
    ]
    assert "never treat it as evidence of emotion" in system
    serialized = json.dumps(compiled["messages"])
    assert "private reasoning must remain absent" not in serialized
    assert "Unheard tail." not in serialized
    assert compiled["messages"][-2]["content"] == "Heard."


def test_context_serializes_retrieved_memory_once(runtime) -> None:
    session = _start(runtime)
    content = "A uniquely phrased zephyrlattice preference for prompt de-duplication."
    runtime.memories.create(
        kind="semantic",
        subject="maya",
        content=content,
        importance="normal",
        confidence=0.8,
        confidence_basis="focused test",
        source_refs=["test:prompt-dedup"],
    )

    compiled = runtime.context.compile(session["id"], "zephyrlattice")
    system = compiled["messages"][0]["content"]

    assert "MEMORY_CONTEXT_DIGEST_JSON" not in system
    assert system.count(content) == 1


@pytest.mark.asyncio
async def test_consolidation_uses_relevant_subset_and_auto_reasoning(
    runtime,
) -> None:
    session = _start(runtime)
    runtime.sessions.add_turn(
        session["id"],
        "user",
        "zephyrlattice is a durable preference worth considering.",
    )
    relevant_content = "The zephyrlattice preference is retained with provenance."
    runtime.memories.create(
        kind="semantic",
        subject="maya",
        content=relevant_content,
        importance="normal",
        confidence=0.8,
        confidence_basis="focused test",
        source_refs=["test:relevant-comparison"],
    )
    for index in range(14):
        runtime.memories.create(
            kind="semantic",
            subject="maya",
            content=f"Unrelated comparison corpus item number {index}.",
            importance="normal",
            confidence=0.8,
            confidence_basis="focused test",
            source_refs=[f"test:irrelevant-{index}"],
        )
    runtime.sessions.close(session["id"])

    captured: dict = {}

    class CapturingBrain:
        supports_json_generation_options = True

        async def complete_json(self, messages, schema_hint, **options):
            captured["messages"] = messages
            captured["options"] = options
            return {"memories": [], "identityRevision": None}

    consolidator = Consolidator(
        CapturingBrain(),
        runtime.identity,
        runtime.sessions,
        runtime.context,
        runtime.revisions,
    )
    result = await consolidator.consolidate(session["id"])

    comparison_records = json.loads(
        captured["messages"][1]["content"].split(
            "\n\nRETAINED OR ALREADY-STAGED MEMORY TO NOT REPEAT:\n",
            1,
        )[1]
    )
    assert result == {"memories": 0, "identityRevision": False}
    assert len(comparison_records) <= 12
    assert len(comparison_records) < len(runtime.memories.list("active"))
    assert relevant_content in {
        record["content"] for record in comparison_records
    }
    retained = next(
        record for record in comparison_records if record["content"] == relevant_content
    )
    assert retained["memoryId"]
    assert retained["memoryVersionId"]
    assert retained["sourceRefs"] == ["test:relevant-comparison"]
    assert captured["options"] == {
        "reasoning": {"type": "enabled"},
    }


@pytest.mark.asyncio
async def test_json_generation_options_are_opt_in(tmp_path, monkeypatch) -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": '{"ok":true}'},
                        "finish_reason": "stop",
                    }
                ]
            },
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
            state_dir=tmp_path / "state",
            zai_api_key="test-zai-key",
        )
    )

    await provider.complete_json(
        [{"role": "user", "content": "Consolidate."}],
        reasoning={"type": "enabled", "effort": "low"},
        max_output_tokens=4_096,
    )
    await provider.complete_json(
        [{"role": "user", "content": "Run ordinary background work."}],
    )
    await provider.complete_json(
        [{"role": "user", "content": "Map relationships with automatic reasoning."}],
        reasoning={"type": "enabled"},
    )

    assert captured[0]["thinking"] == {
        "type": "enabled",
        "clear_thinking": True,
    }
    assert captured[0]["reasoning_effort"] == "low"
    assert captured[0]["max_tokens"] == 4_096
    assert captured[1]["thinking"] == {
        "type": "enabled",
        "clear_thinking": True,
    }
    assert "reasoning_effort" not in captured[1]
    assert "max_tokens" not in captured[1]
    assert captured[2]["thinking"] == {
        "type": "enabled",
        "clear_thinking": True,
    }
    assert "reasoning_effort" not in captured[2]
    assert "max_tokens" not in captured[2]


@pytest.mark.asyncio
async def test_deepseek_temporal_gate_waits_wakes_and_can_be_tuned(runtime) -> None:
    class Gate:
        configured = True
        model = "deepseek-v4-flash"
        score = 0.2
        contexts = []

        async def consider(self, *, attention_context):
            self.contexts.append(attention_context)
            assert attention_context["recentConversation"]
            assert attention_context["wakeThreshold"] == (
                runtime.temporal.controls()["wakeThreshold"]
            )
            return {
                "decision": "speak",
                "wakeScore": self.score,
                "suggestedNextWakeSeconds": None,
                "confidence": 0.9,
                "reasonCodes": ["quiet_after_reply"],
                "reason": "No primary consideration needed yet.",
                "providerUsage": None,
                "providerRequestId": "deepseek-temporal-test",
                "providerModel": self.model,
            }

    class Brain:
        model = "glm-5.2"
        calls = 0

        async def complete_json(self, messages, schema_hint, **options):
            self.calls += 1
            return {
                "messages": ["One DeepSeek-authorized contribution."],
                "nextWakeSeconds": None,
                "workingNote": "",
                "reason": "Authored the authorized contribution.",
            }

    gate = Gate()
    brain = Brain()
    runtime.settings.brain_mode = "glm"
    runtime.settings.temporal_presence_wake_seconds = 0
    runtime.temporal.temporal_gate = gate
    runtime.temporal.brain = brain
    session = _start(runtime)
    runtime.sessions.add_turn(session["id"], "user", "A quiet ending.")
    runtime.temporal.set_presence(session["id"], active=True)
    _make_temporal_due(runtime, session["id"])

    waited = await runtime.temporal.run_due()

    assert waited is not None
    assert waited["decision"]["action"] == "wait"
    assert waited["decision"]["attentionGate"]["decision"] == "wait"
    assert waited["decision"]["attentionGate"]["providerDecision"] == "speak"
    assert waited["decision"]["attentionGate"]["thresholdSuppressed"] is True
    assert brain.calls == 0
    statistics = runtime.temporal.inspection(session["id"])[
        "currentSessionGateStatistics"
    ]
    assert statistics["deepSeekWaitDecisions"] == 1
    assert statistics["deepSeekSpeakDecisions"] == 0
    assert statistics["spokenActivations"] == 0
    assert gate.contexts[0]["lastAudibleTurn"]["role"] == "user"

    tune = await runtime.tools.execute(
        session_id=session["id"],
        provider_call_id="provider-temporal-tune",
        tool_name="maya_tune_temporal_attention",
        arguments={
            "wakeThreshold": 0.15,
            "followupWakeSeconds": 3,
            "rationale": "The attention gate is waiting too often.",
        },
    )
    assert tune["ok"] is True
    assert tune["result"]["status"] == "changed"
    assert tune["receipt"]["status"] == "changed"
    assert runtime.temporal.controls()["wakeThreshold"] == 0.15
    assert runtime.temporal.controls()["followupWakeSeconds"] == 3

    assistant = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "One foreground response.",
    )
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            INSERT INTO evi_sessions(
                session_id, preset, config_id, status, started_at
            ) VALUES (?, 'balanced', 'test-config', 'active', ?)
            """,
            (session["id"], session["startedAt"]),
        )
    runtime.temporal.foreground_completed(session["id"], assistant["id"])
    _make_temporal_due(runtime, session["id"])

    woke = await runtime.temporal.run_due()

    assert woke is not None
    assert woke["decision"]["attentionGate"]["decision"] == "speak"
    assert woke["decision"]["action"] == "speak"
    assert woke["emittedTurns"][0]["content"] == (
        "One DeepSeek-authorized contribution."
    )
    assert woke["emittedTurns"][0]["deliveryState"] == "pending"
    assert woke["emittedTurns"][0]["heardThrough"] == 0
    assert gate.contexts[1]["lastAudibleTurn"]["role"] == "assistant"
    assert brain.calls == 1
    statistics = runtime.temporal.inspection(session["id"])[
        "currentSessionGateStatistics"
    ]
    assert statistics["deepSeekWaitDecisions"] == 1
    assert statistics["deepSeekSpeakDecisions"] == 1
    assert statistics["spokenActivations"] == 1


@pytest.mark.asyncio
async def test_deepseek_think_can_retain_note_and_schedule_without_speaking(
    runtime,
) -> None:
    class Gate:
        configured = True
        model = "deepseek-v4-flash"

        async def consider(self, *, attention_context):
            return {
                "decision": "think",
                "wakeScore": 0.8,
                "suggestedNextWakeSeconds": None,
                "confidence": 0.9,
                "reasonCodes": ["private_reflection_useful"],
                "reason": "A private reconsideration may add value.",
                "providerUsage": None,
                "providerRequestId": "deepseek-think-test",
                "providerModel": self.model,
            }

    class Brain:
        model = "glm-5.2"
        calls = 0

        async def complete_json(self, messages, schema_hint, **options):
            self.calls += 1
            assert schema_hint["action"] == "speak | wait"
            return {
                "action": "wait",
                "messages": [],
                "nextWakeSeconds": 30,
                "workingNote": "A bounded private thought for the next wake.",
                "reason": "Reflection was useful, but speech is premature.",
            }

    gate = Gate()
    brain = Brain()
    runtime.settings.brain_mode = "glm"
    runtime.settings.temporal_presence_wake_seconds = 0
    runtime.temporal.temporal_gate = gate
    runtime.temporal.brain = brain
    session = _start(runtime)
    runtime.sessions.add_turn(session["id"], "assistant", "A thought trails off.")
    runtime.temporal.set_presence(session["id"], active=True)
    _make_temporal_due(runtime, session["id"])

    result = await runtime.temporal.run_due()

    assert result is not None
    assert result["decision"]["attentionGate"]["decision"] == "think"
    assert result["decision"]["action"] == "wait"
    assert result["emittedTurns"] == []
    assert brain.calls == 1
    with runtime.database.connect() as connection:
        note = connection.execute(
            """
            SELECT content FROM temporal_working_notes
            WHERE session_id = ?
            """,
            (session["id"],),
        ).fetchone()
        timer = connection.execute(
            """
            SELECT trigger_kind FROM temporal_activations
            WHERE session_id = ? AND status = 'queued'
            """,
            (session["id"],),
        ).fetchone()
    assert note["content"] == "A bounded private thought for the next wake."
    assert timer["trigger_kind"] == "timer"
    statistics = runtime.temporal.inspection(session["id"])[
        "currentSessionGateStatistics"
    ]
    assert statistics["deepSeekThinkDecisions"] == 1
    assert statistics["silentReflections"] == 1


@pytest.mark.asyncio
async def test_deepseek_gate_error_is_exposed_without_calling_primary(runtime) -> None:
    class Gate:
        configured = True
        model = "deepseek-v4-flash"

        async def consider(self, *, attention_context):
            raise RuntimeError("temporal gate diagnostic failure")

    class Brain:
        model = "glm-5.2"
        calls = 0

        async def complete_json(self, messages, schema_hint, **options):
            self.calls += 1
            raise AssertionError("A failed gate must not call the primary brain.")

    brain = Brain()
    runtime.settings.brain_mode = "glm"
    runtime.settings.temporal_presence_wake_seconds = 0
    runtime.temporal.temporal_gate = Gate()
    runtime.temporal.brain = brain
    session = _start(runtime)
    runtime.sessions.add_turn(session["id"], "user", "A quiet ending.")
    runtime.temporal.set_presence(session["id"], active=True)
    _make_temporal_due(runtime, session["id"])

    result = await runtime.temporal.run_due()

    assert result is not None
    assert result["status"] == "error"
    assert result["decision"]["attentionGate"]["decision"] == "error"
    assert result["error"] == "temporal gate diagnostic failure"
    assert brain.calls == 0
    statistics = runtime.temporal.inspection(session["id"])[
        "currentSessionGateStatistics"
    ]
    assert statistics["deepSeekErrors"] == 1
    assert statistics["spokenActivations"] == 0


def test_presence_open_waits_for_recent_activity_to_become_inactive(runtime) -> None:
    runtime.settings.temporal_presence_wake_seconds = 0
    runtime.app_settings.set("temporal_followup_wake_seconds", 30)
    session = _start(runtime)
    latest = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "A just-completed response.",
    )

    runtime.temporal.set_presence(session["id"], active=True)

    with runtime.database.connect() as connection:
        activation = connection.execute(
            """
            SELECT trigger_ref, due_at, input_json
            FROM temporal_activations
            WHERE session_id = ? AND status = 'queued'
            """,
            (session["id"],),
        ).fetchone()
        stored_turn = connection.execute(
            "SELECT created_at FROM transcript_turns WHERE id = ?",
            (latest["id"],),
        ).fetchone()
    due_at = runtime.temporal._parse_timestamp(activation["due_at"])
    latest_at = runtime.temporal._parse_timestamp(stored_turn["created_at"])

    assert activation["trigger_ref"] == latest["id"]
    assert json.loads(activation["input_json"])["activityAware"] is True
    assert due_at is not None
    assert latest_at is not None
    assert (due_at - latest_at).total_seconds() >= 30
    controls = runtime.temporal.controls()
    assert controls["scheduling"]["localDueScanSeconds"] == 1.0
    assert "does not call DeepSeek again" in controls["meaning"]["presenceReopen"]


@pytest.mark.asyncio
async def test_presence_reopen_considers_old_or_changed_activity_once(runtime) -> None:
    class Gate:
        configured = True
        model = "deepseek-v4-flash"
        calls = 0

        async def consider(self, *, attention_context):
            self.calls += 1
            return {
                "decision": "wait",
                "wakeScore": 0.1,
                "suggestedNextWakeSeconds": None,
                "confidence": 0.9,
                "reasonCodes": ["nothing_new"],
                "reason": "No contribution is useful.",
                "providerUsage": None,
                "providerRequestId": f"presence-aware-{self.calls}",
                "providerModel": self.model,
            }

    gate = Gate()
    runtime.settings.brain_mode = "glm"
    runtime.settings.temporal_presence_wake_seconds = 0
    runtime.temporal.temporal_gate = gate
    session = _start(runtime)
    first = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "An old, unconsidered response.",
    )
    with runtime.database.transaction() as connection:
        connection.execute(
            "UPDATE transcript_turns SET created_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00Z", first["id"]),
        )

    runtime.temporal.set_presence(session["id"], active=True)
    first_result = await runtime.temporal.run_due()

    assert first_result is not None
    assert first_result["decision"]["attentionGate"]["decision"] == "wait"
    assert gate.calls == 1

    runtime.temporal.set_presence(session["id"], active=False)
    reopened = runtime.temporal.set_presence(session["id"], active=True)

    assert reopened["nextWakeAt"] is None
    assert gate.calls == 1
    with runtime.database.connect() as connection:
        queued_after_reopen = connection.execute(
            """
            SELECT COUNT(*)
            FROM temporal_activations
            WHERE session_id = ? AND status = 'queued'
            """,
            (session["id"],),
        ).fetchone()[0]
    assert queued_after_reopen == 0

    runtime.temporal.set_presence(session["id"], active=False)
    changed = runtime.sessions.add_turn(
        session["id"],
        "user",
        "New activity changes the latest-turn identity.",
    )
    with runtime.database.transaction() as connection:
        connection.execute(
            "UPDATE transcript_turns SET created_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00Z", changed["id"]),
        )
    runtime.temporal.set_presence(session["id"], active=True)

    with runtime.database.connect() as connection:
        queued = connection.execute(
            """
            SELECT trigger_ref
            FROM temporal_activations
            WHERE session_id = ? AND status = 'queued'
            """,
            (session["id"],),
        ).fetchone()
    assert queued["trigger_ref"] == changed["id"]

    second_result = await runtime.temporal.run_due()

    assert second_result is not None
    assert second_result["decision"]["attentionGate"]["decision"] == "wait"
    assert gate.calls == 2


def test_due_presence_waits_for_active_evi_generation_and_delivery(runtime) -> None:
    runtime.settings.temporal_presence_wake_seconds = 0
    session = _start(runtime)
    runtime.sessions.add_turn(session["id"], "user", "A voice turn is arriving.")
    runtime.temporal.set_presence(session["id"], active=True)
    _make_temporal_due(runtime, session["id"])
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            INSERT INTO evi_clm_calls(
                id, session_id, request_fingerprint, status,
                prosody_json, created_at
            ) VALUES (
                'evi_active_generation', ?, 'active-generation',
                'streaming', '{}', ?
            )
            """,
            (session["id"], session["startedAt"]),
        )

    assert runtime.temporal._claim_due() is None
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            UPDATE evi_clm_calls
            SET status = 'complete'
            WHERE id = 'evi_active_generation'
            """
        )
    runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Hume has not finished playing this.",
        delivery_state="pending",
        heard_through=0,
        trigger_kind="user_turn",
    )

    assert runtime.temporal._claim_due() is None
