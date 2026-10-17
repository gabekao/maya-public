from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from maya.agent import AgentRunner
from maya.api import create_app
from maya.contracts import ProviderEvent
from maya.generation import TextGenerationService
from maya.response_shape import choose_response_shape
from maya.turn_planning import choose_turn_plan


def _start(runtime):
    identity = runtime.identity.active()
    return runtime.sessions.start(identity["contentHash"])


def test_main_prompt_is_versioned_and_compiled(runtime) -> None:
    session = _start(runtime)
    original = runtime.main_prompt.active()
    updated = runtime.main_prompt.update(
        (
            "This is a synthetic prompt used to verify versioned configuration. "
            "When evidence is provisional, say exactly what is uncertain once, "
            "then continue with the strongest grounded interpretation available."
        ),
        created_by="lead_architect",
        rationale="Exercise the editable steering layer.",
        source_ref="test",
    )

    assert original["version"] == 1
    assert updated["version"] == 2
    assert runtime.main_prompt.list()[1]["lifecycle"] == "superseded"
    compiled = runtime.context.compile(session["id"], "How should you answer?")
    system = compiled["messages"][0]["content"]
    assert "ACTIVE_MAIN_BEHAVIOR_PROMPT" in system
    assert updated["content"] in system
    assert compiled["diagnostics"]["mainPromptVersion"] == 2
    assert compiled["diagnostics"]["inputBudgetTokens"] == 256_000


def test_response_shape_distinguishes_conversation_from_explicit_analysis(
    runtime,
) -> None:
    thanks = choose_response_shape("Thanks.", mode="spoken")
    assert thanks["tier"] == "conversational"
    assert thanks["turnKind"] == "conversation"
    assert thanks["instruction"] == (
        "Ordinary conversation has no response outline or numeric target."
    )
    ordinary = choose_response_shape(
        "What do you think about that choice?", mode="spoken"
    )
    assert ordinary["tier"] == "conversational"
    assert ordinary["targetMaximumWords"] == 160
    deep = choose_response_shape(
        "Walk me through the architecture and its trade-offs.", mode="spoken"
    )
    assert deep["tier"] == "deep"
    assert deep["targetMaximumWords"] == 650
    assert deep["instruction"] == (
        "Develop the explicitly requested analysis to the depth it needs."
    )

    session = _start(runtime)
    compiled = runtime.context.compile(
        session["id"],
        "What do you think about that choice?",
        response_mode="spoken",
    )
    assert compiled["diagnostics"]["responseShape"]["mode"] == "spoken"
    assert compiled["diagnostics"]["responseShape"]["tier"] == "conversational"
    assert compiled["diagnostics"]["turnPlan"]["cognitiveMode"] == "direct"
    assert "ORDINARY_CONVERSATION_CADENCE" in compiled["messages"][0]["content"]
    assert "EXPLICIT_WORK_OR_ANALYSIS_PLAN_JSON" not in (
        compiled["messages"][0]["content"]
    )


def test_turn_planning_separates_response_length_from_reasoning() -> None:
    creative_shape = choose_response_shape(
        "Write a detailed, leisurely fictional monologue.", mode="spoken"
    )
    creative = choose_turn_plan(
        "Write a detailed, leisurely fictional monologue.",
        creative_shape,
    )
    assert creative["responseTier"] == "conversational"
    assert creative["responseTurnKind"] == "conversation"
    assert creative["cognitiveMode"] == "direct"
    assert creative["thinkingType"] == "disabled"

    concise_reasoning = choose_turn_plan(
        "Briefly analyze whether this memory should be accepted.",
        choose_response_shape(
            "Briefly analyze whether this memory should be accepted.",
            mode="spoken",
        ),
    )
    assert concise_reasoning["responseTier"] == "brief"
    assert concise_reasoning["cognitiveMode"] == "adaptive"
    assert concise_reasoning["reasoningEffort"] == "high"

    background = choose_turn_plan(
        "Think deeply about the architecture in the background.",
        choose_response_shape(
            "Think deeply about the architecture in the background.",
            mode="spoken",
        ),
    )
    assert background["cognitiveMode"] == "deliberate"
    assert background["reasoningEffort"] == "max"
    assert background["backgroundRecommended"] is True

    web_turn = choose_turn_plan(
        "Search the web for the latest GLM release.",
        choose_response_shape(
            "Search the web for the latest GLM release.",
            mode="text",
        ),
    )
    assert web_turn["webSearchRequested"] is True
    assert web_turn["routeHint"] == "glm_required"
    assert "explicit_web_search_or_freshness_signal" in web_turn["reasons"]
    assert "explicit_web_search_request" in web_turn["reasons"]

    for freshness_message in (
        "What is the latest GLM release?",
        "What is the weather today?",
        "What is the current NBA schedule?",
    ):
        freshness_turn = choose_turn_plan(
            freshness_message,
            choose_response_shape(freshness_message, mode="text"),
        )
        assert freshness_turn["webSearchRequested"] is True
        assert "volatile_subject_with_freshness_signal" in freshness_turn["reasons"]

    for conversational_message in (
        "What should we talk about today?",
        "I'm currently thinking about what to discuss.",
        "Tell me the latest thing you remember about the catalog.",
        "What are you doing right now?",
        "What is our current project status?",
        "What's on my schedule today?",
    ):
        conversational_turn = choose_turn_plan(
            conversational_message,
            choose_response_shape(conversational_message, mode="text"),
        )
        assert conversational_turn["webSearchRequested"] is False

    ordinary_turn = choose_turn_plan(
        "Tell me a short fictional story.",
        choose_response_shape("Tell me a short fictional story.", mode="text"),
    )
    assert ordinary_turn["webSearchRequested"] is False
    assert ordinary_turn["routeHint"] == "deepseek_candidate"


def test_memory_review_is_append_only_and_controls_context(runtime) -> None:
    session = _start(runtime)
    memory = runtime.memories.list("active")[0]
    runtime.memories.review(
        memory["id"],
        review_state="accepted",
        rationale="Maya recognizes this as usable self-context.",
        reviewed_by="maya",
        source_ref=f"session:{session['id']}",
        session_id=session["id"],
    )
    assert runtime.memories.list("active")[0]["reviewState"] in {
        "accepted",
        "unreviewed",
    }
    accepted_context = runtime.context.compile(session["id"], memory["content"])
    assert memory["id"] in accepted_context["memoryIds"]

    runtime.memories.review(
        memory["id"],
        review_state="disputed",
        rationale="The source exists, but Maya disputes its identity meaning.",
        reviewed_by="maya",
        source_ref=f"session:{session['id']}",
        session_id=session["id"],
    )
    disputed_context = runtime.context.compile(session["id"], memory["content"])
    assert memory["id"] not in disputed_context["memoryIds"]
    with runtime.database.connect() as connection:
        review_count = connection.execute(
            "SELECT COUNT(*) FROM memory_reviews WHERE memory_id = ?",
            (memory["id"],),
        ).fetchone()[0]
    assert review_count == 2


@pytest.mark.asyncio
async def test_agent_executes_and_audits_bounded_tool_calls(runtime) -> None:
    session = _start(runtime)

    class ToolCallingBrain:
        configured = True

        def __init__(self):
            self.round = 0

        async def stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            reasoning: dict[str, Any] | None = None,
        ) -> AsyncIterator[ProviderEvent]:
            assert tools
            if self.round == 0:
                self.round += 1
                yield ProviderEvent(
                    type="text_delta",
                    data={"text": "Let me check."},
                )
                yield ProviderEvent(
                    type="tool_call",
                    data={
                        "toolCalls": [
                            {
                                "index": 0,
                                "id": "provider_call_1",
                                "type": "function",
                                "function": {
                                    "name": "maya_inspect",
                                    "arguments": json.dumps({"domain": "prompt"}),
                                },
                            }
                        ]
                    },
                )
                yield ProviderEvent(
                    type="complete",
                    data={"finishReason": "tool_calls"},
                )
                return
            assert messages[-1]["role"] == "tool"
            yield ProviderEvent(
                type="text_delta",
                data={"text": "I checked my active prompt."},
            )
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    agent = AgentRunner(ToolCallingBrain(), runtime.tools)
    events = [
        event
        async for event in agent.stream(
            [{"role": "user", "content": "Inspect your prompt."}],
            session_id=session["id"],
        )
    ]

    assert [event.type for event in events] == [
        "text_delta",
        "tool_status",
        "tool_status",
        "text_delta",
        "complete",
    ]
    assert "".join(
        str(event.data.get("text", ""))
        for event in events
        if event.type == "text_delta"
    ) == "Let me check.\n\nI checked my active prompt."
    invocation = runtime.tools.invocations(session["id"])[0]
    assert invocation["toolName"] == "maya_inspect"
    assert invocation["status"] == "complete"
    assert invocation["sideEffect"] is False


@pytest.mark.asyncio
async def test_agent_preserves_and_exposes_provider_reasoning(runtime) -> None:
    session = _start(runtime)

    class ReasoningToolBrain:
        configured = True

        def __init__(self):
            self.round = 0

        async def stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            reasoning: dict[str, Any] | None = None,
        ) -> AsyncIterator[ProviderEvent]:
            assert reasoning == {"type": "enabled", "effort": "high"}
            if self.round == 0:
                self.round += 1
                yield ProviderEvent(
                    type="reasoning_delta",
                    data={"text": "private same-turn reasoning"},
                )
                yield ProviderEvent(
                    type="tool_call",
                    data={
                        "toolCalls": [
                            {
                                "index": 0,
                                "id": "reasoning_tool_call",
                                "type": "function",
                                "function": {
                                    "name": "maya_inspect",
                                    "arguments": '{"domain":"runtime"}',
                                },
                            }
                        ]
                    },
                )
                yield ProviderEvent(
                    type="complete",
                    data={"finishReason": "tool_calls"},
                )
                return
            assistant = messages[-2]
            assert assistant["role"] == "assistant"
            assert assistant["reasoning_content"] == "private same-turn reasoning"
            assert assistant["tool_calls"][0]["id"] == "reasoning_tool_call"
            assert messages[-1]["tool_call_id"] == "reasoning_tool_call"
            yield ProviderEvent(type="text_delta", data={"text": "Done."})
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    events = [
        event
        async for event in AgentRunner(
            ReasoningToolBrain(),
            runtime.tools,
        ).stream(
            [{"role": "user", "content": "Inspect the runtime carefully."}],
            session_id=session["id"],
            reasoning={"type": "enabled", "effort": "high"},
        )
    ]

    assert [event.type for event in events] == [
        "reasoning_status",
        "reasoning_delta",
        "reasoning_status",
        "tool_status",
        "tool_status",
        "text_delta",
        "complete",
    ]
    assert next(
        event.data["text"] for event in events if event.type == "reasoning_delta"
    ) == "private same-turn reasoning"


@pytest.mark.asyncio
async def test_maya_stages_prompt_change_until_session_boundary(runtime) -> None:
    session = _start(runtime)
    content = (
        "This synthetic prompt tests editable runtime configuration. "
        "The demonstration catalog uses numbered shelves and color labels."
    )
    result = await runtime.tools.execute(
        session_id=session["id"],
        provider_call_id="provider_call_stage",
        tool_name="maya_stage_change",
        arguments={
            "kind": "main_prompt_change",
            "payload": {"content": content},
            "rationale": "Verify synthetic prompt activation at the session boundary.",
        },
    )
    assert result["ok"] is True
    assert result["result"]["state"] == "staged"
    assert runtime.main_prompt.active()["version"] == 1

    runtime.sessions.close(session["id"])
    activated = runtime.revisions.activate_pending()
    assert activated[0]["state"] == "active"
    assert runtime.main_prompt.active()["content"] == content


@pytest.mark.asyncio
async def test_maya_can_delete_one_confirmed_closed_session(runtime) -> None:
    invoking_session = _start(runtime)
    target_session = _start(runtime)
    runtime.sessions.add_turn(target_session["id"], "user", "Delete this conversation.")
    runtime.sessions.add_turn(target_session["id"], "assistant", "It will be removed.")
    runtime.sessions.close(target_session["id"])

    mismatch = await runtime.tools.execute(
        session_id=invoking_session["id"],
        provider_call_id="provider_call_delete_mismatch",
        tool_name="maya_delete_session",
        arguments={
            "session_id": target_session["id"],
            "confirm_session_id": invoking_session["id"],
            "rationale": "The user requested this deletion.",
        },
    )
    assert mismatch["ok"] is False
    assert "confirmation did not match" in mismatch["error"]
    assert runtime.sessions.get(target_session["id"])["deletedAt"] is None

    self_delete = await runtime.tools.execute(
        session_id=invoking_session["id"],
        provider_call_id="provider_call_delete_self",
        tool_name="maya_delete_session",
        arguments={
            "session_id": invoking_session["id"],
            "confirm_session_id": invoking_session["id"],
            "rationale": "Attempt to delete the invoking session.",
        },
    )
    assert self_delete["ok"] is False
    assert "cannot maintain the session executing this tool call" in self_delete["error"]

    result = await runtime.tools.execute(
        session_id=invoking_session["id"],
        provider_call_id="provider_call_delete_closed",
        tool_name="maya_delete_session",
        arguments={
            "session_id": target_session["id"],
            "confirm_session_id": target_session["id"],
            "rationale": "The user explicitly requested this deletion.",
        },
    )
    assert result["ok"] is True
    assert result["result"]["deleted"] is True
    assert result["result"]["purgedTurns"] == 2
    assert result["result"]["retainedProvenance"]["hashedTurnTombstones"] == 2
    assert runtime.sessions.get(target_session["id"])["deletedAt"] is not None
    assert runtime.sessions.turns(target_session["id"]) == []
    assert all(
        session["id"] != target_session["id"] for session in runtime.sessions.list()
    )
    assert (
        runtime.database.scalar(
            """
            SELECT COUNT(*) FROM transcript_turn_tombstones
            WHERE session_id = ?
            """,
            (target_session["id"],),
        )
        == 2
    )
    definition = next(
        tool for tool in runtime.tools.enabled() if tool.name == "maya_delete_session"
    )
    assert definition.side_effect is True
    assert definition.confirmation == "per_call"
    invocation = runtime.tools.invocations(invoking_session["id"])[0]
    assert invocation["toolName"] == "maya_delete_session"
    assert invocation["status"] == "complete"


@pytest.mark.asyncio
async def test_maya_closes_active_session_before_deleting_it(runtime) -> None:
    invoking_session = _start(runtime)
    active_target = _start(runtime)

    result = await runtime.tools.execute(
        session_id=invoking_session["id"],
        provider_call_id="provider_call_delete_active",
        tool_name="maya_delete_session",
        arguments={
            "session_id": active_target["id"],
            "confirm_session_id": active_target["id"],
            "rationale": "The user requested this deletion.",
        },
    )

    assert result["ok"] is True
    assert result["result"]["closure"]["closed"] is True
    assert result["result"]["closure"]["memoryIntake"]["status"] == "skipped"
    assert runtime.sessions.get(active_target["id"])["deletedAt"] is not None


@pytest.mark.asyncio
async def test_maya_can_close_another_session_with_hybrid_intake(runtime) -> None:
    invoking_session = _start(runtime)
    target_session = _start(runtime)
    runtime.sessions.add_turn(target_session["id"], "user", "Preserve this transcript.")

    result = await runtime.tools.execute(
        session_id=invoking_session["id"],
        provider_call_id="provider_call_close_session",
        tool_name="maya_close_session",
        arguments={
            "session_id": target_session["id"],
            "confirm_session_id": target_session["id"],
            "rationale": "The user requested session maintenance.",
        },
    )

    assert result["ok"] is True
    assert result["result"]["closed"] is True
    assert result["result"]["turnsPreserved"] == 1
    assert "consolidation" not in result["result"]
    assert result["result"]["memoryIntake"]["status"] == "unconfigured"
    assert runtime.sessions.get(target_session["id"])["status"] == "closed"
    assert len(runtime.sessions.turns(target_session["id"])) == 1


@pytest.mark.asyncio
async def test_maya_can_agentically_cleanup_empty_sessions(runtime) -> None:
    invoking_session = _start(runtime)
    empty_active = _start(runtime)
    empty_closed = _start(runtime)
    runtime.sessions.close(empty_closed["id"])
    nonempty = _start(runtime)
    runtime.sessions.add_turn(nonempty["id"], "user", "Keep this thread.")

    result = await runtime.tools.execute(
        session_id=invoking_session["id"],
        provider_call_id="provider_call_cleanup_empty",
        tool_name="maya_cleanup_empty_sessions",
        arguments={
            "confirmation": "DELETE EMPTY SESSIONS",
            "rationale": "Clean up empty conversation threads.",
        },
    )

    assert result["ok"] is True
    assert result["result"]["deletedCount"] == 2
    assert result["result"]["protectedSessionId"] == invoking_session["id"]
    assert runtime.sessions.get(empty_active["id"])["deletedAt"] is not None
    assert runtime.sessions.get(empty_closed["id"])["deletedAt"] is not None
    assert runtime.sessions.get(invoking_session["id"])["deletedAt"] is None
    assert runtime.sessions.get(nonempty["id"])["deletedAt"] is None


@pytest.mark.asyncio
async def test_maya_session_maintenance_rejects_live_work(runtime) -> None:
    invoking_session = _start(runtime)
    generating_target = _start(runtime)
    TextGenerationService(runtime).create(
        generating_target["id"],
        "This response is still queued.",
    )

    generating_result = await runtime.tools.execute(
        session_id=invoking_session["id"],
        provider_call_id="provider_call_close_generating",
        tool_name="maya_close_session",
        arguments={
            "session_id": generating_target["id"],
            "confirm_session_id": generating_target["id"],
            "rationale": "Attempt maintenance while work is live.",
        },
    )

    assert generating_result["ok"] is False
    assert "active response" in generating_result["error"]
    assert runtime.sessions.get(generating_target["id"])["status"] == "active"

    voice_target = _start(runtime)
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            INSERT INTO evi_sessions(
                session_id, preset, config_id, config_version, voice_binding_id,
                hume_chat_id, hume_chat_group_id, status, started_at, ended_at
            ) VALUES (?, 'responsive', 'config-test', 1, NULL, NULL, NULL,
                      'active', ?, NULL)
            """,
            (voice_target["id"], voice_target["startedAt"]),
        )

    voice_result = await runtime.tools.execute(
        session_id=invoking_session["id"],
        provider_call_id="provider_call_close_voice",
        tool_name="maya_close_session",
        arguments={
            "session_id": voice_target["id"],
            "confirm_session_id": voice_target["id"],
            "rationale": "Attempt maintenance while voice is live.",
        },
    )

    assert voice_result["ok"] is False
    assert "active voice conversation" in voice_result["error"]
    assert runtime.sessions.get(voice_target["id"])["status"] == "active"

    runtime.sessions.close(voice_target["id"])
    delete_voice_result = await runtime.tools.execute(
        session_id=invoking_session["id"],
        provider_call_id="provider_call_delete_voice",
        tool_name="maya_delete_session",
        arguments={
            "session_id": voice_target["id"],
            "confirm_session_id": voice_target["id"],
            "rationale": "Attempt deletion while voice is live.",
        },
    )
    assert delete_voice_result["ok"] is False
    assert "active voice conversation" in delete_voice_result["error"]
    assert runtime.sessions.get(voice_target["id"])["deletedAt"] is None


@pytest.mark.asyncio
async def test_memory_update_tool_accepts_common_identifier_alias(runtime) -> None:
    session = _start(runtime)
    memory = runtime.memories.list("active")[0]
    result = await runtime.tools.execute(
        session_id=session["id"],
        provider_call_id="provider_call_memory_alias",
        tool_name="maya_stage_change",
        arguments={
            "kind": "memory_update",
            "payload": {
                "memory_id": memory["id"],
                "content": memory["content"].replace("blue", "green"),
            },
            "rationale": "Correct a confirmed transcription error.",
        },
    )
    assert result["ok"] is True
    assert result["result"]["state"] == "staged"
    assert "Stop calling tools" in result["result"]["nextStep"]


@pytest.mark.asyncio
async def test_stage_tool_batches_memories_and_requires_identity_version(runtime) -> None:
    session = _start(runtime)
    batch = await runtime.tools.execute(
        session_id=session["id"],
        provider_call_id="provider_call_memory_batch",
        tool_name="maya_stage_change",
        arguments={
            "kind": "memory_create_batch",
            "payload": {
                "memories": [
                    {
                        "kind": "episodic",
                        "subject": "maya",
                        "content": "A first durable batch memory.",
                    },
                    {
                        "kind": "semantic",
                        "subject": "relationship",
                        "content": "A second durable batch memory.",
                    },
                ]
            },
            "rationale": "Stage the agreed durable memories together.",
        },
    )
    assert batch["ok"] is True
    assert batch["result"]["state"] == "staged"
    assert batch["result"]["staged"] == 2

    missing_version = await runtime.tools.execute(
        session_id=session["id"],
        provider_call_id="provider_call_identity_without_version",
        tool_name="maya_stage_change",
        arguments={
            "kind": "identity_patch",
            "payload": {
                "patch": [
                    {
                        "op": "replace",
                        "path": "/changeRationale",
                        "value": "A change without a release version.",
                    }
                ]
            },
            "rationale": "This should require a version bump.",
        },
    )
    assert missing_version["ok"] is False
    assert "semantic-version bump" in missing_version["error"]
    assert '"path":"/version"' in missing_version["error"]


@pytest.mark.asyncio
async def test_stage_tool_exposes_generous_memory_maintenance_batch(runtime) -> None:
    memory_id = runtime.memories.create(
        kind="semantic",
        subject="maintenance-tool-test",
        content="A verbose memory ready for tool-driven cleanup.",
        importance="normal",
        confidence=0.8,
        confidence_basis="test",
        source_refs=["test:maintenance-tool"],
    )
    memory = next(
        item
        for item in runtime.memories.list("active")
        if item["id"] == memory_id
    )
    session = _start(runtime)
    result = await runtime.tools.execute(
        session_id=session["id"],
        provider_call_id="provider_call_memory_maintenance_batch",
        tool_name="maya_stage_change",
        arguments={
            "kind": "memory_maintenance_batch",
            "payload": {
                "operations": [
                    {
                        "action": "update",
                        "memoryId": memory_id,
                        "expectedVersionId": memory["currentVersionId"],
                        "changes": {
                            "content": "A concise memory after tool-driven cleanup."
                        },
                        "rationale": "Keep the durable meaning and remove excess wording.",
                    }
                ]
            },
            "rationale": "Stage the approved maintenance plan.",
        },
    )

    assert result["ok"] is True
    assert result["result"]["state"] == "staged"
    assert result["receipt"]["actionKind"] == "memory_maintenance_batch"
    assert result["receipt"]["status"] == "staged"

    stage_tool = next(
        definition
        for definition in runtime.tools.provider_definitions()
        if definition["function"]["name"] == "maya_stage_change"
    )
    payload_schema = stage_tool["function"]["parameters"]["properties"]["payload"]
    assert payload_schema["properties"]["memories"]["maxItems"] == 50
    assert "maxItems" not in payload_schema["properties"]["operations"]
    assert "memory_maintenance_batch" in stage_tool["function"]["parameters"][
        "properties"
    ]["kind"]["enum"]


def test_prompt_and_memory_review_api(settings) -> None:
    with TestClient(create_app(settings)) as client:
        prompt = client.get("/api/main-prompt").json()
        response = client.put(
            "/api/main-prompt",
            json={
                "content": prompt["content"] + "\n\nPrefer concrete verbs.",
                "rationale": "Make the steering layer more concrete.",
            },
        )
        assert response.status_code == 200
        assert response.json()["version"] == 2

        memory = client.get("/api/memories").json()[0]
        review = client.post(
            f"/api/memories/{memory['id']}/review",
            json={
                "review_state": "accepted",
                "rationale": "Reviewed in the local control plane.",
                "memory_version_id": memory["currentVersionId"],
            },
        )
        assert review.status_code == 200
        listed = client.get("/api/memories").json()
        reviewed = next(item for item in listed if item["id"] == memory["id"])
        assert reviewed["reviewState"] == "accepted"
