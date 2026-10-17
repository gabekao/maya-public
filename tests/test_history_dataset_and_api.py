from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from maya.api import create_app
from maya.config import Settings
from maya.contracts import ProviderEvent
from maya.generation import TextGenerationService
from maya.providers.brain import GLMBrainProvider, MockBrainProvider, build_brain_provider
from maya.providers.speech import SynthesizedAudio
from maya.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]


def test_historical_import_deduplicates_and_stays_quarantined(runtime: Runtime) -> None:
    content = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "A historical user turn."},
                {"role": "assistant", "content": "A historical Maya turn."},
            ]
        }
    ).encode()
    first = runtime.history.import_bytes(
        file_name="history.json",
        content=content,
        title="History sample",
        participants=["user", "Maya"],
    )
    second = runtime.history.import_bytes(
        file_name="renamed.json",
        content=content,
    )
    assert first["lifecycle"] == "quarantined"
    assert first["segments"] == 2
    assert second["deduplicated"] is True
    assert second["sourceId"] == first["sourceId"]
    assert len(runtime.history.segments(first["sourceId"])) == 2


def test_conversations_list_resume_and_continue_without_copying_turns(
    runtime: Runtime,
) -> None:
    identity_hash = runtime.identity.active()["contentHash"]
    parent = runtime.sessions.start(identity_hash)
    runtime.sessions.add_turn(parent["id"], "user", "A conversation worth resuming.")
    runtime.sessions.add_turn(parent["id"], "assistant", "It remains available.")

    listed = runtime.sessions.list()
    assert listed[0]["id"] == parent["id"]
    assert listed[0]["status"] == "active"
    assert listed[0]["title"] == "A conversation worth resuming."

    runtime.sessions.close(parent["id"])
    child = runtime.sessions.start(
        identity_hash,
        continued_from_session_id=parent["id"],
    )
    inherited = runtime.sessions.context_turns(child["id"])

    assert child["continuedFromSessionId"] == parent["id"]
    assert [turn["content"] for turn in inherited] == [
        "A conversation worth resuming.",
        "It remains available.",
    ]
    assert runtime.sessions.turns(child["id"]) == []

    assert runtime.sessions.delete_transcript(parent["id"]) == 2
    assert all(item["id"] != parent["id"] for item in runtime.sessions.list())
    assert (
        runtime.database.scalar(
            """
            SELECT COUNT(*) FROM transcript_turn_tombstones
            WHERE session_id = ?
            """,
            (parent["id"],),
        )
        == 2
    )


@pytest.mark.asyncio
async def test_text_generation_survives_a_detached_subscriber(runtime: Runtime) -> None:
    class SlowReasoningBrain:
        configured = True

        async def stream(self, messages, tools=None, reasoning=None):
            yield ProviderEvent(type="reasoning_delta", data={"text": "Check context."})
            await asyncio.sleep(0.01)
            yield ProviderEvent(type="text_delta", data={"text": "Still here."})
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    runtime.agent.brain = SlowReasoningBrain()
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(session["id"], "Please analyze this.")
    task = asyncio.create_task(service.run(job["id"]))

    first_subscription = service.events(job["id"])
    assert "job_started" in await anext(first_subscription)
    await first_subscription.aclose()
    await task

    replay = [frame async for frame in service.events(job["id"])]
    assert any("reasoning_delta" in frame and "Check context." in frame for frame in replay)
    assert any("text_delta" in frame and "Still here." in frame for frame in replay)
    assert runtime.sessions.turns(session["id"])[-1]["reasoningContent"] == "Check context."


@pytest.mark.asyncio
async def test_text_web_search_sources_persist_replay_and_delete_with_session(
    runtime: Runtime,
) -> None:
    class RetrievalBrain:
        configured = True
        supports_web_search = True

        def __init__(self):
            self.web_search = None
            self.tools = None

        async def stream(
            self,
            messages,
            tools=None,
            reasoning=None,
            web_search=None,
        ):
            self.web_search = web_search
            self.tools = tools
            if web_search:
                yield ProviderEvent(
                    type="web_search_results",
                    data={
                        "results": [
                            {
                                "refer": "ref_1",
                                "title": "Current release",
                                "link": "https://example.com/releases/current",
                                "media": "Example",
                                "publish_date": "2026-08-01",
                                "content": "The current release is documented here.",
                                "provider_extra": {"preserved": True},
                            }
                        ]
                    },
                )
            yield ProviderEvent(
                type="text_delta",
                data={"text": "The current release is documented here [ref_1]."},
            )
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    brain = RetrievalBrain()
    runtime.agent.brain = brain
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(session["id"], "Search the web for the latest release.")
    await service.run(job["id"])

    assert brain.web_search["enable"] is True
    assert brain.web_search["search_engine"] == "search-prime"
    assert brain.tools is None
    stored_job = service.get(job["id"])
    assert stored_job["sources"][0]["reference"] == "ref_1"
    assert stored_job["sources"][0]["url"] == (
        "https://example.com/releases/current"
    )
    replay = [frame async for frame in service.events(job["id"])]
    assert any('"type": "web_sources"' in frame for frame in replay)
    assistant_turn = runtime.sessions.turns(session["id"])[-1]
    assert assistant_turn["content"].endswith("[ref_1].")
    assert assistant_turn["sources"] == stored_job["sources"]
    raw = runtime.database.scalar(
        """
        SELECT raw_json FROM web_retrieval_sources
        WHERE generation_job_id = ?
        """,
        (job["id"],),
    )
    assert '"provider_extra": {"preserved": true}' in str(raw)

    runtime.settings.zai_web_search_enabled = False
    disabled_job = service.create(
        session["id"],
        "Search the web for the latest release again.",
    )
    await service.run(disabled_job["id"])
    assert brain.web_search is None
    assert service.get(disabled_job["id"])["sources"] == []

    runtime.sessions.close(session["id"])
    runtime.sessions.delete_transcript(session["id"])
    assert (
        runtime.database.scalar(
            "SELECT COUNT(*) FROM web_retrieval_sources WHERE session_id = ?",
            (session["id"],),
        )
        == 0
    )


@pytest.mark.asyncio
async def test_deepseek_text_generation_events_and_turns_expose_authorship(
    runtime: Runtime,
) -> None:
    class DeepSeekCognition:
        async def route_turn(self, *, compiled, **kwargs):
            return {
                "authorProvider": "deepseek",
                "authorModel": "deepseek-v4-flash",
                "answer": "A short fast-path answer.",
                "turnPlan": {
                    **compiled["turnPlan"],
                    "selectedProvider": "deepseek",
                    "selectedModel": "deepseek-v4-flash",
                },
            }

    runtime.cognition = DeepSeekCognition()
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(session["id"], "Hey.")
    await service.run(job["id"])

    frames = [
        json.loads(frame.removeprefix("data: ").strip())
        async for frame in service.events(job["id"])
    ]
    assistant_event = next(
        frame for frame in frames if frame["type"] == "assistant_turn"
    )
    assert assistant_event["data"]["authorProvider"] == "deepseek"
    assert assistant_event["data"]["authorModel"] == "deepseek-v4-flash"
    turn = runtime.sessions.turns(session["id"])[-1]
    assert assistant_event["data"]["createdAt"] == turn["createdAt"]
    assert turn["authorProvider"] == "deepseek"
    assert turn["authorModel"] == "deepseek-v4-flash"


@pytest.mark.asyncio
async def test_selected_deepseek_brain_is_snapshotted_and_authors_full_turn(
    runtime: Runtime,
) -> None:
    class FullDeepSeekBrain:
        configured = True

        async def stream(self, messages, tools=None, reasoning=None):
            assert any(message["role"] == "user" for message in messages)
            yield ProviderEvent(
                type="text_delta",
                data={"text": "Full DeepSeek conversation answer."},
            )
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    runtime.settings.brain_mode = "deepseek"
    runtime.conversation_agents["deepseek"].brain = FullDeepSeekBrain()
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"],
        conversation_brain="deepseek",
    )
    service = TextGenerationService(runtime)
    job = service.create(session["id"], "Use the selected model.")
    runtime.sessions.set_conversation_brain(session["id"], "glm")
    await service.run(job["id"])

    stored_job = service.get(job["id"])
    assert stored_job["conversationBrain"] == "deepseek"
    assert stored_job["authorProvider"] == "deepseek"
    assert stored_job["authorModel"] == "deepseek-v4-flash"
    turn = runtime.sessions.turns(session["id"])[-1]
    assert turn["content"] == "Full DeepSeek conversation answer."
    assert turn["authorProvider"] == "deepseek"
    assert runtime.sessions.get(session["id"])["conversationBrain"] == "glm"


def test_dataset_export_preserves_lineage_and_excludes_memories(runtime: Runtime) -> None:
    source_ref = "history:source-a#segment:1"
    for suffix in ("one", "two"):
        runtime.datasets.add_example(
            kind="sft",
            messages=[
                {"role": "user", "content": f"Scenario {suffix}"},
                {"role": "assistant", "content": f"Response {suffix}"},
            ],
            rejected_response=None,
            labels=["tone"],
            source_refs=[source_ref],
            consent_scopes=["behavioral_dataset"],
            identity_version=runtime.identity.active()["version"],
        )
    runtime.datasets.add_example(
        kind="preference",
        messages=[
            {"role": "user", "content": "A separate scenario"},
            {"role": "assistant", "content": "The preferred answer"},
        ],
        rejected_response="The rejected answer",
        labels=["preference"],
        source_refs=["history:source-b#segment:4"],
        consent_scopes=["behavioral_dataset"],
        identity_version=runtime.identity.active()["version"],
    )

    manifest = runtime.datasets.export("0.1.0")
    assert sum(manifest["counts"].values()) == 3
    assert manifest["sourceLevelSplit"] is True
    assert manifest["autobiographicalMemoriesIncludedByDefault"] is False

    schema = json.loads(
        (ROOT / "schemas" / "dataset-example.schema.json").read_text(encoding="utf-8")
    )
    validator = Draft202012Validator(schema)
    records_by_split: dict[str, list[dict]] = {}
    release_dir = runtime.settings.dataset_export_dir / "0.1.0"
    exported_text = ""
    for split in ("train", "validation", "test"):
        path = release_dir / f"{split}.jsonl"
        exported_text += path.read_text(encoding="utf-8")
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        records_by_split[split] = records
        for record in records:
            validator.validate(record)
    matching_splits = [
        split
        for split, records in records_by_split.items()
        if any(source_ref in record["sourceRefs"] for record in records)
    ]
    assert len(matching_splits) == 1
    assert sum(
        source_ref in record["sourceRefs"]
        for record in records_by_split[matching_splits[0]]
    ) == 2
    assert "memory_" not in exported_text
    for memory in runtime.memories.list("active"):
        assert memory["content"] not in exported_text


@pytest.mark.asyncio
async def test_brain_provider_selection_never_falls_back(settings: Settings) -> None:
    glm_settings = Settings(
        _env_file=None,
        state_dir=settings.state_dir,
        brain_mode="glm",
        zai_api_key=None,
    )
    provider = build_brain_provider(glm_settings)
    assert isinstance(provider, GLMBrainProvider)
    events = [event async for event in provider.stream([{"role": "user", "content": "Hi"}])]
    assert events[0].type == "error"
    assert events[0].data["code"] == "brain_unconfigured"

    mock = MockBrainProvider()
    mock_events = [
        event async for event in mock.stream([{"role": "user", "content": "Hi"}])
    ]
    assert [event.type for event in mock_events] == ["text_delta", "complete"]


def test_background_api_exposes_manual_transparent_full_run(
    settings: Settings,
) -> None:
    with TestClient(create_app(settings)) as client:
        background = client.get("/api/background")
        assert background.status_code == 200
        assert background.json()["intervalHours"] == 6
        focus = client.post(
            "/api/background/focus",
            json={
                "question": "Inspect current identity-memory alignment.",
                "rationale": "Manual transparency smoke check.",
            },
        )
        assert focus.status_code == 200
        manual_run = client.post(
            "/api/background/run",
            json={"kind": "all"},
        )
        assert manual_run.status_code == 202
        assert manual_run.json()["status"] in {
            "accepted",
            "already_running",
        }
        refreshed_background = client.get("/api/background").json()
        for _ in range(200):
            if (
                len(refreshed_background["recentRuns"]) >= 2
                and not any(
                    run["status"] == "running"
                    for run in refreshed_background["recentRuns"]
                )
            ):
                break
            time.sleep(0.01)
            refreshed_background = client.get("/api/background").json()
        assert len(refreshed_background["recentRuns"]) >= 2
        assert refreshed_background["queue"][0]["id"] == focus.json()["id"]


def test_background_api_does_not_queue_duplicate_active_launch(
    settings: Settings,
) -> None:
    with TestClient(create_app(settings)) as client:
        async def slow_run_kind(
            kind: str,
            slot_key: str | None = None,
            force: bool = False,
        ) -> dict[str, object]:
            del kind, slot_key, force
            await asyncio.Event().wait()
            return {}

        client.app.state.runtime.background.run_kind = slow_run_kind
        first = client.post("/api/background/run", json={"kind": "all"})
        second = client.post("/api/background/run", json={"kind": "all"})

        assert first.status_code == 202
        assert first.json()["status"] == "accepted"
        assert second.status_code == 202
        assert second.json() == {
            "status": "already_running",
            "accepted": False,
            "activeRun": None,
        }


def test_local_api_streams_and_records_disclosures(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        status = client.get("/api/status").json()
        assert status["counts"]["memories"] == 9
        assert status["brain"]["provider"] == "mock"
        assert status["brain"]["fallback"] is None
        assert status["brain"]["thinkingMode"] == "adaptive"
        assert [
            choice["id"] for choice in status["brain"]["conversationChoices"]
        ] == ["deepseek", "glm"]
        assert status["brain"]["conversationChoices"][0] == {
            "id": "deepseek",
            "label": "Mock · DeepSeek route",
            "provider": "mock",
            "model": "mock-maya",
            "configured": True,
            "hostedWebSearch": False,
        }
        assert (
            status["cognition"]["router"]["livePathExtraModelCall"]
            == "none_for_conversation"
        )
        assert status["cognition"]["router"]["conversationPolicy"] == "primary_only"
        assert status["cognition"]["fastPath"]["conversationEnabled"] is False
        assert status["cognition"]["fastPath"]["canMutateState"] is False
        assert status["context"]["hardGovernance"]["editable"] is False
        assert status["synthesis"]["provider"] == "qwen3_tts"
        assert status["synthesis"]["configured"] is True
        assert status["synthesis"]["voiceMode"] == "preset"
        assert status["usage"] == {
            "currency": "USD",
            "basis": "provider_usage_at_recorded_list_rates",
        }
        assert {
            tool["name"] for tool in status["toolsEnabled"]
        } == {
            "maya_cleanup_empty_sessions",
            "maya_close_session",
            "maya_delete_session",
            "maya_inspect",
            "maya_query_memory_graph",
            "maya_queue_reflection",
            "maya_review_memory",
            "maya_stage_change",
            "maya_tune_temporal_attention",
        }
        assert status["security"]["diskEncryption"] == "not_verified"
        assert status["network"]["dashboardBinding"] == "127.0.0.1"
        assert status["network"]["lanAccessible"] is False
        assert status["network"]["tailnetAccessible"] is False
        assert status["network"]["tailscaleServeUrl"] is None
        assert status["network"]["voiceSidecarBinding"] == "127.0.0.1"
        assert {voice["role"] for voice in status["voice"]} == {
            "speech_synthesis",
            "speech_recognition",
            "performed_utterance_perception",
            "turn_detection",
        }

        session = client.post(
            "/api/sessions",
            json={"conversation_brain": "deepseek"},
        ).json()
        assert session["conversationBrain"] == "deepseek"
        switched = client.put(
            f"/api/sessions/{session['id']}/conversation-brain",
            json={"conversation_brain": "glm"},
        )
        assert switched.status_code == 200
        assert switched.json()["conversationBrain"] == "glm"
        response = client.post(
            "/api/chat/stream",
            json={"session_id": session["id"], "message": "Hello"},
        )
        assert response.status_code == 200
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        event_types = [event["type"] for event in events]
        assert "job_status" in event_types
        assert [event_type for event_type in event_types if event_type != "job_status"] == [
            "job_started",
            "text_delta",
            "assistant_turn",
            "complete",
        ]
        text_event = next(event for event in events if event["type"] == "text_delta")
        assert text_event["data"]["text"] == "[mock Maya] Hello"
        job_id = events[0]["data"]["jobId"]
        replay = client.get(f"/api/chat/jobs/{job_id}/stream")
        replay_events = [
            json.loads(line.removeprefix("data: "))
            for line in replay.text.splitlines()
            if line.startswith("data: ")
        ]
        replay_types = [event["type"] for event in replay_events]
        assert "job_status" in replay_types
        assert [
            event_type for event_type in replay_types if event_type != "job_status"
        ] == [
            "job_started",
            "text_delta",
            "assistant_turn",
            "complete",
        ]
        replay_text = next(
            event for event in replay_events if event["type"] == "text_delta"
        )
        assert replay_text["data"]["text"] == "[mock Maya] Hello"

        stored = client.get(f"/api/sessions/{session['id']}").json()
        assert [turn["role"] for turn in stored["turns"]] == ["user", "assistant"]

        class FakeSynthesizer:
            name = "qwen3_tts"
            configured = True
            voice_mode = "preset"

            async def synthesize(
                self,
                text,
                voice_profile,
                *,
                delivery_plan=None,
            ):
                assert text == "[mock Maya] Hello"
                assert voice_profile["profileId"] == "demo-voice"
                assert delivery_plan is None
                return SynthesizedAudio(
                    content=b"test-audio",
                    media_type="audio/wav",
                    provider="qwen3_tts",
                    voice_mode="preset",
                    model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                )

        runtime = client.app.state.runtime
        runtime.speech_synthesizer = FakeSynthesizer()
        speech = client.post(
            "/api/voice/synthesize",
            json={
                "session_id": session["id"],
                "turn_id": stored["turns"][1]["id"],
            },
        )
        assert speech.status_code == 200
        assert speech.content == b"test-audio"
        assert speech.headers["x-maya-speech-provider"] == "qwen3_tts"
        assert speech.headers["x-maya-voice-mode"] == "preset"
        spend = client.get(f"/api/sessions/{session['id']}").json()["spend"]
        assert spend["direct"]["eventCount"] == 0
        assert spend["direct"]["providers"] == []
        listed = client.get("/api/sessions").json()
        assert listed[0]["spend"]["direct"]["eventCount"] == 0

        closed = client.post(f"/api/sessions/{session['id']}/close")
        assert closed.status_code == 200
        assert closed.json()["transcript"]["turnsPreserved"] == 2
        assert "consolidation" not in closed.json()
        assert closed.json()["memoryIntake"]["status"] in {
            "complete",
            "unconfigured",
        }

        with runtime.database.connect() as connection:
            disclosures = connection.execute(
                "SELECT provider, purpose FROM external_disclosures"
            ).fetchall()
        assert all(row["purpose"] != "speech_synthesis" for row in disclosures)
