from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from maya.config import Settings
from maya.contracts import ProviderEvent
from maya.delivery import DeliveryEnvelopeParser, DeliveryPlan
from maya.generation import TextGenerationService
from maya.local_voice import (
    AudioFragment,
    GemmaPreambleClause,
    LocalVoiceConnection,
    PerformedUtterance,
    _gemma_delivery_plan,
    _releasable_gemma_clause,
    _stable_prefix_compatible,
    _transcripts_lexically_equal,
    _validated_performed_utterance,
)
from maya.providers.speech import SpeechSynthesisError
from maya.voice_intelligence import TranscriptSupervisor


class _Browser:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.audio: list[bytes] = []

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)

    async def send_bytes(self, payload: bytes) -> None:
        self.audio.append(payload)


class _InputSocket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))


def _connection(runtime, *, mode: str = "stable_text") -> LocalVoiceConnection:
    # Gemma is now a disabled rollback path; this file exercises it explicitly.
    runtime.settings.voice_performed_utterance_enabled = False
    runtime.settings.voice_gemma_preamble_enabled = True
    browser = _Browser()
    connection = LocalVoiceConnection(
        runtime,
        browser,
        TextGenerationService(runtime),
    )
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    connection._configure_session(
        {
            "sessionId": session["id"],
            "gemmaInputMode": mode,
        }
    )
    return connection


def test_gemma_context_requests_a_natural_answer_without_speech_policy(
    runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    compiled = runtime.context.compile_gemma_preamble(session["id"])
    prompt = "\n".join(message["content"] for message in compiled["messages"])

    assert "Respond directly and naturally to the user as Maya" in prompt
    assert "useful response you actually want to give" in prompt
    assert "low-commitment conversational bridge" not in prompt
    assert "Never supply new facts, advice" not in prompt
    assert "avoid definitive factual" not in prompt


def test_disabled_preamble_omits_context_from_listen_config(
    runtime,
    monkeypatch,
) -> None:
    runtime.settings.voice_gemma_preamble_enabled = False
    connection = LocalVoiceConnection(
        runtime,
        _Browser(),
        TextGenerationService(runtime),
    )
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    connection._configure_session({"sessionId": session["id"]})

    def unexpected_preamble_work(*_args, **_kwargs) -> None:
        raise AssertionError("disabled preamble must not compile or capture context")

    monkeypatch.setattr(
        runtime.context,
        "compile_gemma_preamble",
        unexpected_preamble_work,
    )
    monkeypatch.setattr(
        runtime.capture,
        "record_event",
        unexpected_preamble_work,
    )

    payload = connection._listen_session_config_payload()

    assert payload["gemma"]["enabled"] is True
    assert payload["gemma"]["input_mode"] == "endpoint_audio"
    assert payload["gemma"]["context"] == {
        "revision": "performed-utterance-v1",
        "messages": [],
    }
    assert connection._gemma_context_revision == "performed-utterance-v1"


def test_enabled_preamble_preserves_context_in_listen_config(runtime) -> None:
    connection = _connection(runtime)

    payload = connection._listen_session_config_payload()

    assert payload["gemma"]["enabled"] is True
    assert payload["gemma"]["input_mode"] == "stable_text"
    assert payload["gemma"]["context"]["revision"]
    assert payload["gemma"]["context"]["messages"]


def test_gemma_audio_window_pins_accept_matching_environment_strings(
    settings,
) -> None:
    values = settings.model_dump()
    values["voice_gemma_audio_preview_ms"] = "3000"
    parsed = Settings.model_validate(values)
    assert parsed.voice_gemma_audio_preview_ms == 3_000

    values["voice_gemma_audio_preview_ms"] = "2999"
    with pytest.raises(ValueError):
        Settings.model_validate(values)


def test_performed_utterance_contract_preserves_words_and_inline_delivery() -> None:
    raw = json.dumps(
        {
            "schema": "maya.performed-utterance.v1",
            "plain_transcript": "I think the synthetic catalog lists that book, right?",
            "performed_utterance": (
                "<heard-utterance>"
                "[quiet, slightly rough lower register] "
                "I think the synthetic catalog lists that book, "
                "[brief pause; pitch rises on ‘right’] right?"
                "</heard-utterance>"
            ),
            "confidence": 0.91,
        }
    )

    assert _validated_performed_utterance(raw) == PerformedUtterance(
        plain_transcript="I think the synthetic catalog lists that book, right?",
        performed_utterance=(
            "<heard-utterance>"
            "[quiet, slightly rough lower register] "
            "I think the synthetic catalog lists that book, "
            "[brief pause; pitch rises on ‘right’] right?"
            "</heard-utterance>"
        ),
        confidence=0.91,
    )
    assert _transcripts_lexically_equal(
        "I THINK the synthetic catalog lists that book—right?",
        "I think the synthetic catalog lists that book, right.",
    )


@pytest.mark.parametrize(
    "mutation",
    [
        {"extra": "not allowed"},
        {"plain_transcript": "I did not say that."},
        {"performed_utterance": "I think the synthetic catalog lists that."},
        {"confidence": 2},
    ],
)
def test_performed_utterance_contract_rejects_flattened_or_changed_output(
    mutation: dict[str, Any],
) -> None:
    payload: dict[str, Any] = {
        "schema": "maya.performed-utterance.v1",
        "plain_transcript": "I think the synthetic catalog lists that.",
        "performed_utterance": (
            "<heard-utterance>[measured] I think the synthetic catalog lists that.</heard-utterance>"
        ),
        "confidence": 0.8,
    }
    payload.update(mutation)
    assert _validated_performed_utterance(json.dumps(payload)) is None


@pytest.mark.asyncio
async def test_endpoint_pairs_whisper_with_same_capture_performed_utterance(
    runtime,
    monkeypatch,
) -> None:
    canonical = "I think the synthetic catalog lists that book, right?"
    performed = (
        "<heard-utterance>"
        "[quiet, slightly rough lower register] "
        "I think the synthetic catalog lists that book, "
        "[brief pause; pitch rises] right?"
        "</heard-utterance>"
    )

    class EndpointSocket(_InputSocket):
        def __aiter__(self):
            async def events():
                capture_id = "capture-performed"
                yield json.dumps({"type": "speech.start", "captureId": capture_id})
                yield json.dumps({"type": "speech.end", "captureId": capture_id})
                for _attempt in range(20):
                    if any(event.get("type") == "gemma.request" for event in self.sent):
                        break
                    await asyncio.sleep(0)
                request = next(
                    event for event in self.sent if event.get("type") == "gemma.request"
                )
                yield json.dumps(
                    {
                        "type": "transcript.final",
                        "captureId": capture_id,
                        "text": canonical,
                        "source": "faster_whisper_gpu",
                        "model": {
                            "id": "dropbox-dash/faster-whisper-large-v3-turbo",
                            "revision": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                            "device": "cuda",
                            "computeType": "int8_float16",
                        },
                    }
                )
                assert connection._response_task is None
                yield json.dumps(
                    {
                        "type": "gemma.completed",
                        "operationId": request["operation_id"],
                        "captureId": capture_id,
                        "inputMode": "endpoint_audio",
                        "phase": "perception",
                        "elapsedMs": 1_100,
                        "text": json.dumps(
                            {
                                "schema": "maya.performed-utterance.v1",
                                "plain_transcript": canonical,
                                "performed_utterance": performed,
                                "confidence": 0.9,
                            }
                        ),
                    }
                )

            return events()

    calls: list[dict[str, Any]] = []

    async def record_response(text: str, **kwargs: Any) -> None:
        calls.append({"text": text, **kwargs})

    connection = LocalVoiceConnection(
        runtime,
        _Browser(),
        TextGenerationService(runtime),
    )
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    connection._configure_session(
        {"sessionId": session["id"], "gemmaInputMode": "endpoint_audio"}
    )
    connection._open_voice_session()
    socket = EndpointSocket()
    connection._input_socket = socket
    monkeypatch.setattr(connection, "_start_response", record_response)

    await connection._input_loop()
    if connection._gemma_control_tasks:
        await asyncio.gather(*connection._gemma_control_tasks)

    request = next(
        event for event in socket.sent if event.get("type") == "gemma.request"
    )
    assert request["capture_id"] == "capture-performed"
    assert request["phase"] == "perception"
    assert request["input_mode"] == "endpoint_audio"
    assert "pitch contour and apparent range" in request["prompt"]
    assert "timbre, texture" in request["prompt"]
    assert calls == [
        {
            "text": canonical,
            "acoustic_observations": {},
            "capture_id": "capture-performed",
            "speculation": None,
            "transcript_metadata": {
                "sourceKind": "whisper_candidate",
                "provider": "faster-whisper",
                "model": "dropbox-dash/faster-whisper-large-v3-turbo",
                "modelRevision": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                "metadata": {
                    "captureId": "capture-performed",
                    "transcriptSource": "faster_whisper_gpu",
                    "authority": "endpoint",
                    "device": "cuda",
                    "computeType": "int8_float16",
                    "timing": {},
                },
                "refinementAvailable": False,
            },
            "provider_user_message": performed,
        }
    ]


@pytest.mark.asyncio
async def test_qwen_pcm_prebuffer_rejects_oversize_stream_incrementally(
    runtime,
    monkeypatch,
) -> None:
    class OversizeSynthesizer:
        async def stream_pcm(self, *_args, **_kwargs):
            yield b"12345"
            yield b"67890"

    monkeypatch.setattr(
        "maya.local_voice._MAX_RENDERED_PCM_BYTES",
        8,
    )
    runtime.speech_synthesizer = OversizeSynthesizer()
    connection = _connection(runtime)

    with pytest.raises(
        SpeechSynthesisError,
        match="PCM prebuffer capacity",
    ):
        await connection._render_script_buffers(
            "A bounded synthesized clause.",
            delivery_plan=DeliveryPlan.neutral(),
            performance_events=[],
            text_start=0,
        )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("voice_gemma_context_turns", 9),
        ("voice_gemma_context_token_ceiling", 2_801),
        ("voice_gemma_audio_preview_ms", 3_001),
        ("voice_gemma_input_mode", "legacy_bridge"),
    ],
)
def test_gemma_runtime_bounds_are_closed(
    settings,
    field: str,
    invalid: Any,
) -> None:
    values = settings.model_dump()
    values[field] = invalid
    with pytest.raises(ValueError):
        Settings.model_validate(values)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "stable_text", "expects_stable_text"),
    [
        ("stable_text", "This stable phrase is long enough.", True),
        ("audio_preview", None, False),
        ("endpoint_audio", None, False),
    ],
)
async def test_all_gemma_input_modes_configure_and_emit_closed_requests(
    runtime,
    mode: str,
    stable_text: str | None,
    expects_stable_text: bool,
) -> None:
    connection = _connection(runtime, mode=mode)
    connection._open_voice_session()
    upstream = _InputSocket()
    connection._input_socket = upstream

    operation_id = await connection._request_gemma_preamble(
        capture_id="capture-mode",
        stable_text=stable_text,
    )
    if connection._gemma_control_tasks:
        await asyncio.gather(*connection._gemma_control_tasks)

    assert operation_id
    assert connection.gemma_input_mode == mode
    with runtime.database.connect() as database:
        voice_session = database.execute(
            """
            SELECT gemma_input_mode, authoritative_brain
            FROM voice_sessions
            WHERE id = ?
            """,
            (connection.voice_session_id,),
        ).fetchone()
    assert voice_session is not None
    assert voice_session["gemma_input_mode"] == mode
    assert voice_session["authoritative_brain"] == "deepseek"
    assert len(upstream.sent) == 1
    request = upstream.sent[0]
    assert request == {
        "type": "gemma.request",
        "operation_id": operation_id,
        "capture_id": "capture-mode",
        "input_mode": mode,
        "phase": "initial",
        **(
            {"stable_text": "This stable phrase is long enough."}
            if expects_stable_text
            else {}
        ),
    }


@pytest.mark.asyncio
async def test_final_transcript_starts_deepseek_behind_blocked_browser_io(
    runtime,
    monkeypatch,
) -> None:
    runtime.settings.voice_gemma_preamble_enabled = True
    browser_started = asyncio.Event()
    release_browser = asyncio.Event()

    class BlockingBrowser(_Browser):
        async def send_json(self, payload: dict[str, Any]) -> None:
            browser_started.set()
            await release_browser.wait()
            await super().send_json(payload)

    browser = BlockingBrowser()
    generations = TextGenerationService(runtime)
    connection = LocalVoiceConnection(runtime, browser, generations)
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    connection._configure_session(
        {
            "sessionId": session["id"],
            "gemmaInputMode": "endpoint_audio",
        }
    )
    connection._open_voice_session()
    connection._input_socket = _InputSocket()
    generation_started = asyncio.Event()
    generation_release = asyncio.Event()
    generation_calls = 0

    async def blocked_generation(job_id: str) -> None:
        nonlocal generation_calls
        del job_id
        generation_calls += 1
        generation_started.set()
        await generation_release.wait()

    monkeypatch.setattr(generations, "run", blocked_generation)
    connection._schedule_browser_event(
        {
            "type": "transcript.final",
            "text": "A finalized Moonshine transcript.",
            "captureId": "capture-final",
            "epoch": connection.epoch,
        }
    )
    await connection._start_response(
        "A finalized Moonshine transcript.",
        acoustic_observations={},
        capture_id="capture-final",
    )
    request_task = asyncio.create_task(
        connection._request_gemma_preamble(
            capture_id="capture-final",
        )
    )

    await asyncio.wait_for(browser_started.wait(), timeout=1)
    await asyncio.wait_for(generation_started.wait(), timeout=1)
    assert generation_calls == 1
    assert browser.events == []

    release_browser.set()
    for _ in range(100):
        if any(
            event.get("type") == "assistant.answer.requested"
            for event in browser.events
        ):
            break
        await asyncio.sleep(0.01)
    ordered = [event.get("type") for event in browser.events]
    assert "assistant.preamble.validated" not in ordered
    assert ordered.index("transcript.final") < ordered.index("assistant.response.start")
    assert ordered.index("assistant.response.start") < ordered.index(
        "assistant.answer.requested"
    )
    assert ordered.index("assistant.answer.requested") < ordered.index(
        "assistant.preamble.requested"
    )

    response_task = connection._response_task
    assert response_task is not None
    response_task.cancel()
    generation_release.set()
    await asyncio.gather(
        response_task,
        request_task,
        return_exceptions=True,
    )
    if connection._outbound_json_task is not None:
        await asyncio.gather(
            connection._outbound_json_task,
            return_exceptions=True,
        )


@pytest.mark.asyncio
async def test_first_unpunctuated_deepseek_text_stops_gemma(
    runtime,
    monkeypatch,
) -> None:
    connection = _connection(runtime, mode="endpoint_audio")
    connection._open_voice_session()
    stop_called = asyncio.Event()

    async def stop_gemma(*, epoch: int, capture_serial: int) -> None:
        assert epoch == connection.epoch
        assert capture_serial == connection._gemma_capture_serial
        stop_called.set()

    connection._stop_gemma_for_answer = stop_gemma

    async def produce_unpunctuated_text(job_id: str) -> None:
        with runtime.database.transaction() as database:
            database.execute(
                """
                UPDATE text_generation_jobs
                SET status = 'running',
                    phase = 'streaming',
                    partial_text = ?,
                    author_provider = 'deepseek',
                    author_model = ?
                WHERE id = ?
                """,
                (
                    "This authoritative text has no closing punctuation",
                    runtime.settings.deepseek_model,
                    job_id,
                ),
            )
        await stop_called.wait()
        with runtime.database.transaction() as database:
            database.execute(
                """
                UPDATE text_generation_jobs
                SET status = 'cancelled',
                    phase = 'cancelled',
                    error = 'test terminal'
                WHERE id = ?
                """,
                (job_id,),
            )

    monkeypatch.setattr(
        connection.generations,
        "run",
        produce_unpunctuated_text,
    )
    await asyncio.wait_for(
        connection._respond(
            "A completed user request.",
            epoch=connection.epoch,
            acoustic_observations={},
            capture_id="capture-first-text",
        ),
        timeout=2,
    )
    if connection._outbound_json_task is not None:
        await connection._outbound_json_task

    assert stop_called.is_set()
    assert any(
        event.get("type") == "assistant.answer.first_text"
        for event in connection.browser.events
    )
    assert not any(
        event.get("type") == "assistant.answer.clause_ready"
        for event in connection.browser.events
    )


@pytest.mark.asyncio
async def test_rollback_routes_final_transcript_once_through_deepseek_and_qwen(
    runtime,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        runtime.settings,
        "voice_gemma_preamble_enabled",
        False,
    )
    monkeypatch.setattr(
        runtime.settings,
        "voice_performed_utterance_enabled",
        False,
    )
    monkeypatch.setattr(
        runtime.settings,
        "voice_speculative_bridge_enabled",
        True,
    )

    class DeepSeekRoute:
        calls = 0

        async def route_turn(
            self,
            *,
            compiled,
            selected_brain,
            **_kwargs,
        ):
            self.calls += 1
            assert selected_brain == "deepseek"
            return {
                "authorProvider": "deepseek",
                "authorModel": "deepseek-rollback-test",
                "answer": None,
                "turnPlan": compiled["turnPlan"],
            }

    class DeepSeekAuthor:
        calls = 0

        async def stream(self, _messages, **options):
            self.calls += 1
            assert options["output_contract"] == ("spoken_delivery_stream_v1")
            envelope = (
                "<MAYA_DELIVERY_V3>"
                + json.dumps(
                    DeliveryPlan.neutral().as_dict(),
                    separators=(",", ":"),
                )
                + "</MAYA_DELIVERY_V3>"
                + "The rollback answer reaches Qwen exactly once."
            )
            yield ProviderEvent(
                type="text_delta",
                data={"text": envelope},
            )
            yield ProviderEvent(
                type="complete",
                data={"finishReason": "stop"},
            )

    class RecordingQwen:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def stream_pcm(self, text: str, **_kwargs):
            self.texts.append(text)
            yield b"\x01\x00" * 32

    class FinalTranscriptSocket(_InputSocket):
        def __aiter__(self):
            async def events():
                yield json.dumps(
                    {
                        "type": "speech.start",
                        "captureId": "capture-rollback",
                    }
                )
                yield json.dumps(
                    {
                        "type": "transcript.final",
                        "captureId": "capture-rollback",
                        "text": "Use the explicit rollback voice path.",
                    }
                )

            return events()

    route = DeepSeekRoute()
    author = DeepSeekAuthor()
    qwen = RecordingQwen()
    runtime.cognition = route
    runtime.conversation_agents["deepseek"] = author
    runtime.speech_synthesizer = qwen
    browser = _Browser()
    generations = TextGenerationService(runtime)
    connection = LocalVoiceConnection(runtime, browser, generations)
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    connection._configure_session(
        {
            "sessionId": session["id"],
            "gemmaInputMode": "endpoint_audio",
        }
    )
    connection._open_voice_session()
    input_socket = FinalTranscriptSocket()
    connection._input_socket = input_socket

    await connection._input_loop()
    response_task = connection._response_task
    assert response_task is not None
    await asyncio.wait_for(response_task, timeout=2)
    await connection._outbound_json_events.join()
    await asyncio.sleep(0)

    with runtime.database.connect() as database:
        jobs = database.execute(
            """
            SELECT status, response_mode, conversation_brain, attempt_no,
                   committed_bridge_text
            FROM text_generation_jobs
            WHERE session_id = ?
            """,
            (session["id"],),
        ).fetchall()
    assert len(jobs) == 1
    assert dict(jobs[0]) == {
        "status": "complete",
        "response_mode": "spoken",
        "conversation_brain": "deepseek",
        "attempt_no": 1,
        "committed_bridge_text": None,
    }
    assert route.calls == 1
    assert author.calls == 1
    assert qwen.texts == ["The rollback answer reaches Qwen exactly once."]
    assert browser.audio
    assert not any(
        payload.get("type") == "gemma.request" for payload in input_socket.sent
    )
    preamble_success_events = {
        "assistant.preamble.requested",
        "assistant.preamble.validated",
        "assistant.preamble.completed",
        "assistant.preamble.clause_ready",
        "assistant.preamble.committed",
        "assistant.preamble.played",
    }
    assert not any(
        event.get("type") in preamble_success_events for event in browser.events
    )


@pytest.mark.asyncio
async def test_gemma_clause_acceptance_does_not_wait_for_browser_io(
    runtime,
) -> None:
    browser_started = asyncio.Event()
    release_browser = asyncio.Event()

    class BlockingBrowser(_Browser):
        async def send_json(self, payload: dict[str, Any]) -> None:
            browser_started.set()
            await release_browser.wait()
            await super().send_json(payload)

    connection = LocalVoiceConnection(
        runtime,
        BlockingBrowser(),
        TextGenerationService(runtime),
    )
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    connection._configure_session(
        {
            "sessionId": session["id"],
            "gemmaInputMode": "stable_text",
        }
    )
    connection._gemma_operation_id = "gemma-blocked-browser"
    connection._current_capture_id = "capture-blocked-browser"
    connection._stable_transcript = (
        "I think the server is down and I am deciding what to do."
    )
    await connection._handle_gemma_event(
        {
            "type": "gemma.started",
            "operationId": "gemma-blocked-browser",
            "captureId": "capture-blocked-browser",
            "inputMode": "stable_text",
        }
    )
    await connection._handle_gemma_event(
        {
            "type": "gemma.clause.ready",
            "operationId": "gemma-blocked-browser",
            "captureId": "capture-blocked-browser",
            "inputMode": "stable_text",
            "sequence": 1,
            "text": "You are saying the server is down.",
        }
    )

    await asyncio.wait_for(browser_started.wait(), timeout=1)
    assert [clause.text for clause in connection._gemma_clauses] == [
        "You are saying the server is down."
    ]
    assert connection.browser.audio == []
    assert connection.browser.events == []

    release_browser.set()
    if connection._outbound_json_task is not None:
        await connection._outbound_json_task
    assert any(
        event.get("type") == "assistant.preamble.clause_ready"
        for event in connection.browser.events
    )


@pytest.mark.asyncio
async def test_preamble_validation_requires_a_real_gemma_candidate(
    runtime,
) -> None:
    connection = _connection(runtime)

    async def no_response(*_args, **_kwargs) -> None:
        return None

    connection._respond = no_response
    await connection._start_response(
        "A final transcript with no Gemma request.",
        acoustic_observations={},
        capture_id="capture-no-gemma",
    )
    if connection._response_task is not None:
        await connection._response_task
    if connection._outbound_json_task is not None:
        await connection._outbound_json_task

    assert not any(
        event.get("type") == "assistant.preamble.validated"
        for event in connection.browser.events
    )


@pytest.mark.asyncio
async def test_empty_gemma_completion_cannot_later_validate_as_success(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._gemma_initial_requested = True
    connection._gemma_operation_id = "gemma-empty"
    connection._current_capture_id = "capture-empty"

    async def no_response(*_args, **_kwargs) -> None:
        return None

    connection._respond = no_response
    await connection._handle_gemma_event(
        {
            "type": "gemma.completed",
            "operationId": "gemma-empty",
            "captureId": "capture-empty",
            "text": "",
        }
    )
    await connection._start_response(
        "The complete final transcript.",
        acoustic_observations={},
        capture_id="capture-empty",
    )
    if connection._response_task is not None:
        await connection._response_task
    if connection._outbound_json_task is not None:
        await connection._outbound_json_task

    assert connection._gemma_preamble_failed is True
    assert any(
        event.get("type") == "assistant.preamble.discarded"
        and event.get("reason") == "empty_output"
        for event in connection.browser.events
    )
    assert not any(
        event.get("type") == "assistant.preamble.validated"
        for event in connection.browser.events
    )


@pytest.mark.asyncio
async def test_endpoint_does_not_semantically_rejudge_streamed_gemma_clauses(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._gemma_initial_requested = True
    connection._gemma_operation_id = "gemma-endpoint-pivot"
    connection._gemma_basis = "I think the server is down"
    stale = GemmaPreambleClause(
        operation_id="gemma-endpoint-pivot",
        capture_id="capture-endpoint-pivot",
        input_mode="stable_text",
        sequence=1,
        text="You are saying the server is down.",
        delivery_plan=DeliveryPlan.neutral(),
    )
    generic = GemmaPreambleClause(
        operation_id="gemma-endpoint-pivot",
        capture_id="capture-endpoint-pivot",
        input_mode="stable_text",
        sequence=2,
        text="There are several moving parts worth separating here.",
        delivery_plan=DeliveryPlan.neutral(),
    )
    connection._gemma_clauses.extend([stale, generic])
    response_args: dict[str, Any] = {}

    async def record_response(*_args, **kwargs) -> None:
        response_args.update(kwargs)

    connection._respond = record_response
    await connection._start_response(
        ("I think the server is down, but no, wait, it is actually up now."),
        acoustic_observations={},
        capture_id="capture-endpoint-pivot",
    )
    if connection._response_task is not None:
        await connection._response_task
    if connection._outbound_json_task is not None:
        await connection._outbound_json_task

    assert stale.synthesis_error is None
    assert generic.synthesis_error is None
    assert response_args["nonbinding_preamble_text"] == (f"{stale.text} {generic.text}")
    assert not any(
        event.get("type") == "assistant.preamble.discarded"
        for event in connection.browser.events
    )


@pytest.mark.asyncio
async def test_diverged_gemma_validation_retains_operation_provenance(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._gemma_initial_requested = True
    connection._gemma_operation_id = "gemma-diverged"
    connection._current_capture_id = "capture-diverged"
    connection._gemma_basis = "The server is definitely down."

    async def no_response(*_args, **_kwargs) -> None:
        return None

    connection._respond = no_response
    await connection._start_response(
        "The server might be up after all.",
        acoustic_observations={},
        capture_id="capture-diverged",
    )
    if connection._response_task is not None:
        await connection._response_task
    if connection._outbound_json_task is not None:
        await connection._outbound_json_task

    validation = next(
        event
        for event in connection.browser.events
        if event.get("type") == "assistant.preamble.validated"
    )
    assert validation["accepted"] is False
    assert validation["reason"] == "basis_diverged"
    assert validation["operationId"] == "gemma-diverged"
    assert validation["captureId"] == "capture-diverged"


@pytest.mark.asyncio
async def test_stable_prefix_starts_once_and_never_retries_after_completion(
    runtime,
) -> None:
    connection = _connection(runtime)
    upstream = _InputSocket()
    connection._input_socket = upstream
    connection._current_capture_id = "capture-stable"
    initial = "This is the stable prefix Maya can use"

    await connection._maybe_start_gemma_from_stable(initial)
    if connection._gemma_control_tasks:
        await asyncio.gather(*connection._gemma_control_tasks)
    operation_id = connection._gemma_operation_id
    assert operation_id
    await connection._handle_gemma_event(
        {
            "type": "gemma.completed",
            "operationId": operation_id,
            "captureId": "capture-stable",
            "text": "",
        }
    )
    assert connection._gemma_operation_id is None

    extended = initial + " while I finish the rest of the thought"
    assert _stable_prefix_compatible(initial, extended) is True
    await connection._maybe_start_gemma_from_stable(extended)

    assert connection._gemma_initial_requested is True
    assert len(upstream.sent) == 1
    assert upstream.sent[0]["stable_text"] == initial


@pytest.mark.asyncio
async def test_gemma_preamble_is_requested_only_once_per_capture(
    runtime,
) -> None:
    connection = _connection(runtime)
    upstream = _InputSocket()
    connection._input_socket = upstream
    connection._current_capture_id = "capture-one-shot"

    operation_id = await connection._request_gemma_preamble(
        capture_id="capture-one-shot",
        stable_text="A stable transcript with enough grounded detail",
    )
    if connection._gemma_control_tasks:
        await asyncio.gather(*connection._gemma_control_tasks)

    await connection._handle_gemma_event(
        {
            "type": "gemma.completed",
            "operationId": operation_id,
            "captureId": "capture-one-shot",
            "text": "",
        }
    )
    repeated = await connection._request_gemma_preamble(
        capture_id="capture-one-shot",
        stable_text=(
            "A stable transcript with enough grounded detail and a later ending"
        ),
    )

    assert operation_id
    assert repeated is None
    assert len(upstream.sent) == 1
    assert upstream.sent[0]["phase"] == "initial"
    assert "prompt" not in upstream.sent[0]


@pytest.mark.asyncio
async def test_one_gemma_stream_retains_eight_clauses_without_pending_queue_loss(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()

    for sequence in range(1, 10):
        await connection._accept_gemma_clause(
            operation_id="gemma-one-stream",
            capture_id="capture-one-stream",
            sequence=sequence,
            text=f"Clause number {sequence}.",
            elapsed_ms=sequence,
        )
    if connection._outbound_json_task is not None:
        await connection._outbound_json_task

    assert [clause.text for clause in connection._gemma_clauses] == [
        f"Clause number {sequence}." for sequence in range(1, 9)
    ]
    capacity = [
        event
        for event in connection.browser.events
        if event.get("type") == "assistant.preamble.discarded"
        and event.get("reason") == "preamble_capacity_reached"
    ]
    assert [event["sequence"] for event in capacity] == [9]


@pytest.mark.asyncio
async def test_gemma_clause_streams_after_endpoint_and_persists_with_separate_provenance(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    connection._gemma_operation_id = "gemma-operation"
    connection._gemma_capture_serial = 4

    await connection._accept_gemma_clause(
        operation_id="gemma-operation",
        capture_id="capture-buffer",
        sequence=1,
        text="  I’m listening while you finish that thought.  ",
        elapsed_ms=14,
    )

    assert len(connection._gemma_clauses) == 1
    clause = connection._gemma_clauses[0]
    assert clause.text == "I’m listening while you finish that thought."
    assert clause.input_mode == "stable_text"
    assert clause.delivery_plan == DeliveryPlan.neutral()
    assert connection.browser.audio == []

    await connection._accept_gemma_clause(
        operation_id="gemma-operation",
        capture_id="capture-buffer",
        sequence=1,
        text="This duplicate clause must still be ignored.",
        elapsed_ms=16,
    )
    assert len(connection._gemma_clauses) == 1

    with runtime.database.connect() as database:
        event_rows = database.execute(
            """
            SELECT event_type, payload_json
            FROM voice_events
            WHERE voice_session_id = ?
            ORDER BY created_at, id
            """,
            (connection.voice_session_id,),
        ).fetchall()
    payloads = [json.loads(row["payload_json"]) for row in event_rows]
    assert {"assistant.preamble.clause_ready"} <= {
        str(row["event_type"]) for row in event_rows
    }
    assert all(
        payload.get("authorityRole") == "non_authoritative_preamble"
        for payload in payloads
    )
    serialized_events = json.dumps(payloads)
    assert '"pcm"' not in serialized_events.casefold()
    assert "\\u0001\\u0000" not in serialized_events

    user_turn = runtime.sessions.add_turn(
        connection.session_id,
        "user",
        "The completed user turn.",
    )
    reserved = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "",
        delivery_state="pending",
        heard_through=0,
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_authored=False,
        delivery_plan_source="neutral_deadline",
        author_provider="gemma_local",
        author_model=runtime.settings.voice_gemma_model,
        authority_role="non_authoritative_preamble",
        authorship_cycle_id="generation-authority-cycle",
        voice_segment_kind="bridge",
        trigger_kind="gemma_preamble",
        trigger_ref=str(user_turn["id"]),
    )
    connection._gemma_operation_id = None

    async def stream_clause(
        *,
        turn_id: str,
        text: str,
        text_start: int,
        delivery_plan: DeliveryPlan,
        epoch: int,
        authority_role: str,
        on_first_chunk,
    ) -> AudioFragment:
        assert text == clause.text
        assert delivery_plan == DeliveryPlan.neutral()
        on_first_chunk()
        connection._gemma_answer_speakable.set()
        fragment = AudioFragment(
            fragment_id="gemma-played",
            voice_call_id="",
            turn_id=turn_id,
            text=text,
            epoch=epoch,
            sequence_no=1,
            text_start=text_start,
            text_end=text_start + len(text),
            authority_role=authority_role,
            total_samples=8,
            planned_samples=8,
            played_samples=8,
            stream_complete=True,
        )
        connection._fragments[fragment.fragment_id] = fragment
        return fragment

    connection._stream_text_fragment = stream_clause
    await connection._play_gemma_preamble(
        turn_id=str(reserved["id"]),
        job_id="generation-authority-cycle",
        user_turn_id=str(user_turn["id"]),
        triggering_revision_id=None,
        epoch=connection.epoch,
    )

    preamble = next(
        turn
        for turn in runtime.sessions.turns(connection.session_id)
        if turn["id"] == reserved["id"]
    )
    assert preamble["content"] == ("I’m listening while you finish that thought.")
    assert preamble["authorProvider"] == "gemma_local"
    assert preamble["authorityRole"] == "non_authoritative_preamble"
    assert preamble["voiceSegmentKind"] == "bridge"
    assert preamble["deliveryPlanSource"] == "neutral_deadline"
    with runtime.database.connect() as database:
        persisted_payloads = [
            str(row["payload_json"])
            for row in database.execute(
                """
                SELECT payload_json
                FROM voice_events
                WHERE voice_session_id = ?
                """,
                (connection.voice_session_id,),
            ).fetchall()
        ]
    assert all('"pcm"' not in payload.casefold() for payload in persisted_payloads)
    assert all("\\u0001\\u0000" not in payload for payload in persisted_payloads)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            (
                '{"stance":"warm","pace":"measured","energy":2,'
                '"warmth":4,"tension":1,"pauses":"deliberate"}'
            ),
            DeliveryPlan(
                stance="warm",
                pace="measured",
                energy=2,
                warmth=4,
                tension=1,
                pauses="deliberate",
            ),
        ),
        ("not json", None),
        (
            (
                '{"stance":"invented","pace":"measured","energy":2,'
                '"warmth":4,"tension":1,"pauses":"deliberate"}'
            ),
            None,
        ),
        (
            (
                '{"stance":"warm","pace":"measured","energy":true,'
                '"warmth":4,"tension":1,"pauses":"deliberate"}'
            ),
            None,
        ),
        (
            (
                '{"stance":"warm","pace":"measured","energy":2,'
                '"warmth":4,"tension":1,"pauses":"deliberate","extra":"no"}'
            ),
            None,
        ),
    ],
)
def test_gemma_delivery_rescue_parser_is_closed_and_typed(
    raw: str,
    expected: DeliveryPlan | None,
) -> None:
    assert _gemma_delivery_plan(raw) == expected


@pytest.mark.asyncio
async def test_gemma_delivery_rescue_records_gemma_and_mixed_sources(
    runtime,
) -> None:
    connection = _connection(runtime)
    service = connection.generations
    job = service.create(
        connection.session_id,
        "Please answer this out loud.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    turn = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "Authoritative DeepSeek prose.",
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="neutral_deadline",
        author_provider="deepseek",
        authority_role="authoritative_answer",
        authorship_cycle_id=str(job["id"]),
    )
    with runtime.database.transaction() as database:
        database.execute(
            """
            UPDATE text_generation_jobs
            SET assistant_turn_id = ?, status = 'running',
                delivery_plan_source = 'neutral_deadline',
                deepseek_header_valid = 0
            WHERE id = ?
            """,
            (turn["id"], job["id"]),
        )
    rescue = DeliveryPlan(
        stance="warm",
        pace="measured",
        energy=2,
        warmth=4,
        tension=1,
        pauses="deliberate",
    )
    connection._gemma_delivery_rescue_plan = rescue
    connection._gemma_delivery_rescue_target_job_id = str(job["id"])

    await connection._apply_gemma_delivery_rescue(
        job_id=str(job["id"]),
        assistant_turn_id=str(turn["id"]),
        already_synthesized=False,
    )
    assert service.get(str(job["id"]))["deliveryPlanSource"] == "gemma_rescue"
    stored = next(
        item
        for item in runtime.sessions.turns(connection.session_id)
        if item["id"] == turn["id"]
    )
    assert stored["deliveryPlanSource"] == "gemma_rescue"
    parser = DeliveryEnvelopeParser()
    assert parser.feed("Authoritative prose continues.") == (
        "Authoritative prose continues."
    )
    service._progress(
        str(job["id"]),
        phase="generation",
        partial_text="Authoritative prose continues.",
        delivery_plan=parser.plan.as_dict(),
        delivery_plan_source=parser.delivery_plan_source,
        deepseek_header_valid=parser.delivery_plan_authored,
    )
    service._finalize_streaming_turn(
        str(job["id"]),
        str(turn["id"]),
        "Authoritative prose continues.",
        delivery_parser=parser,
        reasoning_text="",
        interrupted=False,
    )
    assert service.get(str(job["id"]))["deliveryPlanSource"] == "gemma_rescue"
    stored = next(
        item
        for item in runtime.sessions.turns(connection.session_id)
        if item["id"] == turn["id"]
    )
    assert stored["deliveryPlanSource"] == "gemma_rescue"

    connection._gemma_delivery_rescue_applied = False
    await connection._apply_gemma_delivery_rescue(
        job_id=str(job["id"]),
        assistant_turn_id=str(turn["id"]),
        already_synthesized=True,
    )
    assert service.get(str(job["id"]))["deliveryPlanSource"] == "mixed"
    stored = next(
        item
        for item in runtime.sessions.turns(connection.session_id)
        if item["id"] == turn["id"]
    )
    assert stored["deliveryPlanSource"] == "mixed"
    assert stored["content"] == "Authoritative prose continues."


@pytest.mark.asyncio
async def test_gemma_delivery_rescue_lifecycle_is_durably_joinable(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    connection._input_socket = _InputSocket()
    service = connection.generations
    job = service.create(
        connection.session_id,
        "Please answer this out loud.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    turn = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "Authoritative DeepSeek prose.",
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="neutral_deadline",
        author_provider="deepseek",
        authority_role="authoritative_answer",
        authorship_cycle_id=str(job["id"]),
    )
    with runtime.database.transaction() as database:
        database.execute(
            """
            UPDATE text_generation_jobs
            SET assistant_turn_id = ?, status = 'running',
                delivery_plan_source = 'neutral_deadline',
                deepseek_header_valid = 0
            WHERE id = ?
            """,
            (turn["id"], job["id"]),
        )

    await connection._request_gemma_delivery_rescue(
        capture_id="capture-rescue",
        answer_excerpt="Authoritative DeepSeek prose.",
        job_id=str(job["id"]),
    )
    operation_id = connection._gemma_delivery_rescue_operation_id
    assert operation_id is not None
    await connection._handle_gemma_event(
        {
            "type": "gemma.completed",
            "operationId": operation_id,
            "captureId": "capture-rescue",
            "elapsedMs": 12,
            "text": (
                '{"stance":"warm","pace":"measured","energy":2,'
                '"warmth":4,"tension":1,"pauses":"deliberate"}'
            ),
        }
    )
    await connection._apply_gemma_delivery_rescue(
        job_id=str(job["id"]),
        assistant_turn_id=str(turn["id"]),
        already_synthesized=False,
    )

    lifecycle_types = {
        "assistant.answer.delivery_rescue_requested",
        "assistant.answer.delivery_rescue_completed",
        "assistant.answer.delivery_rescue_applied",
    }
    with runtime.database.connect() as database:
        rows = database.execute(
            """
            SELECT event_type, payload_json
            FROM voice_events
            WHERE voice_session_id = ?
              AND event_type IN (?, ?, ?)
            ORDER BY created_at
            """,
            (
                connection.voice_session_id,
                *sorted(lifecycle_types),
            ),
        ).fetchall()
    payloads = {str(row["event_type"]): json.loads(row["payload_json"]) for row in rows}
    assert set(payloads) == lifecycle_types
    for payload in payloads.values():
        assert payload["operationId"] == operation_id
        assert payload["captureId"] == "capture-rescue"
        assert payload["jobId"] == str(job["id"])
        assert payload["model"] == runtime.settings.voice_gemma_model
        assert payload["modelRevision"] == runtime.settings.voice_gemma_model_revision
        assert isinstance(payload["elapsedMs"], int)


@pytest.mark.asyncio
async def test_gemma_rescue_cannot_replace_valid_or_unlinked_deepseek_delivery(
    runtime,
) -> None:
    connection = _connection(runtime)
    service = connection.generations
    job = service.create(
        connection.session_id,
        "Please answer this out loud.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    linked = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "Linked DeepSeek prose.",
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="deepseek",
        author_provider="deepseek",
        authority_role="authoritative_answer",
        authorship_cycle_id=str(job["id"]),
    )
    unlinked = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "A different DeepSeek turn.",
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="neutral_deadline",
        author_provider="deepseek",
        authority_role="authoritative_answer",
        authorship_cycle_id="different-cycle",
    )
    with runtime.database.transaction() as database:
        database.execute(
            """
            UPDATE text_generation_jobs
            SET assistant_turn_id = ?, delivery_plan_source = 'deepseek',
                deepseek_header_valid = 1
            WHERE id = ?
            """,
            (linked["id"], job["id"]),
        )
    rescue = DeliveryPlan(
        stance="warm",
        pace="measured",
        energy=2,
        warmth=4,
        tension=1,
        pauses="deliberate",
    )
    with pytest.raises(ValueError, match="valid DeepSeek"):
        service.override_spoken_delivery(
            str(job["id"]),
            assistant_turn_id=str(linked["id"]),
            delivery_plan=rescue,
            source="gemma_rescue",
        )

    with runtime.database.transaction() as database:
        database.execute(
            """
            UPDATE text_generation_jobs
            SET delivery_plan_source = 'neutral_deadline',
                deepseek_header_valid = 0
            WHERE id = ?
            """,
            (job["id"],),
        )
    with pytest.raises(ValueError, match="linked"):
        service.override_spoken_delivery(
            str(job["id"]),
            assistant_turn_id=str(unlinked["id"]),
            delivery_plan=rescue,
            source="gemma_rescue",
        )


@pytest.mark.asyncio
async def test_whitespace_only_fragment_never_reaches_tts_or_voice_events(
    runtime,
) -> None:
    connection = _connection(runtime)
    browser = connection.browser

    class FailingSynthesizer:
        async def stream_pcm(self, *args, **kwargs):
            del args, kwargs
            raise AssertionError("Whitespace must not reach Qwen")
            yield b""  # pragma: no cover

    runtime.speech_synthesizer = FailingSynthesizer()
    await connection._stream_text_fragment(
        turn_id="turn-whitespace",
        text=" \n\t ",
        text_start=0,
        delivery_plan=DeliveryPlan.neutral(),
        epoch=connection.epoch,
    )

    assert connection._fragments == {}
    assert browser.events == []
    assert browser.audio == []


def test_interruption_keeps_only_fully_acknowledged_gemma_fragments(
    runtime,
) -> None:
    connection = _connection(runtime)
    turn = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "",
        delivery_state="pending",
        heard_through=0,
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="neutral_deadline",
        author_provider="gemma_local",
        author_model=runtime.settings.voice_gemma_model,
        authority_role="non_authoritative_preamble",
        voice_segment_kind="bridge",
    )
    connection._gemma_planned_text_by_turn[turn["id"]] = "abcdefghij"
    fragment = AudioFragment(
        fragment_id="gemma-fragment-partial",
        voice_call_id="",
        turn_id=turn["id"],
        text="abcdefghij",
        epoch=connection.epoch,
        sequence_no=1,
        text_start=0,
        text_end=10,
        authority_role="non_authoritative_preamble",
        total_samples=100,
        planned_samples=100,
        played_samples=40,
        stream_complete=True,
    )
    connection._fragments[fragment.fragment_id] = fragment

    connection._interrupt_audio_fragments([fragment])
    assert (
        next(
            row
            for row in runtime.sessions.turns(connection.session_id)
            if row["id"] == turn["id"]
        )["content"]
        == ""
    )
    fragment.played_samples = 70
    connection._refresh_turn_delivery(turn["id"], interrupted=True)

    retained = next(
        row
        for row in runtime.sessions.turns(connection.session_id)
        if row["id"] == turn["id"]
    )
    assert retained["content"] == ""
    assert retained["heardThrough"] == 0
    assert retained["deliveryState"] == "interrupted"
    fragment.played_samples = 100
    connection._refresh_turn_delivery(turn["id"], interrupted=True)
    fully_acknowledged = next(
        row
        for row in runtime.sessions.turns(connection.session_id)
        if row["id"] == turn["id"]
    )
    assert fully_acknowledged["content"] == "abcdefghij"
    assert fully_acknowledged["heardThrough"] == 10

    unheard = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "",
        delivery_state="pending",
        heard_through=0,
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="neutral_deadline",
        author_provider="gemma_local",
        author_model=runtime.settings.voice_gemma_model,
        authority_role="non_authoritative_preamble",
        voice_segment_kind="bridge",
    )
    connection._gemma_planned_text_by_turn[unheard["id"]] = "Never heard."
    unheard_fragment = AudioFragment(
        fragment_id="gemma-fragment-unheard",
        voice_call_id="",
        turn_id=unheard["id"],
        text="Never heard.",
        epoch=connection.epoch,
        sequence_no=2,
        text_start=0,
        text_end=len("Never heard."),
        authority_role="non_authoritative_preamble",
        total_samples=100,
        planned_samples=100,
        played_samples=0,
        stream_complete=True,
    )
    connection._fragments[unheard_fragment.fragment_id] = unheard_fragment

    connection._interrupt_audio_fragments([unheard_fragment])

    retained_unheard = next(
        row
        for row in runtime.sessions.turns(connection.session_id)
        if row["id"] == unheard["id"]
    )
    assert retained_unheard["content"] == ""
    assert retained_unheard["heardThrough"] == 0
    assert retained_unheard["deliveryState"] == "interrupted"


def test_unheard_gemma_preamble_is_removed_at_turn_cleanup(runtime) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    user_turn = runtime.sessions.add_turn(
        connection.session_id,
        "user",
        "Please keep filling.",
    )
    unheard = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "",
        delivery_state="interrupted",
        heard_through=0,
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="neutral_deadline",
        author_provider="gemma_local",
        author_model=runtime.settings.voice_gemma_model,
        authority_role="non_authoritative_preamble",
        voice_segment_kind="bridge",
    )
    voice_call_id = connection._open_voice_call(
        epoch=connection.epoch,
        user_turn_id=str(user_turn["id"]),
        request_fingerprint="unheard-preamble-cleanup",
        assistant_turn_id=str(unheard["id"]),
    )
    with runtime.database.transaction() as database:
        database.execute(
            """
            INSERT INTO evi_clm_calls(
                id, session_id, request_fingerprint, user_turn_id,
                assistant_turn_id, status, prosody_json, created_at
            ) VALUES (
                'evi-unheard-preamble-cleanup', ?,
                'evi-unheard-preamble-cleanup', ?, ?,
                'streaming', '{}', ?
            )
            """,
            (
                connection.session_id,
                user_turn["id"],
                unheard["id"],
                user_turn["createdAt"],
            ),
        )
    fragment = AudioFragment(
        fragment_id="unheard-preamble-fragment",
        voice_call_id=voice_call_id,
        turn_id=str(unheard["id"]),
        text="This preamble was never fully heard.",
        epoch=connection.epoch,
        sequence_no=1,
        text_start=0,
        text_end=len("This preamble was never fully heard."),
        authority_role="non_authoritative_preamble",
        total_samples=100,
        planned_samples=100,
        played_samples=0,
        stream_complete=True,
        truncated=True,
    )
    connection._fragments[fragment.fragment_id] = fragment
    connection._gemma_planned_text_by_turn[str(unheard["id"])] = fragment.text
    connection._audio_closed_turns.add(str(unheard["id"]))
    connection._record_audio_span(fragment)
    connection._interrupt_audio_fragments([fragment])

    connection._discard_empty_preamble_turn(str(unheard["id"]))

    assert all(
        turn["id"] != unheard["id"]
        for turn in runtime.sessions.turns(connection.session_id)
    )
    assert fragment.fragment_id not in connection._fragments
    assert str(unheard["id"]) not in connection._gemma_planned_text_by_turn
    assert str(unheard["id"]) not in connection._audio_closed_turns
    connection._ack_playback(
        {
            "type": "playback.ack",
            "fragmentId": fragment.fragment_id,
            "playedSamples": 100,
            "dropped": True,
        }
    )
    active_fragments = [
        candidate
        for candidate in connection._fragments.values()
        if candidate.epoch == connection.epoch
        and (
            not candidate.stream_complete
            or candidate.played_samples < candidate.total_samples
        )
    ]
    assert active_fragments == []
    with runtime.database.connect() as database:
        span = database.execute(
            """
            SELECT assistant_turn_id, text, text_start, text_end
            FROM voice_audio_spans
            WHERE voice_call_id = ? AND fragment_id = ?
            """,
            (voice_call_id, fragment.fragment_id),
        ).fetchone()
        voice_call = database.execute(
            """
            SELECT id, assistant_turn_id
            FROM voice_calls
            WHERE id = ?
            """,
            (voice_call_id,),
        ).fetchone()
        evi_call = database.execute(
            """
            SELECT id, assistant_turn_id
            FROM evi_clm_calls
            WHERE id = 'evi-unheard-preamble-cleanup'
            """
        ).fetchone()
        foreign_key_violations = database.execute("PRAGMA foreign_key_check").fetchall()
    assert tuple(span) == (None, "", 0, 0)
    assert tuple(voice_call) == (voice_call_id, None)
    assert tuple(evi_call) == ("evi-unheard-preamble-cleanup", None)
    assert foreign_key_violations == []


def test_startup_reconciliation_detaches_empty_preamble_references(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    user_turn = runtime.sessions.add_turn(
        connection.session_id,
        "user",
        "This request was interrupted by a service restart.",
    )
    unheard = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "",
        delivery_state="pending",
        heard_through=0,
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="neutral_deadline",
        author_provider="gemma_local",
        author_model=runtime.settings.voice_gemma_model,
        authority_role="non_authoritative_preamble",
        voice_segment_kind="bridge",
    )
    voice_call_id = connection._open_voice_call(
        epoch=connection.epoch,
        user_turn_id=str(user_turn["id"]),
        request_fingerprint="restart-empty-preamble",
        assistant_turn_id=str(unheard["id"]),
    )
    runtime.database.upsert_voice_audio_span(
        voice_call_id=voice_call_id,
        assistant_turn_id=str(unheard["id"]),
        epoch=connection.epoch,
        fragment_id="restart-empty-preamble-fragment",
        sequence_no=1,
        text="This hidden audio was never played.",
        text_start=0,
        text_end=len("This hidden audio was never played."),
        sample_start=0,
        sample_end=100,
        sample_rate_hz=24_000,
    )
    with runtime.database.transaction() as database:
        database.execute(
            """
            INSERT INTO evi_clm_calls(
                id, session_id, request_fingerprint, user_turn_id,
                assistant_turn_id, status, prosody_json, created_at
            ) VALUES (
                'evi-restart-empty-preamble', ?,
                'evi-restart-empty-preamble', ?, ?,
                'streaming', '{}', ?
            )
            """,
            (
                connection.session_id,
                user_turn["id"],
                unheard["id"],
                user_turn["createdAt"],
            ),
        )

    receipt = runtime.local_voice.reconcile_interrupted(
        started_before="9999-12-31T23:59:59Z",
    )

    assert receipt["sessions"] == 1
    assert receipt["calls"] == 1
    assert receipt["turns"] == 1
    assert receipt["spans"] == 1
    with runtime.database.connect() as database:
        removed_turn = database.execute(
            "SELECT id FROM transcript_turns WHERE id = ?",
            (unheard["id"],),
        ).fetchone()
        voice_call = database.execute(
            """
            SELECT id, assistant_turn_id, status
            FROM voice_calls
            WHERE id = ?
            """,
            (voice_call_id,),
        ).fetchone()
        span = database.execute(
            """
            SELECT fragment_id, assistant_turn_id
            FROM voice_audio_spans
            WHERE voice_call_id = ?
              AND fragment_id = 'restart-empty-preamble-fragment'
            """,
            (voice_call_id,),
        ).fetchone()
        evi_call = database.execute(
            """
            SELECT id, assistant_turn_id
            FROM evi_clm_calls
            WHERE id = 'evi-restart-empty-preamble'
            """
        ).fetchone()
        foreign_key_violations = database.execute("PRAGMA foreign_key_check").fetchall()

    assert removed_turn is None
    assert tuple(voice_call) == (voice_call_id, None, "error")
    assert tuple(span) == ("restart-empty-preamble-fragment", None)
    assert tuple(evi_call) == ("evi-restart-empty-preamble", None)
    assert foreign_key_violations == []


def test_heard_gemma_preamble_keeps_its_fragment_at_turn_cleanup(
    runtime,
) -> None:
    connection = _connection(runtime)
    heard = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "I heard this.",
        delivery_state="complete",
        heard_through=len("I heard this."),
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="neutral_deadline",
        author_provider="gemma_local",
        author_model=runtime.settings.voice_gemma_model,
        authority_role="non_authoritative_preamble",
        voice_segment_kind="bridge",
    )
    fragment = AudioFragment(
        fragment_id="heard-preamble-fragment",
        voice_call_id="",
        turn_id=str(heard["id"]),
        text="I heard this.",
        epoch=connection.epoch,
        text_start=0,
        text_end=len("I heard this."),
        authority_role="non_authoritative_preamble",
        total_samples=100,
        planned_samples=100,
        played_samples=100,
        stream_complete=True,
    )
    connection._fragments[fragment.fragment_id] = fragment
    connection._gemma_planned_text_by_turn[str(heard["id"])] = fragment.text
    connection._audio_closed_turns.add(str(heard["id"]))

    connection._discard_empty_preamble_turn(str(heard["id"]))

    assert any(
        turn["id"] == heard["id"]
        for turn in runtime.sessions.turns(connection.session_id)
    )
    assert connection._fragments[fragment.fragment_id] is fragment
    assert connection._gemma_planned_text_by_turn[str(heard["id"])] == fragment.text
    assert str(heard["id"]) in connection._audio_closed_turns


def test_durable_voice_events_redact_partial_user_and_unheard_gemma_text(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    connection._record_outbound_event(
        {
            "type": "transcript.stable",
            "stableText": "private provisional hypothesis",
            "phraseText": "private provisional",
            "text": "private",
            "epoch": connection.epoch,
        }
    )
    connection._record_outbound_event(
        {
            "type": "assistant.preamble.clause_ready",
            "operationId": "gemma-private",
            "captureId": "capture-private",
            "text": "This clause has not been heard yet.",
            "authorityRole": "non_authoritative_preamble",
            "epoch": connection.epoch,
        }
    )

    with runtime.database.connect() as database:
        rows = database.execute(
            """
            SELECT event_type, payload_json
            FROM voice_events
            WHERE voice_session_id = ?
            ORDER BY created_at
            """,
            (connection.voice_session_id,),
        ).fetchall()
    payloads = {str(row["event_type"]): json.loads(row["payload_json"]) for row in rows}
    stable = payloads["transcript.stable"]
    clause = payloads["assistant.preamble.clause_ready"]
    assert "stableText" not in stable
    assert "phraseText" not in stable
    assert "text" not in stable
    assert stable["redactedFields"] == [
        "phraseText",
        "stableText",
        "text",
    ]
    assert "text" not in clause
    assert clause["textCharacters"] == len("This clause has not been heard yet.")


def test_gemma_audio_span_persists_only_acknowledged_text(runtime) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    user_turn = runtime.sessions.add_turn(
        connection.session_id,
        "user",
        "Please keep filling.",
    )
    preamble = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "",
        delivery_state="pending",
        heard_through=0,
        author_provider="gemma_local",
        authority_role="non_authoritative_preamble",
    )
    call_id = connection._open_voice_call(
        epoch=connection.epoch,
        user_turn_id=str(user_turn["id"]),
        request_fingerprint="gemma-span-redaction",
        assistant_turn_id=str(preamble["id"]),
    )
    fragment = AudioFragment(
        fragment_id="gemma-redacted-span",
        voice_call_id=call_id,
        turn_id=str(preamble["id"]),
        text="abcdefghij",
        epoch=connection.epoch,
        text_start=0,
        text_end=10,
        authority_role="non_authoritative_preamble",
        total_samples=100,
        planned_samples=100,
        stream_complete=True,
    )
    connection._fragments[fragment.fragment_id] = fragment
    connection._record_audio_span(fragment)
    with runtime.database.connect() as database:
        unheard = database.execute(
            """
            SELECT text, text_start, text_end
            FROM voice_audio_spans
            WHERE voice_call_id = ? AND fragment_id = ?
            """,
            (call_id, fragment.fragment_id),
        ).fetchone()
    assert tuple(unheard) == ("", 0, 0)

    connection._ack_playback(
        {
            "type": "playback.ack",
            "fragmentId": fragment.fragment_id,
            "playedSamples": 40,
        }
    )
    with runtime.database.connect() as database:
        partial = database.execute(
            """
            SELECT text, text_start, text_end
            FROM voice_audio_spans
            WHERE voice_call_id = ? AND fragment_id = ?
            """,
            (call_id, fragment.fragment_id),
        ).fetchone()
    assert tuple(partial) == ("", 0, 0)

    connection._ack_playback(
        {
            "type": "playback.ack",
            "fragmentId": fragment.fragment_id,
            "playedSamples": 100,
        }
    )
    with runtime.database.connect() as database:
        complete = database.execute(
            """
            SELECT text, text_start, text_end
            FROM voice_audio_spans
            WHERE voice_call_id = ? AND fragment_id = ?
            """,
            (call_id, fragment.fragment_id),
        ).fetchone()
    assert tuple(complete) == ("abcdefghij", 0, 10)


def test_initialize_scrubs_legacy_volatile_voice_text_and_orphan_spans(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    assert connection.voice_session_id is not None
    user_turn = runtime.sessions.add_turn(
        connection.session_id,
        "user",
        "A completed user turn.",
    )
    linked_preamble = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "abcdefghij",
        delivery_state="interrupted",
        heard_through=4,
        author_provider="gemma_local",
        authority_role="non_authoritative_preamble",
    )
    orphan_preamble = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "",
        delivery_state="interrupted",
        heard_through=0,
        author_provider="gemma_local",
        authority_role="non_authoritative_preamble",
    )
    complete_preamble = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "fully heard",
        delivery_state="complete",
        heard_through=len("fully heard"),
        author_provider="gemma_local",
        authority_role="non_authoritative_preamble",
    )
    authoritative = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "authoritative text",
        delivery_state="pending",
        heard_through=0,
        author_provider="deepseek",
        authority_role="authoritative_answer",
    )
    call_id = connection._open_voice_call(
        epoch=connection.epoch,
        user_turn_id=str(user_turn["id"]),
        request_fingerprint="legacy-voice-privacy",
    )
    events = {
        "stable": runtime.database.record_voice_event(
            voice_session_id=connection.voice_session_id,
            event_type="transcript.stable",
            voice_call_id=call_id,
            payload={
                "type": "transcript.stable",
                "stableText": "private provisional hypothesis",
                "text": "private provisional",
                "extension": {"kept": True},
            },
        ),
        "clause": runtime.database.record_voice_event(
            voice_session_id=connection.voice_session_id,
            event_type="assistant.preamble.clause_ready",
            voice_call_id=call_id,
            payload={
                "type": "assistant.preamble.clause_ready",
                "text": "unheard Gemma clause",
                "authorityRole": "non_authoritative_preamble",
                "extension": "keep-clause-metadata",
            },
        ),
    }

    spans = (
        (
            "legacy-linked-partial",
            linked_preamble,
            "abcdefghij",
            10,
            40,
            "linked",
        ),
        (
            "legacy-orphan-partial",
            orphan_preamble,
            "orphan secret",
            len("orphan secret"),
            0,
            "orphan",
        ),
        (
            "legacy-complete",
            complete_preamble,
            "fully heard",
            len("fully heard"),
            100,
            "complete",
        ),
        (
            "legacy-authoritative",
            authoritative,
            "authoritative text",
            len("authoritative text"),
            0,
            "authoritative",
        ),
    )
    for sequence, (
        fragment_id,
        turn,
        text,
        text_end,
        played_samples,
        label,
    ) in enumerate(spans):
        runtime.database.upsert_voice_audio_span(
            voice_call_id=call_id,
            assistant_turn_id=str(turn["id"]),
            epoch=connection.epoch,
            fragment_id=fragment_id,
            sequence_no=sequence,
            text=text,
            text_start=0,
            text_end=text_end,
            sample_start=0,
            sample_end=100,
            sample_rate_hz=24_000,
        )
        audio_start_payload = {
            "type": "audio.start",
            "fragmentId": fragment_id,
            "text": text,
            "extension": {"label": label},
        }
        if label != "linked":
            audio_start_payload["authorityRole"] = (
                "authoritative_answer"
                if label == "authoritative"
                else "non_authoritative_preamble"
            )
        runtime.database.record_voice_event(
            voice_session_id=connection.voice_session_id,
            voice_call_id=call_id,
            event_type="audio.start",
            fragment_id=fragment_id,
            payload=audio_start_payload,
        )
        if played_samples:
            with runtime.database.transaction() as database:
                database.execute(
                    """
                    UPDATE voice_audio_spans
                    SET played_samples = ?
                    WHERE voice_call_id = ? AND fragment_id = ?
                    """,
                    (played_samples, call_id, fragment_id),
                )

    with runtime.database.transaction() as database:
        database.execute(
            "DELETE FROM transcript_turns WHERE id = ?",
            (orphan_preamble["id"],),
        )

    runtime.database.initialize()
    runtime.database.initialize()

    with runtime.database.connect() as database:
        persisted_events = database.execute(
            """
                SELECT id, event_type, fragment_id, payload_json
                FROM voice_events
                WHERE voice_session_id = ?
                """,
            (connection.voice_session_id,),
        ).fetchall()
        event_payloads = {
            str(row["id"]): json.loads(str(row["payload_json"]))
            for row in persisted_events
        }
        audio_payloads = {
            str(row["fragment_id"]): json.loads(str(row["payload_json"]))
            for row in persisted_events
            if row["event_type"] == "audio.start"
        }
        persisted_spans = {
            str(row["fragment_id"]): row
            for row in database.execute(
                """
                SELECT fragment_id, assistant_turn_id, text, text_end
                FROM voice_audio_spans
                WHERE voice_call_id = ?
                """,
                (call_id,),
            ).fetchall()
        }
        linked_turn = database.execute(
            """
            SELECT content, heard_through
            FROM transcript_turns
            WHERE id = ?
            """,
            (linked_preamble["id"],),
        ).fetchone()

    stable = event_payloads[str(events["stable"]["id"])]
    clause = event_payloads[str(events["clause"]["id"])]
    assert "stableText" not in stable
    assert "text" not in stable
    assert stable["extension"] == {"kept": True}
    assert "text" not in clause
    assert clause["extension"] == "keep-clause-metadata"
    assert "text" not in audio_payloads["legacy-linked-partial"]
    assert audio_payloads["legacy-linked-partial"]["extension"] == {"label": "linked"}
    assert "text" not in audio_payloads["legacy-orphan-partial"]
    assert "text" not in audio_payloads["legacy-complete"]
    assert audio_payloads["legacy-authoritative"]["text"] == "authoritative text"
    assert persisted_spans["legacy-linked-partial"]["text"] == ""
    assert persisted_spans["legacy-linked-partial"]["text_end"] == 0
    assert persisted_spans["legacy-orphan-partial"]["assistant_turn_id"] is None
    assert persisted_spans["legacy-orphan-partial"]["text"] == ""
    assert persisted_spans["legacy-orphan-partial"]["text_end"] == 0
    assert persisted_spans["legacy-complete"]["text"] == "fully heard"
    assert persisted_spans["legacy-complete"]["text_end"] == len("fully heard")
    assert persisted_spans["legacy-authoritative"]["text"] == "authoritative text"
    assert tuple(linked_turn) == ("", 0)


@pytest.mark.parametrize(
    "text",
    [
        "You should take 50 milligrams every morning.",
        "That contract is definitely legally binding.",
        "Bitcoin now costs exactly sixty thousand dollars.",
        "I’ll send the email once you finish.",
        "I checked the tool, and it succeeded.",
        "That sounds like an anxiety disorder.",
        "I’m thinking, Paris is the capital of France.",
        "I’m following, the server is down.",
    ],
)
def test_gemma_natural_stream_accepts_answers_and_commitments(
    text: str,
) -> None:
    assert _releasable_gemma_clause(text)


def test_gemma_natural_stream_accepts_reflection_and_generic_substance() -> None:
    basis = "I think the server is down and I am deciding what to do"
    assert _releasable_gemma_clause(
        "You’re saying the server is down.",
        basis=basis,
    )
    assert _releasable_gemma_clause(
        "There are several moving parts worth separating here.",
    )


@pytest.mark.parametrize(
    "text",
    [
        "That sounds like a useful way to organize the synthetic catalog.",
        (
            "It sounds like the synthetic librarian is comparing different shelf layouts."
        ),
        (
            "It sounds like the synthetic librarian is locating the missing catalog entry."
        ),
        "It sounds like the synthetic catalog is waiting for the next inventory batch.",
        "That kind of catalog delay can slow the synthetic inventory check.",
    ],
)
def test_synthetic_natural_paraphrases_are_speakable(text: str) -> None:
    basis = (
        "The synthetic catalog uses two inventory passes, "
        "so the final shelf list comes later."
    )
    assert _releasable_gemma_clause(text, basis=basis)


@pytest.mark.parametrize(
    ("text", "basis"),
    [
        (
            "You are saying the server is down.",
            "I do not think the server is down.",
        ),
        (
            "I am thinking the server is down.",
            "Is the server not down?",
        ),
        (
            "You are saying the server was down.",
            "The server was down, but it is up now.",
        ),
    ],
)
def test_gemma_natural_stream_does_not_semantically_police_grounding(
    text: str,
    basis: str,
) -> None:
    assert _releasable_gemma_clause(text, basis=basis)


def test_gemma_grounding_accepts_latest_clause_and_question_inversion() -> None:
    assert _releasable_gemma_clause(
        "You are saying the server is down.",
        basis=("I do not know why, but the server is down and I need help."),
    )
    assert _releasable_gemma_clause(
        "You are asking whether the server is down.",
        basis="Is the server down?",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["audio_preview", "endpoint_audio"])
async def test_audio_modes_release_complete_natural_clauses_without_grounding(
    runtime,
    mode: str,
) -> None:
    connection = _connection(runtime, mode=mode)
    connection._gemma_operation_id = "gemma-audio-grounding"
    connection._gemma_capture_serial = 1

    await connection._accept_gemma_clause(
        operation_id="gemma-audio-grounding",
        capture_id="capture-audio",
        sequence=1,
        text="You’re saying the server is down.",
        elapsed_ms=10,
    )
    assert [clause.text for clause in connection._gemma_clauses] == [
        "You’re saying the server is down."
    ]


@pytest.mark.asyncio
async def test_completed_gemma_request_discards_an_incomplete_tail(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    connection._gemma_operation_id = "gemma-incomplete"
    connection._current_capture_id = "capture-incomplete"
    await connection._handle_gemma_event(
        {
            "type": "gemma.completed",
            "operationId": "gemma-incomplete",
            "captureId": "capture-incomplete",
            "text": "I’m still working through the unfinished",
        }
    )
    assert connection._gemma_clauses == []
    assert connection._gemma_metrics["gemmaDiscardedTailCharacters"] == len(
        "I’m still working through the unfinished"
    )
    await asyncio.sleep(0)
    terminal = next(
        event
        for event in connection.browser.events
        if event.get("operationId") == "gemma-incomplete"
        and event.get("type") == "assistant.preamble.discarded"
    )
    assert terminal["reason"] == "incomplete_clause"
    assert terminal["acceptedClauseCount"] == 0
    with runtime.database.connect() as database:
        durable = database.execute(
            """
            SELECT payload_json
            FROM voice_events
            WHERE voice_session_id = ?
              AND event_type = 'assistant.preamble.discarded'
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (connection.voice_session_id,),
        ).fetchone()
    assert durable is not None
    assert json.loads(durable["payload_json"])["operationId"] == ("gemma-incomplete")


@pytest.mark.asyncio
async def test_gemma_streams_first_pcm_then_handoff_interrupts_immediately(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    connection._gemma_capture_serial = 1
    connection._gemma_operation_id = "gemma-live"
    user_turn = runtime.sessions.add_turn(
        connection.session_id,
        "user",
        "A completed voice turn.",
    )
    preamble = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "",
        delivery_state="pending",
        heard_through=0,
        delivery_plan=DeliveryPlan.neutral().as_dict(),
        delivery_plan_source="neutral_deadline",
        author_provider="gemma_local",
        authority_role="non_authoritative_preamble",
        authorship_cycle_id="job-handoff",
        voice_segment_kind="bridge",
    )
    first_pcm = asyncio.Event()
    qwen_cancelled = asyncio.Event()

    class StreamingSynthesizer:
        async def stream_pcm(self, *_args, **_kwargs):
            try:
                yield b"\x01\x00" * 240
                first_pcm.set()
                await asyncio.Event().wait()
            finally:
                qwen_cancelled.set()

    runtime.speech_synthesizer = StreamingSynthesizer()
    texts = [
        "I’m listening while you finish that thought.",
        "There are several moving parts worth separating here.",
    ]
    connection._gemma_clauses = [
        GemmaPreambleClause(
            operation_id=f"gemma-{index}",
            capture_id="capture-handoff",
            input_mode="stable_text",
            sequence=index,
            text=text,
            delivery_plan=DeliveryPlan.neutral(),
        )
        for index, text in enumerate(texts, start=1)
    ]
    play_task = asyncio.create_task(
        connection._play_gemma_preamble(
            turn_id=str(preamble["id"]),
            job_id="job-handoff",
            user_turn_id=str(user_turn["id"]),
            triggering_revision_id=None,
            epoch=connection.epoch,
        )
    )
    connection._active_preamble_play_task = play_task

    await asyncio.wait_for(first_pcm.wait(), timeout=1)
    assert connection.browser.audio == [b"\x01\x00" * 240]
    assert not play_task.done()

    await connection._stop_gemma_for_answer(
        epoch=connection.epoch,
        capture_serial=1,
    )
    await asyncio.wait_for(qwen_cancelled.wait(), timeout=1)
    await asyncio.gather(play_task, return_exceptions=True)
    if connection._outbound_json_task is not None:
        await connection._outbound_json_task

    starts = [
        event
        for event in connection.browser.events
        if event.get("type") == "audio.start"
    ]
    assert len(starts) == 1
    assert connection._gemma_clauses[0].played is False
    assert connection._gemma_clauses[1].played is False
    active_fragment = next(
        fragment
        for fragment in connection._fragments.values()
        if fragment.authority_role == "non_authoritative_preamble"
    )
    assert active_fragment.truncated is True
    assert any(
        event.get("type") == "assistant.preamble.abort_fragment"
        for event in connection.browser.events
    )
    handoff = next(
        event
        for event in connection.browser.events
        if event.get("type") == "assistant.preamble.handoff"
    )
    assert handoff["strategy"] == "interrupt_immediately"


@pytest.mark.asyncio
async def test_answer_without_preamble_operation_emits_no_handoff(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._gemma_capture_serial = 1

    async def no_op(*_args, **_kwargs) -> None:
        return None

    connection._terminalize_gemma_playback = no_op

    await connection._stop_gemma_for_answer(
        epoch=connection.epoch,
        capture_serial=1,
    )

    assert not any(
        event.get("type") == "assistant.preamble.handoff"
        for event in connection.browser.events
    )


@pytest.mark.asyncio
async def test_first_authoritative_pcm_streams_before_qwen_finishes(
    runtime,
) -> None:
    connection = _connection(runtime)
    first_pcm = asyncio.Event()
    finish_qwen = asyncio.Event()

    class StreamingSynthesizer:
        async def stream_pcm(self, *_args, **_kwargs):
            yield b"\x02\x00" * 120
            first_pcm.set()
            await finish_qwen.wait()
            yield b"\x03\x00" * 120

    runtime.speech_synthesizer = StreamingSynthesizer()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    completed_preamble = asyncio.create_task(asyncio.sleep(0))
    speech = asyncio.create_task(
        connection._speech_queue_loop(
            queue,
            preamble_play_task=completed_preamble,
            epoch=connection.epoch,
        )
    )
    await queue.put(
        {
            "turnId": "turn-authoritative-stream",
            "text": "The authoritative answer streams.",
            "textStart": 0,
            "textEnd": 33,
            "events": [],
            "delivery": DeliveryPlan.neutral(),
            "deliveryPlanSource": "neutral_deadline",
            "authorityRole": "authoritative_answer",
        }
    )

    await asyncio.wait_for(first_pcm.wait(), timeout=1)
    assert connection.browser.audio == [b"\x02\x00" * 120]
    assert not speech.done()

    finish_qwen.set()
    await queue.put(None)
    await asyncio.wait_for(speech, timeout=1)
    assert connection.browser.audio == [
        b"\x02\x00" * 120,
        b"\x03\x00" * 120,
    ]


@pytest.mark.asyncio
async def test_authoritative_playback_ack_emits_one_terminal_event(
    runtime,
) -> None:
    connection = _connection(runtime)
    connection._open_voice_session()
    user_turn = runtime.sessions.add_turn(
        connection.session_id,
        "user",
        "Please answer.",
    )
    assistant = runtime.sessions.add_turn(
        connection.session_id,
        "assistant",
        "The authoritative answer.",
        delivery_state="pending",
        heard_through=0,
        author_provider="deepseek",
        authority_role="authoritative_answer",
    )
    voice_call_id = connection._open_voice_call(
        epoch=connection.epoch,
        user_turn_id=str(user_turn["id"]),
        request_fingerprint="playback-terminal-test",
        assistant_turn_id=str(assistant["id"]),
    )
    connection.voice_call_id = voice_call_id
    connection._voice_call_started_monotonic[voice_call_id] = time.perf_counter()
    fragment = AudioFragment(
        fragment_id="answer-fragment",
        voice_call_id=voice_call_id,
        turn_id=str(assistant["id"]),
        text="The authoritative answer.",
        epoch=connection.epoch,
        text_start=0,
        text_end=len("The authoritative answer."),
        authority_role="authoritative_answer",
        total_samples=100,
        planned_samples=100,
        stream_complete=True,
    )
    connection._fragments[fragment.fragment_id] = fragment
    connection._record_audio_span(fragment)
    connection._audio_closed_turns.add(str(assistant["id"]))
    ack = {
        "type": "playback.ack",
        "fragmentId": fragment.fragment_id,
        "playedSamples": 100,
    }

    connection._ack_playback(ack)
    connection._ack_playback(ack)
    await asyncio.sleep(0)

    terminal = [
        event
        for event in connection.browser.events
        if event.get("type") == "audio.playback.completed"
    ]
    assert len(terminal) == 1
    assert terminal[0]["fragmentId"] == fragment.fragment_id
    assert terminal[0]["authorityRole"] == "authoritative_answer"
    assert isinstance(terminal[0]["elapsedMs"], int)
    with runtime.database.connect() as database:
        durable_count = database.execute(
            """
            SELECT COUNT(*)
            FROM voice_events
            WHERE voice_session_id = ?
              AND event_type = 'audio.playback.completed'
            """,
            (connection.voice_session_id,),
        ).fetchone()[0]
    assert durable_count == 1


@pytest.mark.asyncio
async def test_voice_transcript_adjudication_is_pinned_to_deepseek(
    runtime,
) -> None:
    class DeepSeekBrain:
        configured = True
        supports_usage_context = True
        called = False

        async def stream(self, messages, **options):
            del messages, options
            self.called = True
            yield ProviderEvent(
                type="text_delta",
                data={
                    "text": json.dumps(
                        {
                            "decision": "keep_fast",
                            "text": "I said fifteen.",
                            "changeClass": "material",
                            "confidence": 0.99,
                            "repairNeeded": False,
                            "ambiguousSpans": [],
                            "clarificationQuestion": None,
                        }
                    )
                },
            )
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    class TypedChatBrain:
        configured = True
        supports_usage_context = True

        async def stream(self, messages, **options):
            del messages, options
            raise AssertionError("The typed-chat brain must not adjudicate voice")
            yield  # pragma: no cover

    deepseek = DeepSeekBrain()
    runtime.conversation_agents["deepseek"].brain = deepseek
    runtime.conversation_agents["glm"].brain = TypedChatBrain()
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"],
        conversation_brain="glm",
    )
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "I said fifteen.",
    )

    decision = await TranscriptSupervisor(runtime).decide(
        session["id"],
        user_turn["id"],
        "I said fifteen.",
        "I said fifty.",
    )

    assert deepseek.called is True
    assert decision["decision"] == "keep_fast"
    with runtime.database.connect() as database:
        disclosure = database.execute(
            """
                SELECT provider, purpose
                FROM external_disclosures
                WHERE session_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (session["id"],),
        ).fetchone()
    assert disclosure is not None
    assert tuple(disclosure) == (
        "deepseek",
        "voice_transcript_adjudication",
    )
