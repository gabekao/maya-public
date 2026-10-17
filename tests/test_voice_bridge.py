from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

import maya.local_voice as local_voice
from maya.config import Settings
from maya.context import ContextCompiler
from maya.delivery import DeliveryPlan
from maya.generation import TextGenerationService
from maya.local_voice import (
    LocalVoiceConnection,
    LocalVoiceService,
    _should_request_transcript_refinement,
    _stable_prefix_compatible,
    _transcript_metadata,
)
from maya.providers.speech import QwenSpeechSynthesizer
from maya.voice_intelligence import (
    VoiceBridgeCandidate,
    VoiceBridgeCoordinator,
    _validate_transcript_decision,
    classify_transcript_change,
)


def _candidate(
    basis: str,
    text: str = "Okay—let me think that through.",
) -> VoiceBridgeCandidate:
    return VoiceBridgeCandidate(
        operation_id="voice-bridge-test",
        basis=basis,
        kind="deliberate",
        text=text,
        delivery_plan=DeliveryPlan.neutral(),
        performance_events=[],
        provider="test",
        model="test",
        raw_text=text,
    )


@pytest.mark.asyncio
async def test_local_voice_status_explains_empty_connection_errors(
    settings: Settings,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("", request=request)

    synthesizer = QwenSpeechSynthesizer(
        settings,
        transport=httpx.MockTransport(handler),
    )

    status = await synthesizer.status()

    assert status["state"] == "unavailable"
    assert status["error"] == (
        "The local voice sidecar did not accept a connection (ConnectError)."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_status", "expected"),
    [
        (
            {"enabled": True, "ready": True, "authoritative": True},
            "faster-whisper-large-v3-turbo-gpu",
        ),
        (
            {"enabled": True, "ready": False, "authoritative": False},
            "unavailable",
        ),
        (
            {"enabled": False, "ready": False, "authoritative": False},
            "unavailable",
        ),
    ],
)
async def test_local_voice_status_reports_only_ready_gpu_as_authoritative(
    settings: Settings,
    primary_status: dict[str, object],
    expected: str,
) -> None:
    class Synthesizer:
        async def status(self) -> dict[str, object]:
            return {
                "state": "ready",
                "sidecar": {"transcript_primary": primary_status},
            }

    runtime = SimpleNamespace(
        settings=settings,
        app_settings={"local_voice_default_preset": "balanced"},
        speech_synthesizer=Synthesizer(),
    )

    status = await LocalVoiceService(runtime).status()

    assert status["input"]["recognizer"] == expected
    assert status["input"]["authoritativeRecognizer"] == expected
    assert status["gemma"]["role"] == "performed_utterance_perception"
    assert status["gemma"]["preambleEnabled"] is False


@pytest.mark.asyncio
async def test_response_cancel_forwards_primary_transcription_cancellation(
    runtime,
) -> None:
    class Browser:
        def __init__(self) -> None:
            self.events: list[dict[str, object]] = []
            self.messages = iter(
                [
                    {"type": "websocket.receive", "text": '{"type":"response.cancel"}'},
                    {"type": "websocket.receive", "text": '{"type":"session.stop"}'},
                ]
            )

        async def receive(self) -> dict[str, object]:
            return next(self.messages)

        async def send_json(self, payload: dict[str, object]) -> None:
            self.events.append(payload)

    class InputSocket:
        def __init__(self) -> None:
            self.events: list[dict[str, object]] = []

        async def send(self, payload: str) -> None:
            self.events.append(json.loads(payload))
            await asyncio.sleep(1)

    async def no_op(*args, **kwargs) -> None:
        del args, kwargs

    browser = Browser()
    upstream = InputSocket()
    connection = LocalVoiceConnection(
        runtime,
        browser,  # type: ignore[arg-type]
        TextGenerationService(runtime),
    )
    connection._input_socket = upstream
    connection._input_turn_active = True
    connection._current_capture_id = "capture-active"
    connection._cancel_voice_speculation = no_op  # type: ignore[method-assign]
    connection._cancel_current = no_op  # type: ignore[method-assign]
    connection._cancel_gemma = no_op  # type: ignore[method-assign]

    await connection._browser_loop()
    await connection._outbound_json_events.join()

    assert connection._input_turn_active is False
    assert connection._cancel_input_turn is False
    assert connection._cancelled_input_capture_ids == {"capture-active"}
    assert upstream.events == [
        {
            "type": "transcript.primary.cancel",
            "turnId": "capture-active",
        }
    ]
    cancelled = next(
        event for event in browser.events if event["type"] == "response.cancelled"
    )
    assert cancelled["captureId"] == "capture-active"
    assert cancelled["reason"] == "response.cancel"

    class FinalSocket:
        def __aiter__(self):
            async def events():
                yield json.dumps(
                    {
                        "type": "transcript.final",
                        "captureId": "capture-active",
                        "text": "This stale transcript must not reach DeepSeek.",
                    }
                )

            return events()

    async def fail_start_response(*args, **kwargs) -> None:
        del args, kwargs
        raise AssertionError("a cancelled endpoint transcript must not start DeepSeek")

    connection._input_socket = FinalSocket()
    connection._start_response = fail_start_response  # type: ignore[method-assign]
    await connection._input_loop()
    await connection._outbound_json_events.join()

    ignored = next(
        event
        for event in browser.events
        if event["type"] == "transcript.final.ignored"
    )
    assert ignored["captureId"] == "capture-active"
    assert ignored["reason"] == "response_cancelled"
    assert connection._cancelled_input_capture_ids == set()


@pytest.mark.asyncio
async def test_no_speech_endpoint_never_starts_or_cancels_an_answer(
    runtime,
) -> None:
    class Browser:
        def __init__(self) -> None:
            self.events: list[dict[str, object]] = []

        async def send_json(self, payload: dict[str, object]) -> None:
            self.events.append(payload)

    class InputSocket:
        def __aiter__(self):
            async def events():
                yield json.dumps(
                    {
                        "type": "speech.start",
                        "captureId": "capture-no-speech",
                    }
                )
                yield json.dumps(
                    {
                        "type": "speech.end",
                        "captureId": "capture-no-speech",
                    }
                )
                yield json.dumps(
                    {
                        "type": "transcript.no_speech",
                        "captureId": "capture-no-speech",
                        "source": "acoustic_gate",
                        "reason": "insufficient_acoustic_evidence",
                        "audioEvidence": {
                            "eligible": False,
                            "activeDurationMs": 200,
                            "energeticDurationMs": 20,
                        },
                    }
                )

            return events()

    async def no_op(*args, **kwargs) -> None:
        del args, kwargs

    async def fail_answer_mutation(*args, **kwargs) -> None:
        del args, kwargs
        raise AssertionError(
            "no-speech capture must not start or cancel an answer"
        )

    browser = Browser()
    connection = LocalVoiceConnection(
        runtime,
        browser,  # type: ignore[arg-type]
        TextGenerationService(runtime),
    )
    connection._input_socket = InputSocket()
    connection._terminalize_gemma_playback = no_op  # type: ignore[method-assign]
    connection._cancel_voice_speculation = no_op  # type: ignore[method-assign]
    connection._cancel_gemma = no_op  # type: ignore[method-assign]
    connection._refresh_gemma_context = no_op  # type: ignore[method-assign]
    connection._refresh_transcript_context = no_op  # type: ignore[method-assign]
    connection._start_response = fail_answer_mutation  # type: ignore[method-assign]
    connection._cancel_current = fail_answer_mutation  # type: ignore[method-assign]

    await connection._input_loop()
    await connection._outbound_json_events.join()

    no_speech = next(
        event
        for event in browser.events
        if event["type"] == "transcript.no_speech"
    )
    assert no_speech["captureId"] == "capture-no-speech"
    assert no_speech["reason"] == "insufficient_acoustic_evidence"
    assert connection._input_turn_active is False
    assert connection._stable_transcript == ""
    assert "capture-no-speech" in connection._finalized_capture_ids


def test_bridge_endpoint_validation_rejects_resets_protected_changes_and_pivots() -> None:
    basis = "I need to move 3 meetings tomorrow and work out the timing"
    candidate = _candidate(basis)

    assert VoiceBridgeCoordinator.validate_endpoint(
        candidate,
        basis + " before I call them",
    ) == (True, "accepted")
    assert VoiceBridgeCoordinator.validate_endpoint(
        candidate,
        "I need to move 4 meetings tomorrow and work out the timing",
    )[0] is False
    assert VoiceBridgeCoordinator.validate_endpoint(
        candidate,
        basis + " actually, scratch that",
    ) == (False, "late_pivot")
    assert VoiceBridgeCoordinator.validate_endpoint(
        _candidate("Actually I need to move these meetings and work out the timing"),
        "Actually I need to move these meetings and work out the timing carefully",
    ) == (False, "late_pivot")
    assert VoiceBridgeCoordinator.validate_endpoint(
        candidate,
        basis,
        asr_reset=True,
    ) == (False, "asr_reset")


def test_bridge_endpoint_requires_the_stable_transcript_as_an_exact_token_prefix() -> None:
    basis = "Please ask Alex for three hours of timing help tomorrow morning"
    candidate = _candidate(basis)

    assert VoiceBridgeCoordinator.validate_endpoint(
        candidate,
        "Please ask Gage for three hours of timing help tomorrow morning please",
    ) == (False, "basis_diverged")
    assert VoiceBridgeCoordinator.validate_endpoint(
        candidate,
        "Please ask Alex for four hours of timing help tomorrow morning please",
    ) == (False, "basis_diverged")
    assert VoiceBridgeCoordinator.validate_endpoint(
        candidate,
        basis + ", if there is time.",
    ) == (True, "accepted")


def test_bridge_validator_rejects_commitments_and_disfluencies() -> None:
    basis = "I am wondering how to approach this complicated situation safely"

    unsafe_bridges = [
        "You should definitely do it.",
        "You could restart it.",
        "That sounds like anxiety.",
        "I'll get that for you.",
        "I strongly agree.",
        "You're right.",
        "That's anxiety.",
        "The server is down.",
        "I can do that for you.",
        "We can fix it later.",
        "You are correct.",
    ]
    for text in unsafe_bridges:
        assert not VoiceBridgeCoordinator._safe_bridge(
            "reflect",
            text,
            basis,
            [],
        )
    assert not VoiceBridgeCoordinator._safe_bridge(
        "reflect",
        "Uh, I—I hear you.",
        basis,
        [],
    )
    grounded_basis = (
        "I think the server is down and I am wondering whether to retry it"
    )
    assert VoiceBridgeCoordinator._safe_bridge(
        "reflect",
        "You're saying the server is down.",
        grounded_basis,
        [],
    )
    assert VoiceBridgeCoordinator._safe_bridge(
        "deliberate",
        "Okay—let me think that through.",
        grounded_basis,
        [],
    )
    assert not VoiceBridgeCoordinator._safe_bridge(
        "deliberate",
        "Let me think. The server is down.",
        grounded_basis,
        [],
    )


def test_stable_prefix_compatibility_allows_extension_but_not_revision() -> None:
    basis = "I am testing the bridge with one committed phrase"

    assert _stable_prefix_compatible(
        basis,
        basis + " and now I am extending it",
    )
    assert not _stable_prefix_compatible(
        basis,
        "I am testing a different bridge phrase",
    )


def test_gpu_final_provenance_skips_post_response_adjudication() -> None:
    metadata = _transcript_metadata(
        {
            "type": "transcript.final",
            "captureId": "capture-1",
            "text": "The authoritative transcript.",
            "source": "faster_whisper_gpu",
            "authority": "endpoint",
            "refinementAvailable": False,
            "transcriptionAttempts": 1,
            "model": {
                "id": "dropbox-dash/faster-whisper-large-v3-turbo",
                "revision": "pinned-revision",
                "device": "cuda",
                "computeType": "int8_float16",
            },
            "timing": {
                "endpointToFinalMs": 281,
                "remoteQueueMs": 2,
                "remoteInferenceMs": 210,
                "remoteTotalMs": 212,
            },
        }
    )

    assert metadata["sourceKind"] == "whisper_candidate"
    assert metadata["provider"] == "faster-whisper"
    assert metadata["metadata"]["transcriptSource"] == "faster_whisper_gpu"
    assert metadata["metadata"]["timing"]["remoteInferenceMs"] == 210.0
    assert metadata["metadata"]["transcriptionAttempts"] == 1
    assert not _should_request_transcript_refinement(
        generation_kind="primary",
        capture_id="capture-1",
        enabled=True,
        transcript_metadata=metadata,
    )

    fallback = _transcript_metadata(
        {
            "source": "moonshine_fallback",
            "refinementAvailable": True,
            "fallbackReason": "primary_timeout",
        }
    )
    assert fallback["sourceKind"] == "moonshine_fast"
    assert _should_request_transcript_refinement(
        generation_kind="primary",
        capture_id="capture-2",
        enabled=True,
        transcript_metadata=fallback,
    )


@pytest.mark.asyncio
async def test_empty_vad_capture_does_not_cancel_active_response(runtime) -> None:
    class Browser:
        def __init__(self) -> None:
            self.events: list[dict[str, object]] = []

        async def send_json(self, payload: dict[str, object]) -> None:
            self.events.append(payload)

    class InputSocket:
        def __aiter__(self):
            async def events():
                yield json.dumps(
                    {
                        "type": "speech.start",
                        "captureId": "capture-empty",
                    }
                )
                yield json.dumps(
                    {
                        "type": "error",
                        "code": "input.empty_transcript",
                        "message": "No transcript",
                        "captureId": "capture-empty",
                    }
                )

            return events()

    browser = Browser()
    connection = LocalVoiceConnection(
        runtime,
        browser,
        TextGenerationService(runtime),
    )
    connection._input_socket = InputSocket()
    cancellation_reasons: list[str] = []

    async def cancel_bridge(*, allow_retry: bool = False) -> None:
        del allow_retry

    async def cancel_current(*, reason: str, notify: bool = True) -> None:
        del notify
        cancellation_reasons.append(reason)

    connection._cancel_bridge = cancel_bridge
    connection._cancel_current = cancel_current

    await connection._input_loop()
    await connection._outbound_json_events.join()

    assert cancellation_reasons == []
    assert browser.events[-1]["code"] == "input.empty_transcript"


def test_transcript_material_classification_is_conservative() -> None:
    assert (
        classify_transcript_change("Keep these apart.", "Keep these a part.")
        != "surface"
    )
    assert (
        classify_transcript_change(
            "I rarely take it before lunch.",
            "I take it before lunch.",
        )
        == "material"
    )
    assert (
        classify_transcript_change(
            "Set it for two hours tomorrow.",
            "Set it for three minutes tomorrow.",
        )
        == "material"
    )


def test_accepted_alias_differences_are_material_case_insensitively() -> None:
    fast = (
        "Please remember that I wanted to ask alex about the long project "
        "after the planning meeting today."
    )
    whisper = (
        "Please remember that I wanted to ask gape about the long project "
        "after the planning meeting today."
    )

    assert classify_transcript_change(fast, whisper) == "lexical"
    assert (
        classify_transcript_change(
            fast,
            whisper,
            accepted_aliases=["Alex"],
        )
        == "material"
    )


def test_transcript_decision_handles_nonnumeric_confidence_and_alias_corrections() -> None:
    nonnumeric = _validate_transcript_decision(
        {
            "decision": "keep_fast",
            "text": "ignored",
            "changeClass": "lexical",
            "confidence": "high",
        },
        "fast candidate",
        "whisper candidate",
        fallback_class="lexical",
    )
    assert nonnumeric["confidence"] == 0.0

    corrected = _validate_transcript_decision(
        {
            "decision": "corrected",
            "text": (
                "Please remember that I wanted to ask Alex about the long "
                "project after the planning meeting today."
            ),
            "changeClass": "lexical",
            "confidence": 0.91,
        },
        (
            "Please remember that I wanted to ask gape about the long project "
            "after the planning meeting today."
        ),
        (
            "Please remember that I wanted to ask game about the long project "
            "after the planning meeting today."
        ),
        fallback_class="lexical",
        accepted_aliases=["alex"],
    )
    assert corrected["decision"] == "corrected"
    assert corrected["changeClass"] == "material"
    assert corrected["repairNeeded"] is False

    response_invalidated = _validate_transcript_decision(
        {
            "decision": "use_whisper",
            "changeClass": "material",
            "confidence": 0.96,
            "repairNeeded": True,
        },
        "Set it for two hours tomorrow.",
        "Set it for three minutes tomorrow.",
        fallback_class="material",
    )
    assert response_invalidated["repairNeeded"] is True

    harmless_rewording = _validate_transcript_decision(
        {
            "decision": "use_whisper",
            "changeClass": "material",
            "confidence": 0.99,
            "repairNeeded": False,
        },
        "Listen in here if that is happening.",
        "Listen and hear if that is happening.",
        fallback_class="material",
    )
    assert harmless_rewording["repairNeeded"] is False


def test_acknowledged_bridge_and_continuation_coalesce_for_context() -> None:
    turns = [
        {
            "id": "bridge",
            "role": "assistant",
            "content": "I hear the shape of that.",
            "heardThrough": 25,
            "authorshipCycleId": "cycle-1",
            "voiceSegmentKind": "bridge",
        },
        {
            "id": "continuation",
            "role": "assistant",
            "content": "The important part comes next.",
            "heardThrough": 13,
            "authorshipCycleId": "cycle-1",
            "voiceSegmentKind": "continuation",
        },
    ]

    coalesced = ContextCompiler._coalesce_voice_cycles(turns)

    assert len(coalesced) == 1
    assert coalesced[0]["voiceSegmentKind"] == "bridge_continuation"
    assert coalesced[0]["content"] == (
        "I hear the shape of that. The important"
    )


def test_gemma_and_deepseek_segments_never_coalesce_across_authority() -> None:
    turns = [
        {
            "id": "gemma-bridge",
            "role": "assistant",
            "content": "I am following the distinction you are making.",
            "heardThrough": 43,
            "authorshipCycleId": "cycle-1",
            "voiceSegmentKind": "bridge",
            "authorityRole": "non_authoritative_preamble",
        },
        {
            "id": "deepseek-answer",
            "role": "assistant",
            "content": "Here is the authoritative answer.",
            "heardThrough": 33,
            "authorshipCycleId": "cycle-1",
            "voiceSegmentKind": "continuation",
            "authorityRole": "authoritative_answer",
        },
    ]

    coalesced = ContextCompiler._coalesce_voice_cycles(turns)

    assert len(coalesced) == 2
    assert coalesced[0]["authorityRole"] == "non_authoritative_preamble"
    assert coalesced[1]["authorityRole"] == "authoritative_answer"
    assert "Gemma" in ContextCompiler._conversation_history_content(
        coalesced[0]
    )


def test_bridge_context_stays_under_the_small_context_ceiling(runtime) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    for index in range(8):
        runtime.sessions.add_turn(
            session["id"],
            "user" if index % 2 == 0 else "assistant",
            f"turn-{index} " + ("🧠" * 2_000),
        )

    compiled = runtime.context.compile_voice_bridge(
        session["id"],
        (
            "This is a stable partial transcript with enough words to start "
            "safely. " + ("🧠" * 1_500)
        ),
    )

    assert len(compiled["messages"]) <= 8
    assert (
        sum(
            ContextCompiler._estimate_message_tokens(message)
            for message in compiled["messages"]
        )
        <= 5_000
    )


@pytest.mark.asyncio
async def test_input_path_events_share_capture_start_elapsed_clock(
    runtime,
    monkeypatch,
) -> None:
    now = [10.0]

    class Browser:
        def __init__(self) -> None:
            self.events: list[dict[str, object]] = []

        async def send_json(self, payload: dict[str, object]) -> None:
            self.events.append(payload)

    class InputSocket:
        def __aiter__(self):
            async def events():
                for observed, payload in [
                    (
                        10.0,
                        {
                            "type": "speech.start",
                            "captureId": "capture-timed",
                        },
                    ),
                    (
                        10.025,
                        {
                            "type": "transcript.delta",
                            "captureId": "capture-timed",
                            "text": "A",
                            "transcript": "A",
                        },
                    ),
                    (
                        10.125,
                        {
                            "type": "transcript.stable",
                            "captureId": "capture-timed",
                            "text": "A stable phrase",
                            "transcript": "A stable phrase",
                        },
                    ),
                    (
                        10.2,
                        {
                            "type": "transcript.reset",
                            "captureId": "capture-timed",
                        },
                    ),
                    (
                        10.45,
                        {
                            "type": "speech.end",
                            "captureId": "capture-timed",
                        },
                    ),
                    (
                        10.46,
                        {
                            "type": "transcript.primary.started",
                            "captureId": "capture-timed",
                        },
                    ),
                    (
                        10.5,
                        {
                            "type": "transcript.final",
                            "captureId": "capture-timed",
                            "text": "A final phrase",
                        },
                    ),
                ]:
                    now[0] = observed
                    yield json.dumps(payload)

            return events()

    async def no_op(*args, **kwargs) -> None:
        del args, kwargs

    monkeypatch.setattr(
        local_voice.time,
        "perf_counter",
        lambda: now[0],
    )
    browser = Browser()
    connection = LocalVoiceConnection(
        runtime,
        browser,
        TextGenerationService(runtime),
    )
    connection.gemma_input_mode = "timing_test"
    connection._input_socket = InputSocket()
    connection._terminalize_gemma_playback = no_op
    connection._cancel_gemma = no_op
    connection._refresh_gemma_context = no_op
    connection._refresh_transcript_context = no_op
    connection._cancel_current = no_op
    connection._release_pending_gemma_clauses = no_op
    connection._start_response = no_op

    await connection._input_loop()
    await connection._outbound_json_events.join()

    timing_events = {
        str(event["type"]): event
        for event in browser.events
        if event.get("type")
        in {
            "speech.start",
            "transcript.delta",
            "transcript.stable",
            "transcript.reset",
            "speech.end",
            "transcript.primary.started",
            "transcript.final",
        }
    }
    assert {
        event_type: event["elapsedMs"]
        for event_type, event in timing_events.items()
    } == {
        "speech.start": 0,
        "transcript.delta": 25,
        "transcript.stable": 125,
        "transcript.reset": 200,
        "speech.end": 450,
        "transcript.primary.started": 460,
        "transcript.final": 500,
    }
    assert {
        event["captureId"] for event in timing_events.values()
    } == {"capture-timed"}
    assert connection._input_capture_started_monotonic == {}


def test_input_capture_elapsed_clocks_are_bounded_and_restartable(
    runtime,
) -> None:
    connection = LocalVoiceConnection(
        runtime,
        object(),
        TextGenerationService(runtime),
    )

    assert (
        connection._input_capture_elapsed_ms(
            "capture-equivalent",
            observed_monotonic=20.0,
        )
        == 0
    )
    assert (
        connection._input_capture_elapsed_ms(
            "capture-equivalent",
            observed_monotonic=20.042,
        )
        == 42
    )
    assert (
        connection._input_capture_elapsed_ms(
            "capture-equivalent",
            observed_monotonic=30.0,
            restart=True,
        )
        == 0
    )
    assert (
        connection._input_capture_elapsed_ms(
            "capture-equivalent",
            observed_monotonic=29.0,
        )
        == 0
    )

    for index in range(
        local_voice._MAX_INPUT_CAPTURE_CLOCKS + 1
    ):
        connection._input_capture_elapsed_ms(
            f"capture-{index}",
            observed_monotonic=float(index),
            restart=True,
        )

    assert len(connection._input_capture_started_monotonic) == (
        local_voice._MAX_INPUT_CAPTURE_CLOCKS
    )
    assert "capture-equivalent" not in (
        connection._input_capture_started_monotonic
    )
