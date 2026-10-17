from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import numpy as np
import pytest
from voice_sidecar.app import _validate_listen_config
from voice_sidecar.config import GEMMA_MODEL_ID, GEMMA_MODEL_REVISION
from voice_sidecar.gemma import (
    GEMMA_CANCEL_CLEANUP_TIMEOUT_SECONDS,
    GEMMA_MAX_PENDING_JOBS,
    GEMMA_TRANSCRIPT_PROMPT_VERSION,
    GEMMA_TRANSCRIPT_SCHEMA,
    MAX_GEMMA_OUTPUT_TOKENS,
    GemmaAudioTranscriber,
    GemmaCancelled,
    GemmaCapacityError,
    GemmaContext,
    GemmaRequest,
    GemmaRuntimeError,
    GemmaScheduler,
    GemmaSessionConfig,
    validate_gemma_context,
)
from voice_sidecar.input_pipeline import (
    InputRuntime,
    InputSession,
    InputSessionCapacityError,
)


class _Vad:
    def __init__(self) -> None:
        self.triggered = False

    def feed(self, _pcm: bytes) -> tuple[bool, bool, bool]:
        started = not self.triggered
        self.triggered = True
        return True, started, False

    def reset(self) -> None:
        self.triggered = False


def _context() -> GemmaContext:
    return GemmaContext(
        revision="ctx-1",
        messages=(
            {
                "role": "system",
                "content": "Respond directly and naturally as Maya.",
            },
        ),
    )


def _session(
    scheduler: GemmaScheduler,
    *,
    input_mode: str,
) -> InputSession:
    return InputSession(
        loop=asyncio.get_running_loop(),
        vad=_Vad(),
        smart_turn=None,
        statuses={},
        max_turn_seconds=40,
        transcript_refiner=None,
        gemma_scheduler=scheduler,
        gemma_config=GemmaSessionConfig(
            enabled=True,
            input_mode=input_mode,
            context=_context(),
        ),
    )


def _drain(session: InputSession) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while not session.events.empty():
        events.append(session.events.get_nowait())
    return events


def _stream_response(*deltas: str) -> httpx.Response:
    lines = []
    for delta in deltas:
        lines.append(
            "data: " + json.dumps({"choices": [{"delta": {"content": delta}}]}) + "\n\n"
        )
    lines.append(
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ]
            }
        )
        + "\n\n"
    )
    lines.append("data: [DONE]\n\n")
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(lines).encode(),
    )


def test_stable_text_request_streams_lifecycle_and_natural_clause() -> None:
    async def scenario() -> None:
        captured: list[dict[str, Any]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(await request.aread()))
            return _stream_response("I’m tracking ", "the shape of that.")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="stable_text")
            await session.feed(np.full(320, 1_000, dtype="<i2").tobytes())
            capture_id = str(session._active_turn_id)
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": "gemma-op-1",
                    "capture_id": capture_id,
                    "input_mode": "stable_text",
                    "phase": "initial",
                    "stable_text": "I’m trying to work out why",
                }
            )
            task = session._gemma_jobs["gemma-op-1"]
            await task

            events = _drain(session)
            types = [event["type"] for event in events]
            assert "gemma.started" in types
            assert types.count("gemma.text.delta") == 2
            clause = next(
                event for event in events if event["type"] == "gemma.clause.ready"
            )
            assert clause["sequence"] == 1
            assert clause["text"] == "I’m tracking the shape of that."
            completed = next(
                event for event in events if event["type"] == "gemma.completed"
            )
            assert completed["operationId"] == "gemma-op-1"
            assert completed["captureId"] == capture_id
            assert completed["inputMode"] == "stable_text"
            assert completed["model"]["quantization"] == "Q4_0"

            assert captured[0]["model"] == GEMMA_MODEL_ID
            assert captured[0]["messages"][0]["role"] == "system"
            final_content = captured[0]["messages"][-1]["content"]
            assert isinstance(final_content, str)
            assert "I’m trying to work out why" in final_content
            assert "Respond directly and naturally to the user as Maya" in final_content
            assert "useful response you actually want to give" in final_content
            assert "normal sentence punctuation" in final_content
            assert "low-commitment conversational bridge" not in final_content
            assert "Never supply new facts, advice" not in final_content
            assert captured[0]["temperature"] == 0.0
            assert captured[0]["max_tokens"] == MAX_GEMMA_OUTPUT_TOKENS == 512
            assert "input_audio" not in json.dumps(captured[0])
            await session.close()
            await scheduler.close()

    asyncio.run(scenario())


def test_audio_preview_waits_for_three_seconds_without_blocking_ingest() -> None:
    async def scenario() -> None:
        captured_wav = bytearray()

        async def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(await request.aread())
            audio = payload["messages"][-1]["content"][1]["input_audio"]["data"]
            captured_wav.extend(base64.b64decode(audio))
            return _stream_response("Still with you.")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="audio_preview")
            one_second = np.full(16_000, 900, dtype="<i2").tobytes()
            await session.feed(one_second)
            capture_id = str(session._active_turn_id)
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": "gemma-preview-1",
                    "capture_id": capture_id,
                    "input_mode": "audio_preview",
                    "phase": "initial",
                }
            )
            task = session._gemma_jobs["gemma-preview-1"]
            await asyncio.sleep(0)
            assert not task.done()

            await asyncio.wait_for(session.feed(one_second), timeout=0.1)
            await asyncio.wait_for(session.feed(one_second), timeout=0.1)
            await asyncio.wait_for(task, timeout=1)

            assert captured_wav[:4] == b"RIFF"
            assert captured_wav[8:12] == b"WAVE"
            assert len(captured_wav) == 44 + 3 * 16_000 * 2
            await session.close()
            await scheduler.close()
            captured_wav[:] = bytes(len(captured_wav))
            captured_wav.clear()

    asyncio.run(scenario())


def test_short_audio_preview_releases_at_endpoint_and_cancel_is_async() -> None:
    async def scenario() -> None:
        calls = 0

        async def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return _stream_response("Ready.")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="audio_preview")
            await session.feed(np.full(8_000, 900, dtype="<i2").tobytes())
            capture_id = str(session._active_turn_id)
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": "gemma-preview-cancel",
                    "capture_id": capture_id,
                    "input_mode": "audio_preview",
                    "phase": "initial",
                }
            )
            task = session._gemma_jobs["gemma-preview-cancel"]
            await session.handle_control(
                {
                    "type": "gemma.cancel",
                    "operation_id": "gemma-preview-cancel",
                    "reason": "deepseek_ready",
                }
            )
            await task
            events = _drain(session)
            cancelled = next(
                event for event in events if event["type"] == "gemma.cancelled"
            )
            assert cancelled["reason"] == "deepseek_ready"
            assert calls == 0

            await session.feed(np.full(8_000, 900, dtype="<i2").tobytes())
            second_capture = str(session._active_turn_id)
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": "gemma-preview-short",
                    "capture_id": second_capture,
                    "input_mode": "audio_preview",
                    "phase": "initial",
                }
            )
            second_task = session._gemma_jobs["gemma-preview-short"]
            await session._finish_turn()
            await second_task
            assert calls == 1
            await session.close()
            await scheduler.close()

    asyncio.run(scenario())


def test_endpoint_audio_longer_than_thirty_seconds_reaches_runtime() -> None:
    async def scenario() -> None:
        calls = 0

        async def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return _stream_response("The complete long capture was processed.")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="endpoint_audio")
            retained = bytearray(31 * 16_000 * 2)
            session._cache_completed_turn(
                turn_id="capture-over-limit",
                transcript="long",
                pcm=retained,
            )
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": "gemma-endpoint-long",
                    "capture_id": "capture-over-limit",
                    "input_mode": "endpoint_audio",
                    "phase": "initial",
                }
            )
            task = session._gemma_jobs["gemma-endpoint-long"]
            await task
            events = _drain(session)
            completed = next(
                event for event in events if event["type"] == "gemma.completed"
            )
            assert completed["text"] == "The complete long capture was processed."
            assert not any(event["type"] == "gemma.error" for event in events)
            assert calls == 1
            await session.close()
            assert len(retained) == 0
            await scheduler.close()

    asyncio.run(scenario())


def test_perception_uses_same_capture_without_identity_context() -> None:
    async def scenario() -> None:
        captured: list[dict[str, Any]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(await request.aread()))
            return _stream_response(
                json.dumps(
                    {
                        "schema": "maya.performed-utterance.v1",
                        "plain_transcript": "I think so.",
                        "performed_utterance": (
                            "<heard-utterance>[quiet] I think so.</heard-utterance>"
                        ),
                        "confidence": 0.8,
                    }
                )
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(client, base_url="http://127.0.0.1:8193")
            session = _session(scheduler, input_mode="endpoint_audio")
            pcm = bytearray(np.full(1_600, 500, dtype="<i2").tobytes())
            session._cache_completed_turn(
                turn_id="capture-perception",
                transcript="",
                pcm=pcm,
            )
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": "gemma-perception",
                    "capture_id": "capture-perception",
                    "input_mode": "endpoint_audio",
                    "phase": "perception",
                    "prompt": "Return the performed utterance contract.",
                    "priority": 5,
                }
            )
            await session._gemma_jobs["gemma-perception"]

            body = captured[0]
            assert body["model"] == GEMMA_MODEL_ID
            assert body["temperature"] == 0.0
            assert body["max_tokens"] == 2_048
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            assert body["response_format"] == {"type": "json_object"}
            assert len(body["messages"]) == 1
            assert "Respond directly and naturally as Maya" not in json.dumps(body)
            assert body["messages"][0]["content"][1]["input_audio"]["format"] == "wav"
            completed = next(
                event for event in _drain(session) if event["type"] == "gemma.completed"
            )
            assert completed["phase"] == "perception"
            await session.close()
            await scheduler.close()

    asyncio.run(scenario())


def test_scheduler_zeroes_supplied_pcm_after_runtime_request() -> None:
    async def scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(await request.aread())
            assert (
                payload["messages"][-1]["content"][1]["input_audio"]["format"] == "wav"
            )
            return _stream_response("Grounded.")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            pcm = bytearray(np.full(1_600, 500, dtype="<i2").tobytes())
            result = await scheduler.submit(
                GemmaRequest(
                    operation_id="wipe-pcm",
                    capture_id="capture",
                    input_mode="endpoint_audio",
                    phase="initial",
                    stable_text=None,
                    prompt=None,
                    priority=10,
                ),
                context=_context(),
                pcm=pcm,
                on_start=lambda _queued: None,
                on_delta=lambda _delta: None,
            )
            assert result == "Grounded."
            assert len(pcm) == 0
            await scheduler.close()

    asyncio.run(scenario())


def test_audio_transcriber_accepts_strict_transcript_and_vocal_context() -> None:
    async def scenario() -> None:
        captured: list[dict[str, Any]] = []
        response = {
            "transcript": "  Uh, I mean Thursday—not Tuesday.  ",
            "vocal_context": {
                "description": "  Hesitant at first, then emphatic on Thursday.  ",
                "confidence": 0.876543,
                "cues": [
                    "  brief hesitation before the correction  ",
                    "emphasis on Thursday",
                ],
            },
        }

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(await request.aread()))
            return _stream_response(json.dumps(response))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            transcriber = GemmaAudioTranscriber(scheduler)
            pcm = bytearray(np.full(1_600, 725, dtype="<i2").tobytes())
            original_pcm = bytes(pcm)

            result = await transcriber.transcribe(
                pcm,
                request_id="strict-valid",
                hotwords=("Thursday", "Maya"),
            )

            assert result.text == "Uh, I mean Thursday—not Tuesday."
            assert result.vocal_context.description == (
                "Hesitant at first, then emphatic on Thursday."
            )
            assert result.vocal_context.confidence == pytest.approx(0.8765)
            assert result.vocal_context.cues == (
                "brief hesitation before the correction",
                "emphasis on Thursday",
            )
            assert result.vocal_context.public() == {
                "schema": GEMMA_TRANSCRIPT_SCHEMA,
                "description": "Hesitant at first, then emphatic on Thursday.",
                "confidence": 0.8765,
                "cues": [
                    "brief hesitation before the correction",
                    "emphasis on Thursday",
                ],
            }
            assert result.model_id == GEMMA_MODEL_ID
            assert result.model_revision == GEMMA_MODEL_REVISION
            assert result.prompt_version == GEMMA_TRANSCRIPT_PROMPT_VERSION
            assert result.queue_ms >= 0
            assert result.inference_ms >= 0
            assert result.total_ms >= result.inference_ms

            assert bytes(pcm) == original_pcm
            assert captured[0]["model"] == GEMMA_MODEL_ID
            assert captured[0]["temperature"] == 0.0
            assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False}
            content = captured[0]["messages"][-1]["content"]
            assert content[0]["type"] == "text"
            assert "Phase: transcription." in content[0]["text"]
            assert "Thursday, Maya" in content[0]["text"]
            wav = base64.b64decode(content[1]["input_audio"]["data"])
            assert wav[:4] == b"RIFF"
            assert wav[8:12] == b"WAVE"
            assert wav[44:] == original_pcm
            await scheduler.close()

    asyncio.run(scenario())


def test_audio_transcriber_accepts_explicit_no_speech_without_retry() -> None:
    async def scenario() -> None:
        captured: list[dict[str, Any]] = []
        response = {
            "transcript": "",
            "vocal_context": {
                "description": "",
                "confidence": 0,
                "cues": [],
            },
        }

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(await request.aread()))
            return _stream_response(json.dumps(response))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            transcriber = GemmaAudioTranscriber(scheduler)
            pcm = bytearray(np.zeros(3_200, dtype="<i2").tobytes())

            result = await transcriber.transcribe(
                pcm,
                request_id="explicit-no-speech",
            )

            assert result.text == ""
            assert result.vocal_context.description == ""
            assert result.vocal_context.confidence == 0
            assert result.vocal_context.cues == ()
            assert len(captured) == 1
            prompt = captured[0]["messages"][-1]["content"][0]["text"]
            assert "Never invent words to avoid an empty transcript" in prompt
            await scheduler.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("raw_output", "expected_text"),
    [
        pytest.param(
            """```json
{"transcript":"Fenced words.","vocal_context":{
"description":"","confidence":0,"cues":[],},}
```""",
            "Fenced words.",
            id="fence-and-trailing-commas",
        ),
        pytest.param(
            """The JSON object follows:
{"transcript":"Object words.","vocal_context":{
"description":"","confidence":0,"cues":[]}}
End of response.""",
            "Object words.",
            id="isolated-object",
        ),
        pytest.param(
            """{"transcript":"First line
second line.","vocal_context":{"description":"","confidence":0,"cues":[]}}""",
            "First line\nsecond line.",
            id="unescaped-control-character",
        ),
    ],
)
def test_audio_transcriber_repairs_bounded_json_without_retry(
    raw_output: str,
    expected_text: str,
) -> None:
    async def scenario() -> None:
        calls = 0

        async def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return _stream_response(raw_output)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            transcriber = GemmaAudioTranscriber(scheduler)
            pcm = bytearray(np.full(320, 500, dtype="<i2").tobytes())

            result = await transcriber.transcribe(
                pcm,
                request_id="bounded-json-repair",
            )

            assert result.text == expected_text
            assert calls == 1
            await scheduler.close()

    asyncio.run(scenario())


def test_audio_transcriber_retries_same_audio_once_after_unrepairable_json() -> None:
    async def scenario() -> None:
        captured: list[dict[str, Any]] = []
        valid = json.dumps(
            {
                "transcript": 'The word was "quoted".',
                "vocal_context": {
                    "description": "",
                    "confidence": 0,
                    "cues": [],
                },
            }
        )

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(await request.aread()))
            if len(captured) == 1:
                return _stream_response(
                    """{"transcript":"The word was "quoted".","vocal_context":{
"description":"","confidence":0,"cues":[]}}"""
                )
            return _stream_response(valid)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            transcriber = GemmaAudioTranscriber(scheduler)
            pcm = bytearray(np.full(640, 500, dtype="<i2").tobytes())
            original_pcm = bytes(pcm)

            result = await transcriber.transcribe(
                pcm,
                request_id="same-audio-retry",
            )

            assert result.text == 'The word was "quoted".'
            assert result.attempt_count == 2
            assert len(captured) == 2
            first_content = captured[0]["messages"][-1]["content"]
            retry_content = captured[1]["messages"][-1]["content"]
            assert first_content[1]["input_audio"] == retry_content[1]["input_audio"]
            assert base64.b64decode(first_content[1]["input_audio"]["data"])[44:] == (
                original_pcm
            )
            assert "Format-recovery retry" not in first_content[0]["text"]
            assert "Format-recovery retry" in retry_content[0]["text"]
            assert bytes(pcm) == original_pcm
            await scheduler.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("raw_output", "expected_code"),
    [
        pytest.param(
            "{not-json",
            "gemma_transcript_invalid_json",
            id="malformed-json",
        ),
        pytest.param(
            json.dumps(
                {
                    "transcript": "Strict words.",
                    "vocal_context": {
                        "description": "",
                        "confidence": 0,
                        "cues": [],
                    },
                    "answer": "An impermissible extra field.",
                }
            ),
            "gemma_transcript_invalid_contract",
            id="extra-top-level-field",
        ),
        pytest.param(
            json.dumps(
                {
                    "transcript": "Strict words.",
                    "vocal_context": {
                        "description": "Measured delivery.",
                        "confidence": 0.8,
                        "cues": ["even pacing"],
                        "inferred_intent": "agreement",
                    },
                }
            ),
            "gemma_transcript_invalid_contract",
            id="extra-vocal-context-field",
        ),
        pytest.param(
            json.dumps(
                {
                    "transcript": "Strict words.",
                    "vocal_context": {
                        "description": "",
                        "confidence": 0.5,
                        "cues": [],
                    },
                }
            ),
            "gemma_transcript_invalid_contract",
            id="empty-description-with-confidence",
        ),
        pytest.param(
            json.dumps(
                {
                    "transcript": "",
                    "vocal_context": {
                        "description": "A click was audible.",
                        "confidence": 0.8,
                        "cues": ["click"],
                    },
                }
            ),
            "gemma_transcript_invalid_contract",
            id="no-speech-with-vocal-context",
        ),
    ],
)
def test_audio_transcriber_rejects_malformed_or_expanded_contracts(
    raw_output: str,
    expected_code: str,
) -> None:
    async def scenario() -> None:
        calls = 0

        async def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return _stream_response(raw_output)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            transcriber = GemmaAudioTranscriber(scheduler)
            pcm = bytearray(np.full(320, 500, dtype="<i2").tobytes())
            original_pcm = bytes(pcm)

            with pytest.raises(GemmaRuntimeError) as exc_info:
                await transcriber.transcribe(
                    pcm,
                    request_id=f"strict-invalid-{expected_code}",
                )

            assert exc_info.value.code == expected_code
            assert calls == 2
            assert bytes(pcm) == original_pcm
            await scheduler.close()

    asyncio.run(scenario())


def test_audio_transcriber_explicit_cancellation_retains_fallback_pcm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        started = asyncio.Event()

        async def fake_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            del base_url, model, request, context, pcm, on_delta
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("cancelled inference unexpectedly resumed")

        monkeypatch.setattr(gemma, "_stream_completion", fake_completion)
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            transcriber = GemmaAudioTranscriber(scheduler)
            pcm = bytearray(np.full(640, 450, dtype="<i2").tobytes())
            original_pcm = bytes(pcm)
            task = asyncio.create_task(
                transcriber.transcribe(
                    pcm,
                    request_id="explicit-fallback",
                )
            )
            await started.wait()

            assert transcriber.cancel(
                "explicit-fallback",
                "fallback_to_faster_whisper",
            )
            with pytest.raises(GemmaCancelled) as exc_info:
                await task
            assert exc_info.value.reason == "fallback_to_faster_whisper"
            assert bytes(pcm) == original_pcm
            assert scheduler._pending_pcm_bytes == 0
            assert not transcriber.cancel("explicit-fallback")
            await scheduler.close()

    asyncio.run(scenario())


def test_audio_transcriber_cancellation_reaches_format_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        calls = 0
        retry_started = asyncio.Event()

        async def fake_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            nonlocal calls
            del base_url, model, request, context, pcm, on_delta
            calls += 1
            if calls == 1:
                return "{not-json"
            retry_started.set()
            await asyncio.Event().wait()
            raise AssertionError("cancelled format retry unexpectedly resumed")

        monkeypatch.setattr(gemma, "_stream_completion", fake_completion)
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            transcriber = GemmaAudioTranscriber(scheduler)
            pcm = bytearray(np.full(640, 450, dtype="<i2").tobytes())
            original_pcm = bytes(pcm)
            task = asyncio.create_task(
                transcriber.transcribe(
                    pcm,
                    request_id="cancel-format-retry",
                )
            )
            await retry_started.wait()

            assert transcriber.cancel(
                "cancel-format-retry",
                "fallback_to_faster_whisper",
            )
            with pytest.raises(GemmaCancelled) as exc_info:
                await task
            assert exc_info.value.reason == "fallback_to_faster_whisper"
            assert calls == 2
            assert bytes(pcm) == original_pcm
            assert scheduler._pending_pcm_bytes == 0
            await scheduler.close()

    asyncio.run(scenario())


def test_audio_transcriber_does_not_retry_runtime_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        calls = 0

        async def fake_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            nonlocal calls
            del base_url, model, request, context, pcm, on_delta
            calls += 1
            raise GemmaRuntimeError(
                "gemma_runtime_unavailable",
                "The test runtime is unavailable.",
            )

        monkeypatch.setattr(gemma, "_stream_completion", fake_completion)
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            transcriber = GemmaAudioTranscriber(scheduler)
            pcm = bytearray(np.full(640, 450, dtype="<i2").tobytes())

            with pytest.raises(GemmaRuntimeError) as exc_info:
                await transcriber.transcribe(
                    pcm,
                    request_id="runtime-failure",
                )

            assert exc_info.value.code == "gemma_runtime_unavailable"
            assert calls == 1
            await scheduler.close()

    asyncio.run(scenario())


def test_scheduler_preempts_lower_priority_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        low_started = asyncio.Event()

        async def fake_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            del base_url, model, context, pcm, on_delta
            if request.operation_id == "low":
                low_started.set()
                await asyncio.Event().wait()
            return "High priority."

        monkeypatch.setattr(gemma, "_stream_completion", fake_completion)
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
                max_pending_jobs=2,
                max_pending_pcm_bytes=8,
            )

            def request(operation_id: str, priority: int) -> GemmaRequest:
                return GemmaRequest(
                    operation_id=operation_id,
                    capture_id="capture",
                    input_mode="stable_text",
                    phase="delivery_rescue",
                    stable_text="text",
                    prompt=None,
                    priority=priority,
                )

            low_pcm = bytearray(b"\x01\x00\x01\x00")
            high_pcm = bytearray(b"\x02\x00\x02\x00")
            low = asyncio.create_task(
                scheduler.submit(
                    request("low", 20),
                    context=_context(),
                    pcm=low_pcm,
                    on_start=lambda _queued: None,
                    on_delta=lambda _delta: None,
                )
            )
            await low_started.wait()
            high = asyncio.create_task(
                scheduler.submit(
                    request("high", 0),
                    context=_context(),
                    pcm=high_pcm,
                    on_start=lambda _queued: None,
                    on_delta=lambda _delta: None,
                )
            )
            with pytest.raises(GemmaCancelled, match="preempted"):
                await low
            assert await high == "High priority."
            assert len(low_pcm) == 0
            assert len(high_pcm) == 0
            assert scheduler._pending_pcm_bytes == 0
            await scheduler.close()

    asyncio.run(scenario())


def test_scheduler_rejects_pending_job_overflow_and_wipes_pcm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        started = asyncio.Event()
        release = asyncio.Event()

        async def fake_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            del base_url, model, request, context, pcm, on_delta
            started.set()
            await release.wait()
            return "Finished."

        monkeypatch.setattr(gemma, "_stream_completion", fake_completion)
        request = GemmaRequest(
            operation_id="capacity-active",
            capture_id="capture",
            input_mode="stable_text",
            phase="initial",
            stable_text="text",
            prompt=None,
            priority=10,
        )
        rejected_request = GemmaRequest(
            operation_id="capacity-rejected",
            capture_id="capture",
            input_mode="audio_preview",
            phase="initial",
            stable_text=None,
            prompt=None,
            priority=10,
        )
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
                max_pending_jobs=1,
                max_pending_pcm_bytes=16,
            )
            active = asyncio.create_task(
                scheduler.submit(
                    request,
                    context=_context(),
                    pcm=None,
                    on_start=lambda _queued: None,
                    on_delta=lambda _delta: None,
                )
            )
            await started.wait()
            rejected_pcm = bytearray(b"\x03\x00\x03\x00")
            with pytest.raises(GemmaCapacityError) as exc_info:
                await scheduler.submit(
                    rejected_request,
                    context=_context(),
                    pcm=rejected_pcm,
                    on_start=lambda _queued: None,
                    on_delta=lambda _delta: None,
                )
            assert exc_info.value.code == "gemma_scheduler_capacity_exceeded"
            assert exc_info.value.resource == "pending_jobs"
            assert len(rejected_pcm) == 0
            assert set(scheduler._jobs) == {"capacity-active"}
            release.set()
            assert await active == "Finished."
            assert scheduler._pending_pcm_bytes == 0
            await scheduler.close()

    asyncio.run(scenario())


def test_scheduler_releases_pcm_capacity_after_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        started = asyncio.Event()

        async def fake_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            del base_url, model, context, pcm, on_delta
            if request.operation_id == "pcm-active":
                started.set()
                await asyncio.Event().wait()
            return "Replacement."

        monkeypatch.setattr(gemma, "_stream_completion", fake_completion)

        def request(operation_id: str) -> GemmaRequest:
            return GemmaRequest(
                operation_id=operation_id,
                capture_id="capture",
                input_mode="audio_preview",
                phase="initial",
                stable_text=None,
                prompt=None,
                priority=10,
            )

        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
                max_pending_jobs=3,
                max_pending_pcm_bytes=4,
            )
            active_pcm = bytearray(b"\x01\x00\x01\x00")
            active = asyncio.create_task(
                scheduler.submit(
                    request("pcm-active"),
                    context=_context(),
                    pcm=active_pcm,
                    on_start=lambda _queued: None,
                    on_delta=lambda _delta: None,
                )
            )
            await started.wait()
            rejected_pcm = bytearray(b"\x02\x00")
            with pytest.raises(GemmaCapacityError) as exc_info:
                await scheduler.submit(
                    request("pcm-rejected"),
                    context=_context(),
                    pcm=rejected_pcm,
                    on_start=lambda _queued: None,
                    on_delta=lambda _delta: None,
                )
            assert exc_info.value.resource == "pcm_bytes"
            assert len(rejected_pcm) == 0
            assert scheduler.cancel("pcm-active", "test_cleanup")
            with pytest.raises(GemmaCancelled, match="test_cleanup"):
                await active
            assert len(active_pcm) == 0
            assert scheduler._pending_pcm_bytes == 0

            replacement_pcm = bytearray(b"\x04\x00\x04\x00")
            assert (
                await scheduler.submit(
                    request("pcm-replacement"),
                    context=_context(),
                    pcm=replacement_pcm,
                    on_start=lambda _queued: None,
                    on_delta=lambda _delta: None,
                )
                == "Replacement."
            )
            assert len(replacement_pcm) == 0
            assert scheduler._pending_pcm_bytes == 0
            await scheduler.close()

    asyncio.run(scenario())


def test_audio_preview_requests_are_bounded_before_scheduler_admission() -> None:
    async def scenario() -> None:
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="audio_preview")
            await session.feed(np.full(100, 900, dtype="<i2").tobytes())
            capture_id = str(session._active_turn_id)

            for index in range(GEMMA_MAX_PENDING_JOBS + 3):
                await session.handle_control(
                    {
                        "type": "gemma.request",
                        "operation_id": f"preview-cap-{index}",
                        "capture_id": capture_id,
                        "input_mode": "audio_preview",
                        "phase": "initial",
                    }
                )
            await asyncio.sleep(0)

            assert len(session._gemma_jobs) == GEMMA_MAX_PENDING_JOBS
            capacity_errors = [
                event
                for event in _drain(session)
                if event.get("code") == "gemma_scheduler_capacity_exceeded"
            ]
            assert len(capacity_errors) == 3
            assert scheduler._jobs == {}
            await session.close()
            await scheduler.close()

    asyncio.run(scenario())


def test_cancelled_queue_entries_remain_charged_against_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        active_started = asyncio.Event()
        release_active = asyncio.Event()

        async def fake_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            del base_url, model, context, pcm, on_delta
            if request.operation_id == "queue-active":
                active_started.set()
                await release_active.wait()
            return "Finished."

        monkeypatch.setattr(gemma, "_stream_completion", fake_completion)

        def request(operation_id: str) -> GemmaRequest:
            return GemmaRequest(
                operation_id=operation_id,
                capture_id="capture",
                input_mode="stable_text",
                phase="initial",
                stable_text="four stable words here",
                prompt=None,
                priority=10,
            )

        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
                max_pending_jobs=2,
            )
            active = asyncio.create_task(
                scheduler.submit(
                    request("queue-active"),
                    context=_context(),
                    pcm=None,
                    on_start=lambda _queued: None,
                    on_delta=lambda _delta: None,
                )
            )
            await active_started.wait()
            queued = asyncio.create_task(
                scheduler.submit(
                    request("queue-cancelled"),
                    context=_context(),
                    pcm=None,
                    on_start=lambda _queued: None,
                    on_delta=lambda _delta: None,
                )
            )
            while "queue-cancelled" not in scheduler._jobs:
                await asyncio.sleep(0)
            assert scheduler.cancel("queue-cancelled", "test_cancel")
            with pytest.raises(GemmaCancelled, match="test_cancel"):
                await queued

            for index in range(20):
                with pytest.raises(GemmaCapacityError):
                    await scheduler.submit(
                        request(f"queue-rejected-{index}"),
                        context=_context(),
                        pcm=None,
                        on_start=lambda _queued: None,
                        on_delta=lambda _delta: None,
                    )
            assert len(scheduler._jobs) == 2
            assert scheduler._queue.qsize() == 1

            release_active.set()
            assert await active == "Finished."
            while scheduler._jobs:
                await asyncio.sleep(0)
            await scheduler.close()

    asyncio.run(scenario())


def test_cancel_in_scheduler_session_handoff_wins_terminal_race() -> None:
    async def scenario() -> None:
        async def handler(_request: httpx.Request) -> httpx.Response:
            return _stream_response("Ready.")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="stable_text")
            await session.feed(np.full(100, 900, dtype="<i2").tobytes())
            operation_id = "handoff-cancel"
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": operation_id,
                    "capture_id": str(session._active_turn_id),
                    "input_mode": "stable_text",
                    "phase": "initial",
                    "stable_text": "four stable words here",
                }
            )

            async def cancel_after_scheduler_release() -> bool:
                while operation_id in scheduler._jobs:
                    await asyncio.sleep(0)
                return session._cancel_gemma(operation_id, "deepseek_ready")

            accepted = (
                await asyncio.gather(
                    session._gemma_jobs[operation_id],
                    cancel_after_scheduler_release(),
                )
            )[1]
            assert accepted is True
            terminal = [
                event["type"]
                for event in _drain(session)
                if event["type"] in {"gemma.completed", "gemma.cancelled"}
            ]
            assert terminal == ["gemma.cancelled"]
            await session.close()
            await scheduler.close()

    asyncio.run(scenario())


def test_cancelled_session_task_does_not_orphan_scheduler_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        started = asyncio.Event()

        async def fake_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            del base_url, model, request, context, pcm, on_delta
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(gemma, "_stream_completion", fake_completion)
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="stable_text")
            await session.feed(np.full(100, 900, dtype="<i2").tobytes())
            operation_id = "task-cancel"
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": operation_id,
                    "capture_id": str(session._active_turn_id),
                    "input_mode": "stable_text",
                    "phase": "initial",
                    "stable_text": "four stable words here",
                }
            )
            task = session._gemma_jobs[operation_id]
            await started.wait()
            task.cancel()
            await task

            assert operation_id not in session._gemma_jobs
            assert operation_id not in scheduler._jobs
            assert scheduler._active is None
            await session.close()
            await scheduler.close()

    asyncio.run(scenario())


def test_cancellation_cleanup_wait_is_bounded_for_resistant_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        started = asyncio.Event()
        ignored_first_cancel = asyncio.Event()
        release = asyncio.Event()

        async def resistant_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            del base_url, model, request, context, pcm, on_delta
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                ignored_first_cancel.set()
                await release.wait()
            return "Late result."

        monkeypatch.setattr(gemma, "_stream_completion", resistant_completion)
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="stable_text")
            await session.feed(np.full(100, 900, dtype="<i2").tobytes())
            operation_id = "resistant-cancel"
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": operation_id,
                    "capture_id": str(session._active_turn_id),
                    "input_mode": "stable_text",
                    "phase": "initial",
                    "stable_text": "four stable words here",
                }
            )
            task = session._gemma_jobs[operation_id]
            await started.wait()
            before = asyncio.get_running_loop().time()
            task.cancel()
            await task
            elapsed = asyncio.get_running_loop().time() - before

            assert ignored_first_cancel.is_set()
            assert elapsed <= GEMMA_CANCEL_CLEANUP_TIMEOUT_SECONDS + 0.5
            assert operation_id in scheduler._jobs
            release.set()
            while operation_id in scheduler._jobs:
                await asyncio.sleep(0)
            await session.close()
            await scheduler.close()

    asyncio.run(scenario())


def test_session_close_is_bounded_for_resistant_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from voice_sidecar import gemma

        started = asyncio.Event()
        release = asyncio.Event()

        async def resistant_completion(
            _client: httpx.AsyncClient,
            *,
            base_url: str,
            model: str,
            request: GemmaRequest,
            context: GemmaContext,
            pcm: bytearray | None,
            on_delta: Any,
        ) -> str:
            del base_url, model, request, context, pcm, on_delta
            started.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            return "Late result."

        monkeypatch.setattr(gemma, "_stream_completion", resistant_completion)
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="stable_text")
            await session.feed(np.full(100, 900, dtype="<i2").tobytes())
            operation_id = "close-resistant"
            await session.handle_control(
                {
                    "type": "gemma.request",
                    "operation_id": operation_id,
                    "capture_id": str(session._active_turn_id),
                    "input_mode": "stable_text",
                    "phase": "initial",
                    "stable_text": "four stable words here",
                }
            )
            await started.wait()

            before = asyncio.get_running_loop().time()
            await session.close()
            elapsed = asyncio.get_running_loop().time() - before

            assert elapsed <= GEMMA_CANCEL_CLEANUP_TIMEOUT_SECONDS + 0.5
            assert operation_id not in session._gemma_jobs
            assert operation_id in scheduler._jobs
            release.set()
            while operation_id in scheduler._jobs:
                await asyncio.sleep(0)
            await scheduler.close()

    asyncio.run(scenario())


def test_input_runtime_allows_only_one_listen_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(InputRuntime, "_load", lambda _self: None)
        runtime = InputRuntime(
            manifest_path=tmp_path / "input_models.json",
            max_turn_seconds=30,
        )
        first = runtime.open_session(asyncio.get_running_loop())
        with pytest.raises(InputSessionCapacityError, match="already has"):
            runtime.open_session(asyncio.get_running_loop())
        await first.close()

        replacement = runtime.open_session(asyncio.get_running_loop())
        await replacement.close()

    asyncio.run(scenario())


def test_gemma_context_is_bounded_and_closed() -> None:
    multiline = validate_gemma_context(
        {
            "revision": "ctx",
            "messages": [
                {
                    "role": "system",
                    "content": "HARD_GOVERNANCE\nIdentity\tcontext\r\nBehavior",
                }
            ],
        }
    )
    assert "\n" in multiline.messages[0]["content"]
    with pytest.raises(ValueError, match="only revision and messages"):
        validate_gemma_context(
            {
                "revision": "ctx",
                "messages": [],
                "memory": "not accepted",
            }
        )
    with pytest.raises(ValueError, match="at most 16000"):
        validate_gemma_context(
            {
                "revision": "ctx",
                "messages": [
                    {"role": "system", "content": "x" * 8_000},
                    {"role": "user", "content": "y" * 8_000},
                    {"role": "assistant", "content": "z"},
                ],
            }
        )


def test_listen_gemma_config_and_runtime_updates_are_closed() -> None:
    async def scenario() -> None:
        config = _validate_listen_config(
            {
                "type": "session.config",
                "preset": "balanced",
                "audio": {
                    "format": "pcm_s16le",
                    "sample_rate": 16_000,
                    "channels": 1,
                },
                "gemma": {
                    "enabled": True,
                    "input_mode": "stable_text",
                    "model": GEMMA_MODEL_ID,
                    "context": {
                        "revision": "ctx-1",
                        "messages": [{"role": "system", "content": "Initial context."}],
                    },
                },
            }
        )
        assert config.enabled is True
        assert config.input_mode == "stable_text"

        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="stable_text")
            await session.handle_control(
                {
                    "type": "gemma.context",
                    "revision": "ctx-2",
                    "messages": [{"role": "system", "content": "Updated context."}],
                }
            )
            await session.handle_control(
                {
                    "type": "gemma.config",
                    "enabled": True,
                    "input_mode": "endpoint_audio",
                }
            )
            assert session._gemma_config.context.revision == "ctx-2"
            assert session._gemma_config.input_mode == "endpoint_audio"
            with pytest.raises(ValueError, match="requires only"):
                await session.handle_control(
                    {
                        "type": "gemma.config",
                        "enabled": True,
                        "input_mode": "stable_text",
                        "model": "unpinned/model",
                    }
                )
            await session.close()
            await scheduler.close()

    asyncio.run(scenario())


def test_gemma_continuation_phase_is_not_part_of_the_control_contract() -> None:
    async def scenario() -> None:
        async with httpx.AsyncClient() as client:
            scheduler = GemmaScheduler(
                client,
                base_url="http://127.0.0.1:8193",
            )
            session = _session(scheduler, input_mode="stable_text")
            with pytest.raises(
                ValueError,
                match="initial, perception, or delivery_rescue",
            ):
                await session.handle_control(
                    {
                        "type": "gemma.request",
                        "operation_id": "gemma-continuation",
                        "capture_id": "capture-continuation",
                        "input_mode": "stable_text",
                        "phase": "continuation",
                        "stable_text": "Four stable words are present.",
                    }
                )
            await session.close()
            await scheduler.close()

    asyncio.run(scenario())
