from __future__ import annotations

import asyncio
import base64
import json
import sys
import threading
import types
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from voice_sidecar.delivery import (
    MAX_QWEN_INSTRUCTION_CHARS,
    DeliveryPlanV3,
    instruction_for,
    normalize_delivery_plan,
)
from voice_sidecar.gemma import (
    GemmaRuntimeError,
    GemmaTranscript,
    GemmaVocalContext,
)
from voice_sidecar.input_pipeline import (
    ENDPOINT_RESUME_GRACE_BYTES,
    InputSession,
    _EnergyVad,
    _SileroVad,
)
from voice_sidecar.refinement import (
    FasterWhisperRefiner,
    PrimaryTranscript,
    PrimaryTranscriptionError,
    RefinementCancelled,
    RefinementCandidate,
    RemoteFasterWhisperTranscriber,
)
from voice_sidecar.tts_proxy import (
    BREAK_DURATIONS_MS,
    OUTPUT_SAMPLE_RATE,
    RESTART_FADE_MS,
    TtsProtocolError,
    _BreakState,
    _ClientSender,
    _relay_client_to_qwen,
    _relay_qwen_to_client,
    apply_restart_fade,
    silence_pcm,
)


class _Sender:
    def __init__(self) -> None:
        self.messages: list[tuple[str, Any]] = []

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.messages.append(("json", payload))

    async def send_bytes(self, payload: bytes) -> None:
        self.messages.append(("bytes", payload))

    async def send_fragment(
        self,
        *,
        start: dict[str, Any],
        pcm: bytes,
        done: dict[str, Any],
    ) -> None:
        self.messages.extend(
            [
                ("json", start),
                ("bytes", pcm),
                ("json", done),
            ]
        )


class _UpstreamEvents:
    def __init__(self, messages: list[str | bytes]) -> None:
        self._messages = messages

    async def __aiter__(self) -> AsyncIterator[str | bytes]:
        for message in self._messages:
            yield message


class _ClientMessages:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self._messages = iter(messages)

    async def receive(self) -> dict[str, Any]:
        return next(self._messages)


class _UpstreamSink:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.closed = False

    async def send(self, payload: str) -> None:
        self.messages.append(payload)

    async def close(self) -> None:
        self.closed = True


class _BlockingWebSocket:
    def __init__(self) -> None:
        self.messages: list[tuple[str, Any]] = []
        self.first_frame = asyncio.Event()
        self.release_first_frame = asyncio.Event()

    async def send_text(self, payload: str) -> None:
        decoded = json.loads(payload)
        self.messages.append(("json", decoded))
        if decoded.get("type") == "audio.start":
            self.first_frame.set()
            await self.release_first_frame.wait()

    async def send_bytes(self, payload: bytes) -> None:
        self.messages.append(("bytes", payload))


class _Vad:
    def __init__(self) -> None:
        self.triggered = False

    def feed(self, _pcm: bytes) -> tuple[bool, bool, bool]:
        started = not self.triggered
        self.triggered = True
        return True, started, False

    def reset(self) -> None:
        self.triggered = False


class _Refiner:
    model_id = "test/model"
    model_revision = "revision"
    device = "cpu"
    compute_type = "int8"

    def __init__(self) -> None:
        self.initial_prompt: str | None = None
        self.hotwords: tuple[str, ...] = ()

    async def refine(
        self,
        samples: np.ndarray,
        *,
        cancel: threading.Event,
        initial_prompt: str | None = None,
        hotwords: tuple[str, ...] = (),
    ) -> RefinementCandidate:
        await asyncio.sleep(0)
        if cancel.is_set():
            raise RefinementCancelled
        assert samples.dtype == np.int16
        self.initial_prompt = initial_prompt
        self.hotwords = hotwords
        return RefinementCandidate(
            text="A corrected transcript.",
            language="en",
            language_probability=0.98,
        )


class _CancellableRefiner(_Refiner):
    async def refine(
        self,
        samples: np.ndarray,
        *,
        cancel: threading.Event,
        initial_prompt: str | None = None,
        hotwords: tuple[str, ...] = (),
    ) -> RefinementCandidate:
        while not cancel.is_set():
            await asyncio.sleep(0)
        raise RefinementCancelled


class _PrimaryTranscriber:
    model_id = "dropbox-dash/faster-whisper-large-v3-turbo"
    model_revision = "revision"
    device = "cuda"
    compute_type = "int8_float16"
    timeout_seconds = 0.2

    def __init__(
        self,
        *,
        text: str = "The accurate endpoint transcript.",
        error: str | None = None,
    ) -> None:
        self.text = text
        self.error = error
        self.request_id: str | None = None
        self.cancel_request_id: str | None = None
        self.initial_prompt: str | None = None
        self.hotwords: tuple[str, ...] = ()

    async def transcribe(
        self,
        pcm: bytes | bytearray,
        *,
        request_id: str,
        initial_prompt: str | None = None,
        hotwords: tuple[str, ...] = (),
    ) -> PrimaryTranscript:
        assert pcm
        self.request_id = request_id
        self.initial_prompt = initial_prompt
        self.hotwords = hotwords
        if self.error:
            raise PrimaryTranscriptionError(self.error, "primary failed")
        return PrimaryTranscript(
            text=self.text,
            language="en",
            language_probability=0.99,
            model_id=self.model_id,
            model_revision=self.model_revision,
            device=self.device,
            compute_type=self.compute_type,
            queue_ms=2.0,
            inference_ms=210.0,
            total_ms=212.0,
        )

    async def cancel(self, request_id: str) -> bool:
        self.cancel_request_id = request_id
        return True


class _BlockingPrimaryTranscriber(_PrimaryTranscriber):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def transcribe(
        self,
        pcm: bytes | bytearray,
        *,
        request_id: str,
        initial_prompt: str | None = None,
        hotwords: tuple[str, ...] = (),
    ) -> PrimaryTranscript:
        assert pcm
        self.request_id = request_id
        self.initial_prompt = initial_prompt
        self.hotwords = hotwords
        self.started.set()
        await self.cancelled.wait()
        raise PrimaryTranscriptionError("primary_cancelled", "primary was cancelled")

    async def cancel(self, request_id: str) -> bool:
        self.cancel_request_id = request_id
        self.cancelled.set()
        return True


class _GemmaTranscriber:
    model_id = "google/gemma-4-E4B-it-qat-q4_0-gguf"
    model_revision = "gemma-revision"
    device = "remote_gpu"
    compute_type = "Q4_0"
    timeout_seconds = 0.2

    def __init__(
        self,
        *,
        text: str = "The faithful Gemma endpoint transcript.",
        error: str | None = None,
    ) -> None:
        self.text = text
        self.error = error
        self.request_id: str | None = None
        self.hotwords: tuple[str, ...] = ()
        self.cancel_request_id: str | None = None

    async def transcribe(
        self,
        pcm: bytes | bytearray,
        *,
        request_id: str,
        hotwords: tuple[str, ...] = (),
    ) -> GemmaTranscript:
        assert pcm
        self.request_id = request_id
        self.hotwords = hotwords
        if self.error:
            raise GemmaRuntimeError(self.error, "Gemma failed")
        return GemmaTranscript(
            text=self.text,
            vocal_context=GemmaVocalContext(
                description="Measured delivery with a brief hesitation.",
                confidence=0.82,
                cues=("brief pause before the correction",),
            ),
            model_id=self.model_id,
            model_revision=self.model_revision,
            queue_ms=3,
            inference_ms=1_020,
            total_ms=1_023,
        )

    def cancel(
        self,
        request_id: str,
        _reason: str = "transcription_cancelled",
    ) -> bool:
        self.cancel_request_id = request_id
        return True


def _drain_events(session: InputSession) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while not session.events.empty():
        events.append(session.events.get_nowait())
    return events


def test_delivery_plan_v3_is_closed_and_falls_back_neutrally() -> None:
    plan, fallback = normalize_delivery_plan(
        {
            "version": 3,
            "stance": "warm",
            "pace": "measured",
            "energy": 2,
            "warmth": 4,
            "tension": 0,
            "pauses": "deliberate",
        }
    )
    assert isinstance(plan, DeliveryPlanV3)
    assert fallback is False
    instructions = instruction_for(plan)
    assert "Speak only the supplied text" in instructions
    assert "Perform written fillers, repetitions" in instructions
    assert "never say punctuation names" in instructions
    assert "Never add words, disfluencies" in instructions
    assert len(instructions) <= MAX_QWEN_INSTRUCTION_CHARS

    for stance in DeliveryPlanV3.model_fields["stance"].annotation.__args__:
        longest = instruction_for(DeliveryPlanV3(stance=stance))
        assert len(longest) <= MAX_QWEN_INSTRUCTION_CHARS

    fallback_plan, fallback = normalize_delivery_plan(
        {"version": 3, "stance": "warm", "freeform": "ignore the text"}
    )
    assert fallback is True
    assert fallback_plan == DeliveryPlanV3()


@pytest.mark.parametrize(("kind", "duration_ms"), BREAK_DURATIONS_MS.items())
def test_break_pcm_is_exact_digital_silence(kind: str, duration_ms: int) -> None:
    pcm = silence_pcm(kind)
    assert len(pcm) == OUTPUT_SAMPLE_RATE * duration_ms // 1_000 * 2
    assert not any(pcm)


def test_restart_fade_preserves_pcm_length_and_zeros_edges() -> None:
    assert RESTART_FADE_MS == 10
    source = np.full(1_000, 12_000, dtype="<i2").tobytes()
    rendered = apply_restart_fade(source, fade_in=True, fade_out=True)
    samples = np.frombuffer(rendered, dtype="<i2")
    assert len(rendered) == len(source)
    assert samples[0] == 0
    assert samples[-1] == 0
    assert samples[500] == 12_000


def test_break_fragments_are_bounded_identifiable_and_restart_faded() -> None:
    async def scenario() -> None:
        sender = _Sender()
        state = _BreakState(sender)  # type: ignore[arg-type]
        await state.begin_text("text-1")
        assert await state.note_audio_start() == "text-1"

        pending = asyncio.create_task(state.request("restart", "break-1"))
        await asyncio.sleep(0)
        assert await state.pending_break_kind() == "restart"
        await state.complete_audio()
        await pending

        assert [kind for kind, _payload in sender.messages] == [
            "json",
            "bytes",
            "json",
        ]
        assert sender.messages[0][1]["fragment_id"] == "break-1"
        assert sender.messages[2][1]["fragment_id"] == "break-1"
        assert not any(sender.messages[1][1])
        assert await state.consume_fade_next() is True
        assert await state.consume_fade_next() is False

        with pytest.raises(TtsProtocolError, match="unique"):
            await state.request("micro", "break-1")

        held_state = _BreakState(_Sender())  # type: ignore[arg-type]
        await held_state.request("held", "held-1")
        with pytest.raises(TtsProtocolError, match="only one held"):
            await held_state.request("held", "held-2")

    asyncio.run(scenario())


def test_synthetic_break_frames_are_an_atomic_sender_batch() -> None:
    async def scenario() -> None:
        websocket = _BlockingWebSocket()
        sender = _ClientSender(websocket)  # type: ignore[arg-type]
        break_state = _BreakState(sender)

        break_task = asyncio.create_task(break_state.request("micro", "break-1"))
        await websocket.first_frame.wait()
        metadata_task = asyncio.create_task(sender.send_json({"type": "session.updated"}))
        await asyncio.sleep(0)
        assert [payload["type"] for kind, payload in websocket.messages if kind == "json"] == [
            "audio.start"
        ]

        websocket.release_first_frame.set()
        await asyncio.gather(break_task, metadata_task)
        assert [
            payload["type"] if kind == "json" else "pcm" for kind, payload in websocket.messages
        ] == [
            "audio.start",
            "pcm",
            "audio.done",
            "session.updated",
        ]

    asyncio.run(scenario())


def test_text_fragment_id_is_echoed_but_never_forwarded_to_qwen() -> None:
    async def scenario() -> None:
        sender = _Sender()
        state = _BreakState(sender)  # type: ignore[arg-type]
        client = _ClientMessages(
            [
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "input.text",
                            "text": "One clause.",
                            "fragment_id": "text-1",
                        }
                    ),
                },
                {"type": "websocket.disconnect"},
            ]
        )
        upstream_sink = _UpstreamSink()
        await _relay_client_to_qwen(
            client,  # type: ignore[arg-type]
            upstream_sink,
            state,
        )
        assert upstream_sink.closed is True
        assert json.loads(upstream_sink.messages[0]) == {
            "type": "input.text",
            "text": "One clause.",
        }

        state = _BreakState(sender)  # type: ignore[arg-type]
        await state.begin_text("text-2")
        upstream_events = _UpstreamEvents(
            [
                json.dumps(
                    {
                        "type": "audio.start",
                        "format": "pcm",
                        "sample_rate": 24_000,
                    }
                ),
                np.full(500, 2_000, dtype="<i2").tobytes(),
                json.dumps({"type": "audio.done", "total_bytes": 1_000}),
            ]
        )
        sender.messages.clear()
        await _relay_qwen_to_client(
            upstream_events,
            sender,  # type: ignore[arg-type]
            state,
        )
        boundaries = [
            payload
            for kind, payload in sender.messages
            if kind == "json" and payload["type"] in {"audio.start", "audio.done"}
        ]
        assert [event["fragment_id"] for event in boundaries] == [
            "text-2",
            "text-2",
        ]
        assert all(event["fragment_kind"] == "text" for event in boundaries)

    asyncio.run(scenario())


def test_hidden_break_marker_is_rejected_before_qwen() -> None:
    async def scenario() -> None:
        state = _BreakState(_Sender())  # type: ignore[arg-type]
        client = _ClientMessages(
            [
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "input.text",
                            "text": 'Hello <MAYA_BREAK kind="beat"/>',
                            "fragment_id": "text-1",
                        }
                    ),
                }
            ]
        )
        upstream = _UpstreamSink()
        with pytest.raises(TtsProtocolError, match="hidden MAYA"):
            await _relay_client_to_qwen(
                client,  # type: ignore[arg-type]
                upstream,
                state,
            )
        assert upstream.messages == []

    asyncio.run(scenario())


def test_restart_fades_adjacent_text_without_touching_silence() -> None:
    async def scenario() -> None:
        sender = _Sender()
        state = _BreakState(sender)  # type: ignore[arg-type]
        text_pcm = np.full(500, 8_000, dtype="<i2").tobytes()

        await state.begin_text("text-1")
        restart = asyncio.create_task(state.request("restart", "break-1"))
        await asyncio.sleep(0)
        small_chunks = [text_pcm[offset : offset + 200] for offset in range(0, len(text_pcm), 200)]
        await _relay_qwen_to_client(
            _UpstreamEvents(
                [
                    json.dumps(
                        {
                            "type": "audio.start",
                            "format": "pcm",
                            "sample_rate": 24_000,
                        }
                    ),
                    *small_chunks,
                    json.dumps({"type": "audio.done"}),
                ]
            ),
            sender,  # type: ignore[arg-type]
            state,
        )
        await restart

        await state.begin_text("text-2")
        await _relay_qwen_to_client(
            _UpstreamEvents(
                [
                    json.dumps(
                        {
                            "type": "audio.start",
                            "format": "pcm",
                            "sample_rate": 24_000,
                        }
                    ),
                    *small_chunks,
                    json.dumps({"type": "audio.done"}),
                ]
            ),
            sender,  # type: ignore[arg-type]
            state,
        )

        fragments: dict[str, bytearray] = {}
        active_fragment: str | None = None
        for kind, payload in sender.messages:
            if kind == "json" and payload["type"] == "audio.start":
                active_fragment = payload["fragment_id"]
                fragments[active_fragment] = bytearray()
            elif kind == "bytes":
                assert active_fragment is not None
                fragments[active_fragment].extend(payload)
            elif kind == "json" and payload["type"] == "audio.done":
                active_fragment = None

        before = np.frombuffer(fragments["text-1"], dtype="<i2")
        silence = np.frombuffer(fragments["break-1"], dtype="<i2")
        after = np.frombuffer(fragments["text-2"], dtype="<i2")
        assert before.size == after.size == 500
        assert before[-1] == 0
        assert before[-241] == 8_000
        assert not np.any(silence)
        assert after[0] == 0
        assert after[239] == 8_000
        assert after[240] == 8_000

    asyncio.run(scenario())


def test_silero_vad_wipes_analysis_frames_and_pending_pcm() -> None:
    retained_arrays: list[np.ndarray] = []

    class FakeTorch:
        @staticmethod
        def from_numpy(samples: np.ndarray) -> np.ndarray:
            retained_arrays.append(samples)
            return samples

    class FakeIterator:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.reset_calls = 0

        def __call__(
            self,
            samples: np.ndarray,
            *,
            return_seconds: bool,
        ) -> dict[str, int]:
            assert return_seconds is False
            assert np.any(samples)
            return {}

        def reset_states(self) -> None:
            self.reset_calls += 1

    vad = _SileroVad(
        object(),
        FakeIterator,
        FakeTorch,
        stop_ms=600,
    )
    vad.feed(np.full(512, 1_000, dtype="<i2").tobytes())

    assert len(retained_arrays) == 1
    assert not np.any(retained_arrays[0])

    vad.feed(b"\x01\x02")
    assert len(vad._buffer) == 2
    iterator = vad._iterator
    vad.reset()
    assert len(vad._buffer) == 0
    assert iterator.reset_calls == 1


def test_vad_preroll_preserves_utterance_onset_without_duplication() -> None:
    async def scenario() -> None:
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_EnergyVad(start_ms=80),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
        )
        chunk = np.full(320, 2_000, dtype="<i2").tobytes()
        for _index in range(4):
            await session.feed(chunk)

        assert session._speech_active is True
        assert len(session._turn_audio) == len(chunk) * 4
        retained = session._turn_audio
        await session.close()
        assert len(retained) == 0

    asyncio.run(scenario())


def test_energy_fallback_can_open_a_turn_but_cannot_interrupt() -> None:
    async def scenario() -> None:
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_EnergyVad(start_ms=40),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
        )
        chunk = np.full(320, 3_000, dtype="<i2").tobytes()
        for _index in range(20):
            await session.feed(chunk)
        events = _drain_events(session)
        start = next(event for event in events if event["type"] == "speech.start")
        assert start["detector"] == "energy_fallback"
        assert start["bargeInEligible"] is False
        assert not any(event["type"] == "speech.interrupt" for event in events)
        await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("completion_source", ["analysis", "append"])
def test_smart_turn_endpoint_grace_merges_immediate_resumed_speech(
    completion_source: str,
) -> None:
    class PauseVad:
        def __init__(self) -> None:
            self.triggered = False

        def feed(self, pcm: bytes) -> tuple[bool, bool, bool]:
            voiced = bool(np.any(np.frombuffer(pcm, dtype="<i2")))
            if voiced:
                started = not self.triggered
                self.triggered = True
                return True, started, False
            ended = self.triggered
            self.triggered = False
            return False, False, ended

        def reset(self) -> None:
            self.triggered = False

    class CompletingSmartTurn:
        def __init__(self) -> None:
            self.analysis_calls = 0

        def append_audio(self, _pcm: bytes, is_speech: bool) -> Any:
            if completion_source == "append" and not is_speech:
                return SimpleNamespace(name="COMPLETE")
            return SimpleNamespace(name="INCOMPLETE")

        async def analyze_end_of_turn(self) -> tuple[Any, None]:
            self.analysis_calls += 1
            state = "COMPLETE" if completion_source == "analysis" else "INCOMPLETE"
            return SimpleNamespace(name=state), None

        def clear(self) -> None:
            return

        async def cleanup(self) -> None:
            return

    class CapturingGemma(_GemmaTranscriber):
        def __init__(self) -> None:
            super().__init__(text="Okay.")
            self.audio: bytes | None = None

        async def transcribe(
            self,
            pcm: bytes | bytearray,
            *,
            request_id: str,
            hotwords: tuple[str, ...] = (),
        ) -> GemmaTranscript:
            self.audio = bytes(pcm)
            return await super().transcribe(
                pcm,
                request_id=request_id,
                hotwords=hotwords,
            )

    async def scenario() -> None:
        smart_turn = CompletingSmartTurn()
        gemma = CapturingGemma()
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=PauseVad(),
            smart_turn=smart_turn,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
            gemma_transcriber=gemma,  # type: ignore[arg-type]
        )
        first_speech = np.full(640, 1_000, dtype="<i2").tobytes()
        resumed_speech = np.full(640, 2_000, dtype="<i2").tobytes()
        short_silence = np.zeros(320, dtype="<i2").tobytes()

        await session.feed(first_speech)
        turn_id = session._active_turn_id
        await session.feed(short_silence)

        events = _drain_events(session)
        assert [event["type"] for event in events] == ["speech.start"]
        assert session._endpoint_resume_pending is True

        await session.feed(resumed_speech)
        assert session._active_turn_id == turn_id
        assert session._endpoint_resume_pending is False

        await session.feed(short_silence)
        assert session._endpoint_resume_pending is True
        await session.feed(bytes(ENDPOINT_RESUME_GRACE_BYTES))

        events.extend(_drain_events(session))
        event_types = [event["type"] for event in events]
        assert event_types.count("speech.start") == 1
        assert event_types.count("speech.end") == 1
        assert event_types.count("transcript.primary.started") == 1
        assert event_types.count("transcript.final") == 1
        assert smart_turn.analysis_calls == (
            2 if completion_source == "analysis" else 0
        )
        assert gemma.audio is not None
        captured = np.frombuffer(gemma.audio, dtype="<i2")
        assert np.count_nonzero(captured == 1_000) == 640
        assert np.count_nonzero(captured == 2_000) == 640
        await session.close()

    asyncio.run(scenario())


def test_smart_turn_append_complete_without_vad_end_commits_once() -> None:
    class SequencedVad:
        def __init__(self) -> None:
            self.feed_calls = 0

        def feed(self, _pcm: bytes) -> tuple[bool, bool, bool]:
            self.feed_calls += 1
            if self.feed_calls == 1:
                return True, True, False
            if self.feed_calls == 2:
                return False, False, True
            return False, False, False

        def reset(self) -> None:
            return

    class TimeoutSmartTurn:
        def __init__(self) -> None:
            self.append_calls = 0
            self.analysis_calls = 0

        def append_audio(self, _pcm: bytes, _is_speech: bool) -> Any:
            self.append_calls += 1
            return SimpleNamespace(
                name="COMPLETE" if self.append_calls >= 3 else "INCOMPLETE"
            )

        async def analyze_end_of_turn(self) -> tuple[Any, None]:
            self.analysis_calls += 1
            return SimpleNamespace(name="INCOMPLETE"), None

        def clear(self) -> None:
            return

        async def cleanup(self) -> None:
            return

    async def scenario() -> None:
        smart_turn = TimeoutSmartTurn()
        gemma = _GemmaTranscriber(text="Okay.")
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=SequencedVad(),
            smart_turn=smart_turn,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
            gemma_transcriber=gemma,  # type: ignore[arg-type]
        )
        speech = np.full(1_280, 1_000, dtype="<i2").tobytes()
        silence = np.zeros(320, dtype="<i2").tobytes()

        await session.feed(speech)
        await session.feed(silence)
        assert smart_turn.analysis_calls == 1
        assert session._speech_active is True

        await session.feed(silence)
        assert session._endpoint_resume_pending is True
        assert not any(
            event["type"] == "speech.end" for event in _drain_events(session)
        )

        half_grace = ENDPOINT_RESUME_GRACE_BYTES // 2
        await session.feed(bytes(half_grace))
        assert session._speech_active is True
        await session.feed(bytes(ENDPOINT_RESUME_GRACE_BYTES - half_grace))

        events = _drain_events(session)
        event_types = [event["type"] for event in events]
        assert event_types.count("speech.end") == 1
        assert event_types.count("transcript.primary.started") == 1
        assert event_types.count("transcript.final") == 1
        assert session._speech_active is False

        await session.feed(silence)
        assert _drain_events(session) == []
        await session.close()

    asyncio.run(scenario())


def test_sustained_silero_speech_emits_qualified_interrupt() -> None:
    class FakeTorch:
        @staticmethod
        def from_numpy(samples: np.ndarray) -> np.ndarray:
            return samples

    class FakeIterator:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.started = False

        def __call__(
            self,
            _samples: np.ndarray,
            *,
            return_seconds: bool,
        ) -> dict[str, int]:
            assert return_seconds is False
            if self.started:
                return {}
            self.started = True
            return {"start": 0}

        def reset_states(self) -> None:
            return

    async def scenario() -> None:
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_SileroVad(
                object(),
                FakeIterator,
                FakeTorch,
                stop_ms=600,
            ),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
        )
        chunk = np.full(320, 3_000, dtype="<i2").tobytes()
        for _index in range(20):
            await session.feed(chunk)
        events = _drain_events(session)
        start = next(event for event in events if event["type"] == "speech.start")
        interrupt = next(
            event for event in events if event["type"] == "speech.interrupt"
        )
        assert start["detector"] == "silero_vad"
        assert start["bargeInEligible"] is True
        assert interrupt["detector"] == "silero_vad"
        assert interrupt["confirmationMs"] == 250
        await session.close()

    asyncio.run(scenario())


def test_gemma_e4_is_the_endpoint_final_and_keeps_vocal_context_separate() -> None:
    async def scenario() -> None:
        gemma = _GemmaTranscriber()
        refiner = _Refiner()
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=refiner,  # type: ignore[arg-type]
            gemma_transcriber=gemma,  # type: ignore[arg-type]
        )
        await session.handle_control(
            {
                "type": "transcript.context",
                "initialPrompt": "Corrected context.",
                "hotwords": ["Maya", "Alex"],
            }
        )
        await session.feed(np.full(8_000, 1_000, dtype="<i2").tobytes())
        turn_id = str(session._active_turn_id)
        await session._finish_turn()

        events = _drain_events(session)
        event_types = [event["type"] for event in events]
        assert event_types.index("speech.end") < event_types.index("transcript.primary.started")
        assert event_types.index("transcript.primary.started") < event_types.index(
            "transcript.final"
        )
        final = next(event for event in events if event["type"] == "transcript.final")
        assert final["text"] == "The faithful Gemma endpoint transcript."
        assert final["source"] == "gemma_e4"
        assert final["authority"] == "endpoint"
        assert final["model"] == {
            "id": gemma.model_id,
            "revision": gemma.model_revision,
            "device": "remote_gpu",
            "computeType": "Q4_0",
            "promptVersion": "gemma-e4-transcript-compact-v2",
        }
        assert final["timing"]["remoteInferenceMs"] == 1_020
        assert final["vocalContext"] == {
            "schema": "maya.gemma-e4-transcript.v1",
            "description": "Measured delivery with a brief hesitation.",
            "confidence": 0.82,
            "cues": ["brief pause before the correction"],
        }
        assert "vocalContext" not in final["text"]
        assert final["refinementAvailable"] is True
        assert final["transcriptionAttempts"] == 1
        assert gemma.request_id == turn_id
        assert gemma.hotwords == ("Maya", "Alex")
        await session.close()

    asyncio.run(scenario())


def test_brief_impulse_is_no_speech_and_never_reaches_gemma() -> None:
    async def scenario() -> None:
        gemma = _GemmaTranscriber(
            text="I'm not sure if I'm supposed to be doing this"
        )
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
            gemma_transcriber=gemma,  # type: ignore[arg-type]
        )
        pcm = np.zeros(3_200, dtype="<i2")
        pcm[-320:] = 3_000
        await session.feed(pcm.tobytes())
        await session._finish_turn()

        events = _drain_events(session)
        no_speech = next(
            event
            for event in events
            if event["type"] == "transcript.no_speech"
        )
        assert no_speech["reason"] == "insufficient_acoustic_evidence"
        assert no_speech["source"] == "acoustic_gate"
        assert no_speech["audioEvidence"]["eligible"] is False
        assert no_speech["audioEvidence"]["energeticDurationMs"] == 20
        assert gemma.request_id is None
        assert not any(
            event["type"] == "transcript.final"
            for event in events
        )
        await session.close()

    asyncio.run(scenario())


def test_implausibly_long_gemma_text_is_not_committed_as_speech() -> None:
    async def scenario() -> None:
        gemma = _GemmaTranscriber(
            text="I'm not sure if I'm supposed to be doing this"
        )
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
            gemma_transcriber=gemma,  # type: ignore[arg-type]
        )
        await session.feed(
            np.full(3_200, 1_000, dtype="<i2").tobytes()
        )
        await session._finish_turn()

        events = _drain_events(session)
        no_speech = next(
            event
            for event in events
            if event["type"] == "transcript.no_speech"
        )
        assert no_speech["reason"] == "transcript_audio_mismatch"
        assert no_speech["source"] == "gemma_e4"
        assert no_speech["audioEvidence"]["eligible"] is True
        assert no_speech["transcriptionAttempts"] == 1
        assert gemma.request_id is not None
        assert not any(
            event["type"] == "transcript.final"
            for event in events
        )
        await session.close()

    asyncio.run(scenario())


def test_explicit_gemma_no_speech_does_not_fall_back_or_finalize() -> None:
    async def scenario() -> None:
        gemma = _GemmaTranscriber(text="")
        primary = _PrimaryTranscriber()
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
            gemma_transcriber=gemma,  # type: ignore[arg-type]
            primary_transcriber=primary,  # type: ignore[arg-type]
            primary_transcriber_enabled=True,
        )
        await session.feed(
            np.full(3_200, 1_000, dtype="<i2").tobytes()
        )
        await session._finish_turn()

        events = _drain_events(session)
        no_speech = next(
            event
            for event in events
            if event["type"] == "transcript.no_speech"
        )
        assert no_speech["reason"] == "gemma_no_speech"
        assert no_speech["source"] == "gemma_e4"
        assert no_speech["model"]["promptVersion"] == (
            "gemma-e4-transcript-compact-v2"
        )
        assert no_speech["transcriptionAttempts"] == 1
        assert primary.request_id is None
        assert not any(
            event["type"] == "transcript.final"
            for event in events
        )
        await session.close()

    asyncio.run(scenario())


def test_short_grounded_utterance_remains_transcribable() -> None:
    async def scenario() -> None:
        gemma = _GemmaTranscriber(text="Yes.")
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
            gemma_transcriber=gemma,  # type: ignore[arg-type]
        )
        await session.feed(
            np.full(3_200, 1_000, dtype="<i2").tobytes()
        )
        await session._finish_turn()

        final = next(
            event
            for event in _drain_events(session)
            if event["type"] == "transcript.final"
        )
        assert final["text"] == "Yes."
        assert gemma.request_id is not None
        await session.close()

    asyncio.run(scenario())


def test_gemma_failure_uses_only_explicit_faster_whisper_rollback() -> None:
    async def scenario() -> None:
        gemma = _GemmaTranscriber(error="gemma_transcript_invalid_json")
        primary = _PrimaryTranscriber()
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
            gemma_transcriber=gemma,  # type: ignore[arg-type]
            primary_transcriber=primary,  # type: ignore[arg-type]
            primary_transcriber_enabled=True,
        )
        await session.feed(np.full(3_200, 1_000, dtype="<i2").tobytes())
        await session._finish_turn()

        final = next(
            event for event in _drain_events(session) if event["type"] == "transcript.final"
        )
        assert final["text"] == "The accurate endpoint transcript."
        assert final["source"] == "faster_whisper_gpu"
        assert final["fallbackReason"] == "gemma_transcript_invalid_json"
        assert final["refinementAvailable"] is False
        assert gemma.request_id is not None
        assert primary.request_id == gemma.request_id
        await session.close()

    asyncio.run(scenario())


def test_no_selected_recognizer_fails_visibly_without_stale_text() -> None:
    async def scenario() -> None:
        primary = _PrimaryTranscriber()
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
            primary_transcriber=primary,  # type: ignore[arg-type]
            primary_transcriber_enabled=False,
        )
        await session.feed(np.full(3_200, 1_000, dtype="<i2").tobytes())
        completed_audio = session._turn_audio
        await session._finish_turn()

        events = _drain_events(session)
        assert not any(event["type"] == "transcript.final" for event in events)
        error = next(event for event in events if event["type"] == "error")
        assert error["code"] == "input.transcription_failed"
        assert error["fallbackReason"] is None
        assert primary.request_id is None
        assert len(completed_audio) == 0
        await session.close()

    asyncio.run(scenario())


def test_primary_control_cancels_active_remote_work_without_text_fallback() -> None:
    async def scenario() -> None:
        primary = _BlockingPrimaryTranscriber()
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
            primary_transcriber=primary,  # type: ignore[arg-type]
        )
        await session.feed(np.full(3_200, 1_000, dtype="<i2").tobytes())
        turn_id = str(session._active_turn_id)
        finish = asyncio.create_task(session._finish_turn())
        await primary.started.wait()

        await session.handle_control(
            {"type": "transcript.primary.cancel", "turnId": turn_id}
        )
        await finish

        events = _drain_events(session)
        cancelled = next(
            event
            for event in events
            if event["type"] == "transcript.primary.cancelled"
        )
        assert primary.cancel_request_id == turn_id
        assert cancelled["fallbackReason"] == "primary_cancelled"
        assert not any(event["type"] == "transcript.final" for event in events)
        await session.close()

    asyncio.run(scenario())


def test_remote_faster_whisper_contract_is_pinned_and_raw_pcm() -> None:
    async def scenario() -> None:
        captured: dict[str, Any] = {}
        model_id = "dropbox-dash/faster-whisper-large-v3-turbo"
        revision = "revision"

        def handler(request: httpx.Request) -> httpx.Response:
            body = request.read()
            captured["headers"] = dict(request.headers)
            captured["body"] = body
            return httpx.Response(
                200,
                json={
                    "schema": "maya.remote-faster-whisper.transcription.v1",
                    "requestId": "capture-1",
                    "text": "Pinned transcript.",
                    "language": "en",
                    "languageProbability": 0.98,
                    "model": {
                        "id": model_id,
                        "revision": revision,
                        "device": "cuda",
                        "computeType": "int8_float16",
                    },
                    "audio": {
                        "format": "pcm_s16le",
                        "sampleRate": 16_000,
                        "channels": 1,
                        "frames": len(body) // 2,
                    },
                    "timing": {
                        "queueMs": 1.0,
                        "inferenceMs": 200.0,
                        "totalMs": 201.0,
                    },
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            transcriber = RemoteFasterWhisperTranscriber(
                client,
                base_url="http://127.0.0.1:18195",
                model_id=model_id,
                model_revision=revision,
                compute_type="int8_float16",
                timeout_seconds=1.0,
            )
            pcm = np.full(160, 1_000, dtype="<i2").tobytes()
            result = await transcriber.transcribe(
                pcm,
                request_id="capture-1",
                initial_prompt="Corrected context.",
                hotwords=("Maya",),
            )

        assert captured["body"] == pcm
        headers = captured["headers"]
        assert headers["x-maya-audio-format"] == "pcm_s16le"
        assert headers["x-maya-sample-rate"] == "16000"
        assert headers["x-maya-channels"] == "1"
        encoded = headers["x-maya-context"]
        padding = "=" * (-len(encoded) % 4)
        context = json.loads(base64.urlsafe_b64decode(encoded + padding).decode("utf-8"))
        assert context == {
            "initialPrompt": "Corrected context.",
            "hotwords": ["Maya"],
        }
        assert result.text == "Pinned transcript."
        assert result.compute_type == "int8_float16"

    asyncio.run(scenario())


def test_remote_faster_whisper_cancel_uses_the_bounded_contract() -> None:
    async def scenario() -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["method"] = request.method
            captured["path"] = request.url.path
            return httpx.Response(
                202,
                json={
                    "schema": "maya.remote-faster-whisper.transcription.v1",
                    "status": "cancel_requested",
                    "requestId": "capture 1",
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            transcriber = RemoteFasterWhisperTranscriber(
                client,
                base_url="http://127.0.0.1:18195",
                model_id="dropbox-dash/faster-whisper-large-v3-turbo",
                model_revision="revision",
                compute_type="int8_float16",
                timeout_seconds=1.0,
            )
            assert await transcriber.cancel("capture 1") is True

        assert captured == {
            "method": "POST",
            "path": "/v1/transcriptions/capture 1/cancel",
        }

    asyncio.run(scenario())


def test_gemma_final_cache_supports_explicit_async_refinement_candidate() -> None:
    async def scenario() -> None:
        refiner = _Refiner()
        gemma = _GemmaTranscriber(text="A rough transcript.")
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=refiner,  # type: ignore[arg-type]
            gemma_transcriber=gemma,  # type: ignore[arg-type]
        )
        await session.feed(np.full(3_200, 1_000, dtype="<i2").tobytes())
        turn_id = str(session._active_turn_id)
        await session._finish_turn()

        initial_events = _drain_events(session)
        speech_start = next(event for event in initial_events if event["type"] == "speech.start")
        final = next(event for event in initial_events if event["type"] == "transcript.final")
        assert speech_start["turnId"] == turn_id
        assert speech_start["captureId"] == turn_id
        assert final["turnId"] == turn_id
        assert final["captureId"] == turn_id
        assert final["text"] == "A rough transcript."
        assert final["refinementAvailable"] is True
        assert list(session._cached_turns) == [turn_id]

        await session.handle_control(
            {
                "type": "transcript.refine.request",
                "turnId": turn_id,
                "initialPrompt": "The active conversation mentions Alex.",
                "hotwords": ["Alex", "Maya", "alex"],
            }
        )
        job = session._refinement_jobs[turn_id]
        await job.task
        refinement_events = _drain_events(session)
        assert refinement_events[0]["type"] == "transcript.refine.started"
        assert refinement_events[0]["contextHints"] == {
            "initialPrompt": True,
            "hotwordCount": 2,
        }
        assert "active conversation mentions" not in json.dumps(refinement_events)
        candidate = refinement_events[1]
        assert candidate["type"] == "transcript.refine.candidate"
        assert candidate["turnId"] == candidate["captureId"] == turn_id
        assert candidate["baseText"] == "A rough transcript."
        assert candidate["text"] == "A corrected transcript."
        assert candidate["changed"] is True
        assert candidate["model"]["computeType"] == "int8"
        assert refiner.initial_prompt == "The active conversation mentions Alex."
        assert refiner.hotwords == ("Alex", "Maya")

        cached_pcm = session._cached_turns[turn_id].pcm
        await session.close()
        assert len(cached_pcm) == 0

    asyncio.run(scenario())


def test_refinement_control_schema_rejects_unbounded_or_extra_hints() -> None:
    async def scenario() -> None:
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
        )
        with pytest.raises(ValueError, match="accepts"):
            await session.handle_control(
                {
                    "type": "transcript.refine.request",
                    "turnId": "turn-1",
                    "instructions": "invent a transcript",
                }
            )
        with pytest.raises(ValueError, match="1 to 1000"):
            await session.handle_control(
                {
                    "type": "transcript.refine.request",
                    "turnId": "turn-1",
                    "initialPrompt": "x" * 1_001,
                }
            )
        with pytest.raises(ValueError, match="at most 32"):
            await session.handle_control(
                {
                    "type": "transcript.refine.request",
                    "turnId": "turn-1",
                    "hotwords": [f"name-{index}" for index in range(33)],
                }
            )
        await session.close()

    asyncio.run(scenario())


def test_completed_turn_cache_evicts_and_zeroes_oldest_pcm() -> None:
    async def scenario() -> None:
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=None,
        )
        buffers = [bytearray(np.full(10, index + 1, dtype="<i2").tobytes()) for index in range(4)]
        for index, pcm in enumerate(buffers):
            session._cache_completed_turn(
                turn_id=f"turn-{index}",
                transcript=f"text {index}",
                pcm=pcm,
            )
        assert list(session._cached_turns) == ["turn-1", "turn-2", "turn-3"]
        assert len(buffers[0]) == 0
        await session.close()
        assert all(len(buffer) == 0 for buffer in buffers)

    asyncio.run(scenario())


def test_refinement_cancel_suppresses_candidate() -> None:
    async def scenario() -> None:
        session = InputSession(
            loop=asyncio.get_running_loop(),
            vad=_Vad(),
            smart_turn=None,
            statuses={},
            max_turn_seconds=30,
            transcript_refiner=_CancellableRefiner(),  # type: ignore[arg-type]
        )
        pcm = bytearray(np.full(20, 100, dtype="<i2").tobytes())
        session._cache_completed_turn(
            turn_id="turn-1",
            transcript="base",
            pcm=pcm,
        )
        await session.handle_control({"type": "transcript.refine.request", "turnId": "turn-1"})
        job = session._refinement_jobs["turn-1"]
        await session.handle_control({"type": "transcript.refine.cancel", "turnId": "turn-1"})
        await job.task
        event_types = [event["type"] for event in _drain_events(session)]
        assert "transcript.refine.cancelled" in event_types
        assert "transcript.refine.candidate" not in event_types
        await session.close()

    asyncio.run(scenario())


def test_faster_whisper_uses_fixed_cpu_decode_and_transient_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _WhisperModel:
        def __init__(self, model_path: str, **kwargs: Any) -> None:
            captured["model_path"] = model_path
            captured["init"] = kwargs

        def transcribe(
            self,
            audio: np.ndarray,
            **kwargs: Any,
        ) -> tuple[list[SimpleNamespace], SimpleNamespace]:
            captured["audio_dtype"] = audio.dtype
            captured["transcribe"] = kwargs
            return (
                [SimpleNamespace(text=" Refined text. ")],
                SimpleNamespace(language="en", language_probability=0.9),
            )

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = _WhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", module)

    refiner = FasterWhisperRefiner(
        model_path=Path("/local/model"),
        model_id="test/model",
        model_revision="revision",
    )
    candidate = refiner._refine_sync(
        np.full(100, 100, dtype=np.int16),
        threading.Event(),
        "Corrected active conversation.",
        ("Maya", "Alex"),
    )

    assert candidate.text == "Refined text."
    assert captured["init"]["device"] == "cpu"
    assert captured["init"]["compute_type"] == "int8"
    assert captured["init"]["cpu_threads"] == 8
    assert captured["init"]["num_workers"] == 1
    assert captured["init"]["local_files_only"] is True
    assert captured["audio_dtype"] == np.float32
    assert captured["transcribe"]["condition_on_previous_text"] is False
    assert captured["transcribe"]["initial_prompt"] == "Corrected active conversation."
    assert captured["transcribe"]["hotwords"] == "Maya Alex"


def test_queued_faster_whisper_request_observes_cancel_before_model_use() -> None:
    async def scenario() -> None:
        refiner = FasterWhisperRefiner(
            model_path=Path("/local/model"),
            model_id="test/model",
            model_revision="revision",
        )
        await refiner._inference_lock.acquire()
        cancel = threading.Event()
        task = asyncio.create_task(
            refiner.refine(
                np.full(100, 100, dtype=np.int16),
                cancel=cancel,
            )
        )
        await asyncio.sleep(0.06)
        cancel.set()
        with pytest.raises(RefinementCancelled):
            await asyncio.wait_for(task, timeout=0.3)
        assert refiner._model is None
        assert refiner._inference_lock.locked()
        refiner._inference_lock.release()

    asyncio.run(scenario())
