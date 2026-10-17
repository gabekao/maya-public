from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

import httpx
import numpy as np
from fastapi import HTTPException, WebSocket
from fastapi.responses import Response, StreamingResponse
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from .config import Settings
from .delivery import instruction_for, normalize_delivery_plan

OUTPUT_SAMPLE_RATE = 24_000
OUTPUT_CHANNELS = 1
OUTPUT_SAMPLE_WIDTH_BITS = 16
OUTPUT_SAMPLE_WIDTH_BYTES = OUTPUT_SAMPLE_WIDTH_BITS // 8

BREAK_DURATIONS_MS = {
    "micro": 120,
    "beat": 320,
    "held": 700,
    "restart": 100,
}
MAX_BREAKS_PER_SESSION = 6
MAX_BREAK_SILENCE_MS = 2_500
MAX_HELD_BREAKS = 1
MAX_CONSECUTIVE_BREAKS = 3
MAX_FRAGMENTS_PER_SESSION = 512
MAX_TEXT_FRAGMENT_CHARS = 8_192
BREAK_COMPLETION_TIMEOUT_SECONDS = 30
RESTART_FADE_MS = 10
RESTART_FADE_SAMPLES = OUTPUT_SAMPLE_RATE * RESTART_FADE_MS // 1_000
RESTART_FADE_BYTES = RESTART_FADE_SAMPLES * OUTPUT_SAMPLE_WIDTH_BYTES

_OPTIONAL_HTTP_FIELDS = {
    "speed",
    "max_new_tokens",
    "initial_codec_chunk_frames",
    "non_streaming_mode",
}

_PROTECTED_INPUT_FIELDS = {
    "instructions",
    "ref_audio",
    "ref_text",
    "x_vector_only_mode",
}


class TtsProtocolError(ValueError):
    pass


class _ClientSender:
    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._lock = asyncio.Lock()

    async def send_json(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            await self._websocket.send_text(json.dumps(payload, separators=(",", ":")))

    async def send_bytes(self, payload: bytes) -> None:
        async with self._lock:
            await self._websocket.send_bytes(payload)

    async def send_fragment(
        self,
        *,
        start: dict[str, Any],
        pcm: bytes,
        done: dict[str, Any],
    ) -> None:
        """Send one boundary and its PCM without cross-task interleaving."""

        async with self._lock:
            await self._websocket.send_text(json.dumps(start, separators=(",", ":")))
            await self._websocket.send_bytes(pcm)
            await self._websocket.send_text(json.dumps(done, separators=(",", ":")))


class _BreakState:
    """Serialize client fragments around sentence-scoped Qwen audio."""

    def __init__(self, sender: _ClientSender) -> None:
        self._sender = sender
        self._lock = asyncio.Lock()
        self._audio_active = False
        self._current_fragment_id: str | None = None
        self._current_done: asyncio.Event | None = None
        self._pending_break: tuple[str, str] | None = None
        self._seen_fragment_ids: set[str] = set()
        self._break_count = 0
        self._break_silence_ms = 0
        self._held_break_count = 0
        self._consecutive_breaks = 0
        self._fade_next_audio = False

    async def begin_text(self, fragment_id: str) -> None:
        """Wait for the prior text fragment, then reserve one Qwen boundary."""

        while True:
            wait_for: asyncio.Event | None
            async with self._lock:
                if self._current_fragment_id is None and not self._audio_active:
                    self._register_fragment_id(fragment_id)
                    self._current_fragment_id = fragment_id
                    self._current_done = asyncio.Event()
                    self._consecutive_breaks = 0
                    return
                wait_for = self._current_done
            if wait_for is None:
                raise TtsProtocolError("the synthesis fragment state is invalid")
            try:
                await asyncio.wait_for(
                    wait_for.wait(),
                    timeout=BREAK_COMPLETION_TIMEOUT_SECONDS,
                )
            except TimeoutError as exc:
                raise TtsProtocolError(
                    "input.text timed out waiting for the preceding fragment; "
                    "send one flushable clause per text fragment"
                ) from exc

    async def note_audio_start(self) -> str:
        async with self._lock:
            if self._current_fragment_id is None:
                raise TtsProtocolError("Qwen opened audio without a pending text fragment")
            if self._audio_active:
                raise TtsProtocolError(
                    "Qwen opened more than one audio boundary for a text fragment"
                )
            self._audio_active = True
            return self._current_fragment_id

    async def pending_break_kind(self) -> str | None:
        async with self._lock:
            if self._pending_break is None:
                return None
            return self._pending_break[0]

    async def current_fragment_id(self) -> str:
        async with self._lock:
            if self._current_fragment_id is None:
                raise TtsProtocolError("Qwen closed audio without a pending text fragment")
            return self._current_fragment_id

    async def complete_audio(self) -> None:
        pending_break: tuple[str, str] | None
        done: asyncio.Event | None
        async with self._lock:
            if self._current_fragment_id is None:
                raise TtsProtocolError("Qwen closed audio without a pending text fragment")
            self._audio_active = False
            self._current_fragment_id = None
            done = self._current_done
            self._current_done = None
            pending_break = self._pending_break
            self._pending_break = None
        if pending_break is not None:
            kind, fragment_id = pending_break
            await self._emit_break(kind, fragment_id)
            if kind == "restart":
                async with self._lock:
                    self._fade_next_audio = True
        if done is not None:
            done.set()

    async def request(self, kind: str, fragment_id: str) -> None:
        if kind not in BREAK_DURATIONS_MS:
            raise TtsProtocolError("input.break kind must be micro, beat, held, or restart")

        duration_ms = BREAK_DURATIONS_MS[kind]
        pending_done: asyncio.Event | None = None
        emit_immediately = False
        async with self._lock:
            if self._pending_break is not None:
                raise TtsProtocolError("only one input.break may be pending")
            if self._break_count >= MAX_BREAKS_PER_SESSION:
                raise TtsProtocolError("the per-session input.break limit was reached")
            if self._break_silence_ms + duration_ms > MAX_BREAK_SILENCE_MS:
                raise TtsProtocolError("the per-session input.break silence limit was reached")
            if kind == "held" and self._held_break_count >= MAX_HELD_BREAKS:
                raise TtsProtocolError("only one held input.break is accepted per session")
            if self._consecutive_breaks >= MAX_CONSECUTIVE_BREAKS:
                raise TtsProtocolError("too many consecutive input.break messages")

            self._register_fragment_id(fragment_id)
            self._break_count += 1
            self._break_silence_ms += duration_ms
            if kind == "held":
                self._held_break_count += 1
            self._consecutive_breaks += 1
            if self._audio_active or self._current_fragment_id is not None:
                self._pending_break = (kind, fragment_id)
                pending_done = self._current_done
            else:
                emit_immediately = True

        if emit_immediately:
            await self._emit_break(kind, fragment_id)
            if kind == "restart":
                async with self._lock:
                    self._fade_next_audio = True
            return

        if pending_done is None:
            raise TtsProtocolError("the synthesis fragment state is invalid")
        try:
            await asyncio.wait_for(
                pending_done.wait(),
                timeout=BREAK_COMPLETION_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            async with self._lock:
                if self._pending_break == (kind, fragment_id):
                    self._pending_break = None
            raise TtsProtocolError(
                "input.break timed out waiting for the preceding clause; "
                "send breaks after a flushable sentence boundary"
            ) from exc

    async def consume_fade_next(self) -> bool:
        async with self._lock:
            if not self._fade_next_audio:
                return False
            self._fade_next_audio = False
            return True

    def _register_fragment_id(self, fragment_id: str) -> None:
        if fragment_id in self._seen_fragment_ids:
            raise TtsProtocolError("fragment_id values must be unique per session")
        if len(self._seen_fragment_ids) >= MAX_FRAGMENTS_PER_SESSION:
            raise TtsProtocolError("the per-session fragment limit was reached")
        self._seen_fragment_ids.add(fragment_id)

    async def _emit_break(self, kind: str, fragment_id: str) -> None:
        duration_ms = BREAK_DURATIONS_MS[kind]
        pcm = silence_pcm(kind)
        descriptor = {
            "fragment_kind": "break",
            "fragment_id": fragment_id,
            "break_kind": kind,
            "duration_ms": duration_ms,
            "format": "pcm",
            "sample_rate": OUTPUT_SAMPLE_RATE,
            "channels": OUTPUT_CHANNELS,
            "sentence_text": "",
        }
        await self._sender.send_fragment(
            start={"type": "audio.start", **descriptor},
            pcm=pcm,
            done={
                "type": "audio.done",
                **descriptor,
                "total_bytes": len(pcm),
                "total_samples": len(pcm) // OUTPUT_SAMPLE_WIDTH_BYTES,
                "error": False,
            },
        )


def silence_pcm(kind: str) -> bytes:
    """Return exact-duration PCM16LE digital silence for a closed break kind."""

    try:
        duration_ms = BREAK_DURATIONS_MS[kind]
    except KeyError as exc:
        raise ValueError(f"unsupported break kind: {kind}") from exc
    samples = OUTPUT_SAMPLE_RATE * duration_ms // 1_000
    return bytes(samples * OUTPUT_SAMPLE_WIDTH_BYTES)


def apply_restart_fade(
    pcm: bytes,
    *,
    fade_in: bool = False,
    fade_out: bool = False,
) -> bytes:
    """Apply a short linear edge fade without changing PCM length."""

    if not pcm or (not fade_in and not fade_out):
        return pcm
    even_length = len(pcm) - (len(pcm) % OUTPUT_SAMPLE_WIDTH_BYTES)
    if even_length <= 0:
        return pcm
    samples = np.frombuffer(pcm[:even_length], dtype="<i2").copy()
    fade_samples = min(
        samples.size,
        OUTPUT_SAMPLE_RATE * RESTART_FADE_MS // 1_000,
    )
    if fade_samples > 0 and fade_in:
        gain = np.linspace(0.0, 1.0, fade_samples, dtype=np.float64)
        samples[:fade_samples] = np.rint(samples[:fade_samples].astype(np.float64) * gain).astype(
            np.int16
        )
    if fade_samples > 0 and fade_out:
        gain = np.linspace(1.0, 0.0, fade_samples, dtype=np.float64)
        samples[-fade_samples:] = np.rint(samples[-fade_samples:].astype(np.float64) * gain).astype(
            np.int16
        )
    rendered = samples.astype("<i2", copy=False).tobytes()
    return rendered + pcm[even_length:]


def _validated_fragment_id(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 128 or not value.isprintable():
        raise TtsProtocolError("fragment_id must be a non-empty string of at most 128 characters")
    return value


def _http_error(status_code: int, message: str, param: str | None = None) -> None:
    raise HTTPException(
        status_code=status_code,
        detail={
            "message": message,
            "type": "BadRequestError",
            "param": param,
            "code": status_code,
        },
    )


def prepare_http_payload(
    body: Any,
    settings: Settings,
) -> tuple[dict[str, Any], bool]:
    if not isinstance(body, dict):
        _http_error(400, "Request body must be a JSON object")

    protected = sorted(_PROTECTED_INPUT_FIELDS.intersection(body))
    if protected:
        _http_error(
            400,
            "Caller-supplied voice instructions or reference-voice fields are "
            "not accepted; use delivery_plan.",
            protected[0],
        )

    text = body.get("input")
    if not isinstance(text, str) or text == "":
        _http_error(400, "input must be a non-empty string", "input")

    supplied_model = body.get("model", settings.model_id)
    if supplied_model != settings.model_id:
        _http_error(404, "The requested model is not served by this sidecar", "model")

    supplied_voice = body.get("voice", settings.voice)
    if supplied_voice != settings.voice:
        _http_error(400, f"voice must be {settings.voice}", "voice")

    supplied_language = body.get("language", settings.language)
    if supplied_language != settings.language:
        _http_error(400, f"language must be {settings.language}", "language")

    supplied_task = body.get("task_type", "CustomVoice")
    if supplied_task != "CustomVoice":
        _http_error(400, "task_type must be CustomVoice", "task_type")

    response_format = body.get("response_format", "wav")
    if response_format not in {"wav", "pcm"}:
        _http_error(400, "response_format must be wav or pcm", "response_format")

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        _http_error(400, "stream must be a boolean", "stream")

    speed = body.get("speed", 1.0)
    if not isinstance(speed, (int, float)) or isinstance(speed, bool):
        _http_error(400, "speed must be numeric", "speed")
    if not 0.25 <= float(speed) <= 4.0:
        _http_error(400, "speed must be from 0.25 to 4.0", "speed")
    if stream and float(speed) != 1.0:
        _http_error(400, "streaming synthesis requires speed 1.0", "speed")

    plan, used_fallback = normalize_delivery_plan(body.get("delivery_plan"))
    payload: dict[str, Any] = {
        "model": settings.model_id,
        "voice": settings.voice,
        "language": settings.language,
        "task_type": "CustomVoice",
        "input": text,
        "response_format": response_format,
        "stream": stream,
        "instructions": instruction_for(plan),
    }
    for field in _OPTIONAL_HTTP_FIELDS:
        if field in body:
            payload[field] = body[field]
    if stream:
        if body.get("stream_format") not in (None, "audio"):
            _http_error(
                400,
                "stream_format must be audio; SSE is not exposed by this gateway",
                "stream_format",
            )
        payload["stream_format"] = "audio"
    elif "stream_format" in body:
        _http_error(
            400,
            "stream_format is only valid when stream is true",
            "stream_format",
        )
    return payload, used_fallback


async def proxy_http_speech(
    client: httpx.AsyncClient,
    settings: Settings,
    body: Any,
) -> Response:
    payload, used_fallback = prepare_http_payload(body, settings)
    request = client.build_request(
        "POST",
        f"{settings.vllm_http_url}/v1/audio/speech",
        json=payload,
    )
    try:
        upstream = await client.send(request, stream=True)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "message": f"Local Qwen runtime is unavailable: {type(exc).__name__}",
                "type": "ServiceUnavailableError",
                "param": None,
                "code": 503,
            },
        ) from exc

    response_headers = {
        "x-maya-audio-sample-rate": str(OUTPUT_SAMPLE_RATE),
        "x-maya-audio-channels": str(OUTPUT_CHANNELS),
        "x-maya-audio-sample-width": str(OUTPUT_SAMPLE_WIDTH_BITS),
        "x-maya-delivery-plan-fallback": str(used_fallback).lower(),
    }

    if upstream.status_code >= 400:
        content = await upstream.aread()
        content_type = upstream.headers.get("content-type")
        await upstream.aclose()
        if content_type:
            response_headers["content-type"] = content_type
        return Response(
            content=content,
            status_code=upstream.status_code,
            headers=response_headers,
        )

    content_type = upstream.headers.get(
        "content-type",
        "audio/wav" if payload["response_format"] == "wav" else "application/octet-stream",
    )

    async def chunks() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(
        chunks(),
        status_code=upstream.status_code,
        media_type=content_type,
        headers=response_headers,
    )


def prepare_ws_config(
    message: Any,
    settings: Settings,
) -> tuple[dict[str, Any], bool]:
    if not isinstance(message, dict) or message.get("type") != "session.config":
        raise ValueError("the first message must be a session.config object")

    protected = sorted(_PROTECTED_INPUT_FIELDS.intersection(message))
    if protected:
        raise ValueError(
            "caller-supplied instructions and reference-voice fields are not "
            "accepted; use delivery_plan"
        )
    allowed_fields = {
        "type",
        "model",
        "voice",
        "language",
        "task_type",
        "response_format",
        "speed",
        "delivery_plan",
        "max_new_tokens",
        "initial_codec_chunk_frames",
        "non_streaming_mode",
    }
    extra_fields = set(message) - allowed_fields
    if extra_fields:
        raise ValueError("unsupported session.config field: " + sorted(extra_fields)[0])

    if message.get("model", settings.model_id) != settings.model_id:
        raise ValueError("session.config model does not match the pinned model")
    if message.get("voice", settings.voice) != settings.voice:
        raise ValueError(f"session.config voice must be {settings.voice}")
    if message.get("language", settings.language) != settings.language:
        raise ValueError(f"session.config language must be {settings.language}")
    if message.get("task_type", "CustomVoice") != "CustomVoice":
        raise ValueError("session.config task_type must be CustomVoice")
    if message.get("response_format", "pcm") != "pcm":
        raise ValueError("streaming synthesis response_format must be pcm")
    if message.get("speed", 1.0) != 1.0:
        raise ValueError("streaming synthesis speed must be 1.0")

    plan, used_fallback = normalize_delivery_plan(message.get("delivery_plan"))
    config: dict[str, Any] = {
        "type": "session.config",
        "model": settings.model_id,
        "voice": settings.voice,
        "language": settings.language,
        "task_type": "CustomVoice",
        "response_format": "pcm",
        "stream_audio": True,
        "instructions": instruction_for(plan),
    }
    for field in (
        "max_new_tokens",
        "initial_codec_chunk_frames",
        "non_streaming_mode",
    ):
        if field in message:
            config[field] = message[field]
    return config, used_fallback


async def proxy_ws_speech(client_ws: WebSocket, settings: Settings) -> None:
    initial = await client_ws.receive()
    if initial["type"] == "websocket.disconnect":
        return
    if initial.get("bytes") is not None:
        await _send_ws_error(
            client_ws,
            "tts.invalid_session_config",
            "session.config must be a JSON text message",
            recoverable=False,
        )
        await client_ws.close(code=1003)
        return

    try:
        initial_json = json.loads(initial.get("text") or "")
        upstream_config, used_fallback = prepare_ws_config(initial_json, settings)
    except (json.JSONDecodeError, ValueError) as exc:
        await _send_ws_error(
            client_ws,
            "tts.invalid_session_config",
            str(exc),
            recoverable=False,
        )
        await client_ws.close(code=1008)
        return

    try:
        async with connect(
            settings.vllm_ws_url,
            open_timeout=10,
            close_timeout=5,
            max_size=4 * 1024 * 1024,
        ) as upstream_ws:
            await upstream_ws.send(json.dumps(upstream_config, separators=(",", ":")))
            sender = _ClientSender(client_ws)
            break_state = _BreakState(sender)
            if used_fallback:
                await _send_ws_error(
                    client_ws,
                    "tts.delivery_plan_fallback",
                    "The supplied delivery_plan was malformed; the neutral plan was applied.",
                    recoverable=True,
                )

            to_upstream = asyncio.create_task(
                _relay_client_to_qwen(
                    client_ws,
                    upstream_ws,
                    break_state,
                )
            )
            to_client = asyncio.create_task(
                _relay_qwen_to_client(
                    upstream_ws,
                    sender,
                    break_state,
                )
            )
            done, pending = await asyncio.wait(
                {to_upstream, to_client},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if task.cancelled():
                    continue
                exception = task.exception()
                if exception is not None:
                    raise exception
    except ConnectionClosed:
        return
    except TtsProtocolError as exc:
        await _send_ws_error(
            client_ws,
            "tts.invalid_input",
            str(exc),
            recoverable=False,
        )
        with suppress(RuntimeError):
            await client_ws.close(code=1008)
    except Exception as exc:
        await _send_ws_error(
            client_ws,
            "tts.upstream_unavailable",
            f"Local Qwen streaming failed: {type(exc).__name__}",
            recoverable=False,
        )
        with suppress(RuntimeError):
            await client_ws.close(code=1011)


async def _relay_client_to_qwen(
    client_ws: WebSocket,
    upstream_ws: Any,
    break_state: _BreakState,
) -> None:
    while True:
        message = await client_ws.receive()
        if message["type"] == "websocket.disconnect":
            await upstream_ws.close()
            return
        if message.get("bytes") is not None:
            raise TtsProtocolError("synthesis input messages must be JSON text")
        try:
            payload = json.loads(message.get("text") or "")
        except json.JSONDecodeError as exc:
            raise TtsProtocolError("synthesis input message is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise TtsProtocolError("synthesis input message must be an object")

        message_type = payload.get("type")
        if message_type == "input.text":
            if set(payload) != {"type", "text", "fragment_id"}:
                raise TtsProtocolError("input.text requires only type, text, and fragment_id")
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_FRAGMENT_CHARS:
                raise TtsProtocolError(
                    f"input.text text must contain 1 to {MAX_TEXT_FRAGMENT_CHARS} characters"
                )
            if "<MAYA_" in text:
                raise TtsProtocolError("hidden MAYA control markers are not accepted as input.text")
            fragment_id = _validated_fragment_id(payload.get("fragment_id"))
            sanitized = {"type": "input.text", "text": text}
            await break_state.begin_text(fragment_id)
        elif message_type == "input.break":
            if set(payload) != {"type", "kind", "fragment_id"}:
                raise TtsProtocolError("input.break requires only type, kind, and fragment_id")
            kind = payload.get("kind")
            if not isinstance(kind, str):
                raise TtsProtocolError("input.break kind must be a string")
            fragment_id = _validated_fragment_id(payload.get("fragment_id"))
            await break_state.request(kind, fragment_id)
            continue
        elif message_type == "input.done":
            if set(payload) != {"type"}:
                raise TtsProtocolError("input.done accepts only type")
            sanitized = {"type": "input.done"}
        elif message_type == "session.close":
            if set(payload) != {"type"}:
                raise TtsProtocolError("session.close accepts only type")
            await upstream_ws.send('{"type":"session.close"}')
            return
        else:
            raise TtsProtocolError(
                "only input.text, input.break, input.done, and session.close are accepted"
            )
        await upstream_ws.send(json.dumps(sanitized, separators=(",", ":")))


async def _relay_qwen_to_client(
    upstream_ws: Any,
    sender: _ClientSender,
    break_state: _BreakState,
) -> None:
    tail_pcm = bytearray()
    fade_in_pcm = bytearray()
    fade_in_pending = False
    audio_open = False
    deferred_events: list[dict[str, Any]] = []

    async def append_tail(pcm: bytes) -> None:
        tail_pcm.extend(pcm)
        overflow = len(tail_pcm) - RESTART_FADE_BYTES
        if overflow <= 0:
            return
        flush_bytes = overflow - (overflow % OUTPUT_SAMPLE_WIDTH_BYTES)
        if flush_bytes <= 0:
            return
        await sender.send_bytes(bytes(tail_pcm[:flush_bytes]))
        del tail_pcm[:flush_bytes]

    async for message in upstream_ws:
        if isinstance(message, bytes):
            if not message:
                continue
            if not audio_open:
                raise ValueError("Qwen returned PCM outside an audio boundary")
            if len(message) % OUTPUT_SAMPLE_WIDTH_BYTES:
                raise ValueError("Qwen returned incomplete PCM16 samples")
            if fade_in_pending:
                fade_in_pcm.extend(message)
                if len(fade_in_pcm) < RESTART_FADE_BYTES:
                    continue
                fade_edge = bytes(fade_in_pcm[:RESTART_FADE_BYTES])
                remainder = bytes(fade_in_pcm[RESTART_FADE_BYTES:])
                fade_in_pcm.clear()
                fade_in_pending = False
                await append_tail(
                    apply_restart_fade(
                        fade_edge,
                        fade_in=True,
                    )
                )
                if remainder:
                    await append_tail(remainder)
                continue
            await append_tail(message)
            continue
        try:
            event = json.loads(message)
        except json.JSONDecodeError as exc:
            raise ValueError("Qwen sent an invalid JSON event") from exc
        if not isinstance(event, dict):
            raise ValueError("Qwen sent an invalid event")
        if event.get("type") == "audio.start":
            if event.get("format") != "pcm" or event.get("sample_rate") != 24_000:
                raise ValueError("Qwen returned an unexpected audio format")
            if audio_open or tail_pcm or fade_in_pcm:
                raise ValueError("Qwen opened overlapping audio boundaries")
            fragment_id = await break_state.note_audio_start()
            audio_open = True
            fade_in_pending = await break_state.consume_fade_next()
            await sender.send_json(
                {
                    **event,
                    "fragment_kind": "text",
                    "fragment_id": fragment_id,
                }
            )
            continue
        if event.get("type") == "audio.done":
            if not audio_open:
                raise ValueError("Qwen closed audio without opening a boundary")
            fragment_id = await break_state.current_fragment_id()
            pending_kind = await break_state.pending_break_kind()
            if fade_in_pending:
                await append_tail(
                    apply_restart_fade(
                        bytes(fade_in_pcm),
                        fade_in=True,
                    )
                )
                fade_in_pcm.clear()
                fade_in_pending = False
            if tail_pcm:
                await sender.send_bytes(
                    apply_restart_fade(
                        bytes(tail_pcm),
                        fade_out=pending_kind == "restart",
                    )
                )
                tail_pcm.clear()
            for deferred in deferred_events:
                await sender.send_json(deferred)
            deferred_events.clear()
            await sender.send_json(
                {
                    **event,
                    "fragment_kind": "text",
                    "fragment_id": fragment_id,
                }
            )
            await break_state.complete_audio()
            audio_open = False
            continue
        if audio_open:
            deferred_events.append(event)
            continue
        await sender.send_json(event)
    if fade_in_pcm:
        await append_tail(
            apply_restart_fade(
                bytes(fade_in_pcm),
                fade_in=fade_in_pending,
            )
        )
    if tail_pcm:
        await sender.send_bytes(bytes(tail_pcm))
    for deferred in deferred_events:
        await sender.send_json(deferred)


async def _send_ws_error(
    websocket: WebSocket,
    code: str,
    message: str,
    *,
    recoverable: bool,
) -> None:
    with suppress(RuntimeError, ConnectionClosed):
        await websocket.send_json(
            {
                "type": "error",
                "code": code,
                "message": message,
                "recoverable": recoverable,
            }
        )
