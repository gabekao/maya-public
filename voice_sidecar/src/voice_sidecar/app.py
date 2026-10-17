from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager, suppress
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import (
    GEMMA_QUANTIZATION,
    GEMMA_RUNTIME_DISABLED,
    GEMMA_RUNTIME_EXTERNAL,
    GEMMA_RUNTIME_MANAGED_LOCAL,
    TRANSCRIPT_PRIMARY_COMPUTE_TYPE,
    TRANSCRIPT_SUPERVISOR_MODEL_ID,
    TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
    Settings,
)
from .gemma import (
    GemmaAudioTranscriber,
    GemmaScheduler,
    GemmaSessionConfig,
    validate_gemma_session_config,
)
from .input_pipeline import (
    CHANNELS,
    SAMPLE_RATE,
    InputRuntime,
    InputSessionCapacityError,
)
from .refinement import (
    EmbeddedFasterWhisperTranscriber,
    RemoteFasterWhisperTranscriber,
)
from .tts_proxy import proxy_http_speech, proxy_ws_speech

_MAX_LISTEN_PENDING_PCM_BYTES = 512 * 1024


class _ListenAudioBackpressureError(RuntimeError):
    pass


class _ListenAudioPump:
    """Serialize microphone frames without blocking control-frame receipt."""

    def __init__(
        self,
        session: Any,
        *,
        max_pending_bytes: int = _MAX_LISTEN_PENDING_PCM_BYTES,
    ) -> None:
        self._session = session
        self._max_pending_bytes = max(1, int(max_pending_bytes))
        self._queue: asyncio.Queue[bytearray] = asyncio.Queue()
        self._pending_bytes = 0

    @property
    def pending_bytes(self) -> int:
        return self._pending_bytes

    def submit(self, pcm: bytes) -> None:
        if len(pcm) > self._max_pending_bytes - self._pending_bytes:
            raise _ListenAudioBackpressureError(
                "Microphone processing fell behind the live input stream."
            )
        owned_pcm = bytearray(pcm)
        self._pending_bytes += len(owned_pcm)
        self._queue.put_nowait(owned_pcm)

    async def run(self) -> None:
        while True:
            pcm = await self._queue.get()
            try:
                await self._session.feed(pcm)
            finally:
                self._pending_bytes = max(
                    0,
                    self._pending_bytes - len(pcm),
                )
                _wipe_pcm(pcm)
                self._queue.task_done()
            await asyncio.sleep(0)

    def clear(self) -> None:
        while True:
            try:
                pcm = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self._pending_bytes = max(
                0,
                self._pending_bytes - len(pcm),
            )
            _wipe_pcm(pcm)
            self._queue.task_done()


def _wipe_pcm(pcm: bytearray) -> None:
    if pcm:
        pcm[:] = b"\x00" * len(pcm)


def create_app(settings: Settings | None = None) -> FastAPI:
    configured = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        timeout = httpx.Timeout(connect=5, read=None, write=30, pool=5)
        limits = httpx.Limits(max_connections=16, max_keepalive_connections=8)
        async with httpx.AsyncClient(
            timeout=timeout,
            limits=limits,
            trust_env=False,
        ) as client:
            app.state.http_client = client
            app.state.gemma_scheduler = GemmaScheduler(
                client,
                base_url=configured.gemma_http_url,
                model=configured.gemma_model_id,
            )
            app.state.gemma_transcriber = (
                GemmaAudioTranscriber(
                    app.state.gemma_scheduler,
                    model_id=configured.gemma_model_id,
                    model_revision=configured.gemma_model_revision,
                )
                if (
                    configured.gemma_runtime_mode != GEMMA_RUNTIME_DISABLED
                    and configured.gemma_transcription_enabled
                )
                else None
            )
            if configured.faster_whisper_enabled and configured.faster_whisper_embedded:
                app.state.transcript_primary = EmbeddedFasterWhisperTranscriber(
                    model_path=(
                        configured.state_root
                        / "models"
                        / "faster-whisper-large-v3-turbo"
                        / TRANSCRIPT_SUPERVISOR_MODEL_REVISION
                    ),
                    model_id=TRANSCRIPT_SUPERVISOR_MODEL_ID,
                    model_revision=TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
                    compute_type=TRANSCRIPT_PRIMARY_COMPUTE_TYPE,
                    timeout_seconds=configured.faster_whisper_timeout_seconds,
                )
                await asyncio.to_thread(app.state.transcript_primary.load)
            else:
                app.state.transcript_primary = (
                    RemoteFasterWhisperTranscriber(
                        client,
                        base_url=configured.faster_whisper_http_url,
                        model_id=TRANSCRIPT_SUPERVISOR_MODEL_ID,
                        model_revision=TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
                        compute_type=TRANSCRIPT_PRIMARY_COMPUTE_TYPE,
                        timeout_seconds=configured.faster_whisper_timeout_seconds,
                    )
                    if configured.faster_whisper_enabled
                    else None
                )
            app.state.input_runtime = InputRuntime(
                manifest_path=configured.input_models_manifest,
                max_turn_seconds=configured.max_turn_seconds,
                primary_transcriber=app.state.transcript_primary,
                primary_transcriber_enabled=configured.faster_whisper_enabled,
                gemma_transcriber=app.state.gemma_transcriber,
                transcript_refinement_enabled=(
                    configured.transcript_refinement_enabled
                ),
                gemma_scheduler=app.state.gemma_scheduler,
            )
            try:
                yield
            finally:
                await app.state.gemma_scheduler.close()

    app = FastAPI(
        title="Maya local voice sidecar",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.settings = configured
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost"],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(configured.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["content-type"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        _request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        if isinstance(exc.detail, dict):
            detail = exc.detail
        else:
            detail = {
                "message": str(exc.detail),
                "type": "RequestError",
                "param": None,
                "code": exc.status_code,
            }
        return JSONResponse(
            {"error": detail},
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.get("/healthz")
    async def healthz(request: Request) -> JSONResponse:
        qwen, gemma, transcript_primary = await asyncio.gather(
            _probe_qwen_liveness(
                request.app.state.http_client,
                configured,
            ),
            _probe_gemma_liveness(
                request.app.state.http_client,
                configured,
            ),
            _probe_transcript_liveness(
                request.app.state.transcript_primary,
                configured,
            ),
        )
        input_components = _input_statuses_with_primary(
            request.app.state.input_runtime.statuses,
            transcript_primary,
            readiness=False,
        )
        return JSONResponse(
            {
                "status": "alive",
                "service": "maya-public-voice-sidecar",
                "listen": {
                    "sample_rate": SAMPLE_RATE,
                    "channels": CHANNELS,
                    "format": "pcm_s16le",
                    "components": input_components,
                },
                "qwen": qwen,
                "gemma": {
                    **gemma,
                    **_gemma_runtime_metadata(configured),
                },
                "transcript_primary": transcript_primary,
                "synthesis": {
                    "model": configured.model_id,
                    "revision": configured.model_revision,
                    "voice": configured.voice,
                    "language": configured.language,
                    "sample_rate": 24_000,
                    "channels": 1,
                    "format": "pcm_s16le",
                },
            }
        )

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        (
            readiness,
            gemma_readiness,
            transcript_readiness,
        ) = await asyncio.gather(
            _probe_qwen_readiness(
                request.app.state.http_client,
                configured,
            ),
            _probe_gemma_readiness(
                request.app.state.http_client,
                configured,
            ),
            _probe_transcript_readiness(
                request.app.state.transcript_primary,
                configured,
            ),
        )
        model_snapshot_present = configured.model_path.is_dir()
        gemma_required = configured.gemma_runtime_mode == GEMMA_RUNTIME_MANAGED_LOCAL
        gemma_snapshot_present = (
            configured.gemma_model_path.is_file()
            and configured.gemma_mmproj_path.is_file()
            if gemma_required
            else None
        )
        input_statuses = _input_statuses_with_primary(
            request.app.state.input_runtime.statuses,
            transcript_readiness,
            readiness=True,
        )
        required_input_ready = all(
            status["state"] == "ready"
            for status in input_statuses.values()
            if status.get("required")
        )
        input_degraded = any(
            status["state"] not in {"ready", "disabled"}
            for status in input_statuses.values()
        )
        ready, degraded = _readiness_state(
            configured,
            qwen_ready=bool(readiness["ready"]),
            gemma_ready=bool(gemma_readiness["ready"]),
            model_snapshot_present=model_snapshot_present,
            gemma_snapshot_present=gemma_snapshot_present,
            required_input_ready=required_input_ready,
            input_degraded=input_degraded,
            transcript_primary_ready=bool(transcript_readiness["ready"]),
            transcript_primary_enabled=configured.faster_whisper_enabled,
        )
        startup = _startup_status(
            configured,
            readiness=readiness,
            gemma_readiness=gemma_readiness,
            transcript_readiness=transcript_readiness,
            input_statuses=input_statuses,
            model_snapshot_present=model_snapshot_present,
            gemma_snapshot_present=gemma_snapshot_present,
            ready=ready,
            degraded=degraded,
        )
        return JSONResponse(
            {
                "status": (
                    "degraded" if degraded else "ready" if ready else "not_ready"
                ),
                "startup": startup,
                "qwen": readiness,
                "gemma": {
                    **gemma_readiness,
                    **_gemma_runtime_metadata(configured),
                    "model_snapshot_present": gemma_snapshot_present,
                },
                "transcript_primary": transcript_readiness,
                "model_snapshot_present": model_snapshot_present,
                "input": {
                    "status": "degraded" if input_degraded else "ready",
                    "components": input_statuses,
                },
            },
            status_code=200 if ready else 503,
        )

    @app.post("/v1/audio/speech")
    async def audio_speech(request: Request):
        if not _http_origin_allowed(request, configured):
            return JSONResponse(
                {
                    "error": {
                        "message": "The request Origin is not allowed",
                        "type": "ForbiddenError",
                        "param": None,
                        "code": 403,
                    }
                },
                status_code=403,
            )
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse(
                {
                    "error": {
                        "message": "Request body is not valid JSON",
                        "type": "BadRequestError",
                        "param": None,
                        "code": 400,
                    }
                },
                status_code=400,
            )
        return await proxy_http_speech(
            request.app.state.http_client,
            configured,
            body,
        )

    @app.websocket("/v1/audio/speech/stream")
    async def audio_speech_stream(websocket: WebSocket) -> None:
        if not _origin_allowed(websocket, configured):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        await proxy_ws_speech(websocket, configured)

    @app.websocket("/v1/listen")
    async def listen(websocket: WebSocket) -> None:
        if not _origin_allowed(websocket, configured):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        await _run_listen_session(
            websocket,
            websocket.app.state.input_runtime,
            gemma_runtime_enabled=(
                configured.gemma_runtime_mode != GEMMA_RUNTIME_DISABLED
            ),
        )

    return app


async def _run_listen_session(
    websocket: WebSocket,
    runtime: InputRuntime,
    *,
    gemma_runtime_enabled: bool = True,
) -> None:
    session = None
    writer: asyncio.Task[None] | None = None
    receiver: asyncio.Task[None] | None = None
    audio_worker: asyncio.Task[None] | None = None
    audio_pump: _ListenAudioPump | None = None
    try:
        first = await websocket.receive()
        if first["type"] == "websocket.disconnect":
            return
        if first.get("bytes") is not None:
            await _listen_error(
                websocket,
                "listen.invalid_session_config",
                "session.config must be a JSON text message",
                recoverable=False,
            )
            await websocket.close(code=1003)
            return
        try:
            config = json.loads(first.get("text") or "")
            gemma_config = _validate_listen_config(config)
            if gemma_config.enabled and not gemma_runtime_enabled:
                raise ValueError("Gemma is disabled for this voice-sidecar run")
        except (json.JSONDecodeError, ValueError) as exc:
            await _listen_error(
                websocket,
                "listen.invalid_session_config",
                str(exc),
                recoverable=False,
            )
            await websocket.close(code=1008)
            return

        try:
            session = runtime.open_session(
                asyncio.get_running_loop(),
                preset=str(config.get("preset") or "balanced"),
                gemma_config=gemma_config,
            )
        except InputSessionCapacityError as exc:
            await _listen_error(
                websocket,
                "listen.session_capacity",
                str(exc),
                recoverable=True,
            )
            await websocket.close(code=1013)
            return
        session.start()
        writer = asyncio.create_task(_write_listen_events(websocket, session.events))
        audio_pump = _ListenAudioPump(session)
        audio_worker = asyncio.create_task(audio_pump.run())
        receiver = asyncio.create_task(
            _read_listen_messages(
                websocket,
                session,
                audio_pump,
            )
        )
        done, _pending = await asyncio.wait(
            {receiver, audio_worker},
            return_when=asyncio.FIRST_COMPLETED,
        )
        failure = next(
            (
                task.exception()
                for task in done
                if not task.cancelled() and task.exception() is not None
            ),
            None,
        )
        if isinstance(failure, _ListenAudioBackpressureError):
            await _listen_error(
                websocket,
                "listen.audio_backpressure",
                str(failure),
                recoverable=True,
            )
            await websocket.close(code=1013)
            return
        if isinstance(failure, ValueError):
            await _listen_error(
                websocket,
                "listen.invalid_audio",
                str(failure),
                recoverable=False,
            )
            await websocket.close(code=1003)
            return
        if failure is not None:
            raise failure
    except RuntimeError:
        return
    finally:
        for task in (receiver, audio_worker):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(
            *[task for task in (receiver, audio_worker) if task is not None],
            return_exceptions=True,
        )
        if audio_pump is not None:
            audio_pump.clear()
        if session is not None:
            await session.close()
        if writer is not None:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)


async def _read_listen_messages(
    websocket: WebSocket,
    session: Any,
    audio_pump: _ListenAudioPump,
) -> None:
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return
        pcm = message.get("bytes")
        if pcm is not None:
            audio_pump.submit(pcm)
            continue

        text = message.get("text")
        if text is None:
            await _listen_error(
                websocket,
                "listen.invalid_frame",
                "listen messages must be binary PCM16LE or JSON controls",
                recoverable=False,
            )
            await websocket.close(code=1003)
            return
        try:
            payload = json.loads(text)
            await session.handle_control(payload)
        except (json.JSONDecodeError, ValueError) as exc:
            session.report_control_error(str(exc))


async def _write_listen_events(
    websocket: WebSocket,
    events: asyncio.Queue[dict[str, Any]],
) -> None:
    while True:
        event = await events.get()
        await websocket.send_json(event)


def _validate_listen_config(config: Any) -> GemmaSessionConfig:
    if not isinstance(config, dict) or config.get("type") != "session.config":
        raise ValueError("the first message must be a session.config object")
    allowed_top_level = {"type", "audio", "session_id", "preset", "gemma"}
    extra_top_level = set(config) - allowed_top_level
    if extra_top_level:
        raise ValueError(
            "unsupported session.config field: " + sorted(extra_top_level)[0]
        )
    audio = config.get("audio")
    if not isinstance(audio, dict):
        raise ValueError("session.config audio must be an object")
    allowed_audio = {"format", "sample_rate", "channels"}
    extra_audio = set(audio) - allowed_audio
    if extra_audio:
        raise ValueError("unsupported audio field: " + sorted(extra_audio)[0])
    if audio.get("format") != "pcm_s16le":
        raise ValueError("audio format must be pcm_s16le")
    if audio.get("sample_rate") != SAMPLE_RATE:
        raise ValueError(f"audio sample_rate must be {SAMPLE_RATE}")
    if audio.get("channels") != CHANNELS:
        raise ValueError(f"audio channels must be {CHANNELS}")
    if config.get("preset", "balanced") not in {
        "responsive",
        "balanced",
        "patient",
    }:
        raise ValueError("preset must be responsive, balanced, or patient")
    return validate_gemma_session_config(config.get("gemma"))


def _gemma_runtime_metadata(settings: Settings) -> dict[str, Any]:
    enabled = settings.gemma_runtime_mode != GEMMA_RUNTIME_DISABLED
    return {
        "runtime_mode": settings.gemma_runtime_mode,
        "required": enabled,
        "enabled": enabled,
        "authoritative": False,
        "transcript_authoritative": bool(
            enabled and settings.gemma_transcription_enabled
        ),
        "role": "performed_utterance_perception",
    }


def _readiness_state(
    settings: Settings,
    *,
    qwen_ready: bool,
    gemma_ready: bool,
    model_snapshot_present: bool,
    gemma_snapshot_present: bool | None,
    required_input_ready: bool,
    input_degraded: bool,
    transcript_primary_ready: bool = True,
    transcript_primary_enabled: bool = True,
) -> tuple[bool, bool]:
    gemma_enabled = settings.gemma_runtime_mode != GEMMA_RUNTIME_DISABLED
    recognizer_ready = bool(
        (gemma_enabled and settings.gemma_transcription_enabled and gemma_ready)
        or (transcript_primary_enabled and transcript_primary_ready)
    )
    gemma_snapshot_ready = bool(gemma_snapshot_present)
    ready = bool(
        qwen_ready
        and model_snapshot_present
        and required_input_ready
        and recognizer_ready
        and (
            gemma_snapshot_ready
            if settings.gemma_runtime_mode == GEMMA_RUNTIME_MANAGED_LOCAL
            else True
        )
    )
    degraded = bool(ready and (input_degraded or (gemma_enabled and not gemma_ready)))
    return ready, degraded


async def _probe_qwen_liveness(
    client: httpx.AsyncClient,
    settings: Settings,
) -> dict[str, Any]:
    try:
        response = await client.get(f"{settings.vllm_http_url}/health", timeout=1.0)
        return {
            "status": "reachable" if response.status_code == 200 else "unhealthy",
            "http_status": response.status_code,
        }
    except httpx.HTTPError as exc:
        return {
            "status": "unreachable",
            "error": type(exc).__name__,
        }


async def _probe_gemma_liveness(
    client: httpx.AsyncClient,
    settings: Settings,
) -> dict[str, Any]:
    if settings.gemma_runtime_mode == GEMMA_RUNTIME_DISABLED:
        return {
            "status": "disabled",
            "disabled": True,
            "model": settings.gemma_model_id,
            "revision": settings.gemma_model_revision,
            "quantization": GEMMA_QUANTIZATION,
            "detail": "Gemma 4 12B performed-utterance perception is disabled",
        }
    try:
        response = await client.get(
            f"{settings.gemma_http_url}/health",
            timeout=1.0,
        )
        return {
            "status": "reachable" if response.status_code == 200 else "unhealthy",
            "http_status": response.status_code,
            "model": settings.gemma_model_id,
            "revision": settings.gemma_model_revision,
            "quantization": GEMMA_QUANTIZATION,
        }
    except httpx.HTTPError as exc:
        return {
            "status": "unreachable",
            "error": type(exc).__name__,
            "model": settings.gemma_model_id,
            "revision": settings.gemma_model_revision,
            "quantization": GEMMA_QUANTIZATION,
        }


async def _probe_transcript_liveness(
    transcriber: RemoteFasterWhisperTranscriber | None,
    settings: Settings,
) -> dict[str, Any]:
    if not settings.faster_whisper_enabled:
        return {
            "status": "disabled",
            "disabled": True,
            "enabled": False,
            "authoritative": False,
        }
    if transcriber is None:
        return {
            "status": "unreachable",
            "enabled": True,
            "authoritative": False,
            "detail": "Faster Whisper transcriber is unavailable",
        }
    result = await transcriber.liveness()
    return {
        **result,
        "enabled": True,
        "authoritative": result.get("status") == "reachable",
    }


async def _probe_transcript_readiness(
    transcriber: RemoteFasterWhisperTranscriber | None,
    settings: Settings,
) -> dict[str, Any]:
    if not settings.faster_whisper_enabled:
        return {
            "ready": False,
            "disabled": True,
            "enabled": False,
            "authoritative": False,
            "detail": "Canonical Faster Whisper recognition is disabled",
        }
    if transcriber is None:
        return {
            "ready": False,
            "enabled": True,
            "authoritative": False,
            "detail": "Faster Whisper transcriber is unavailable",
        }
    result = await transcriber.readiness()
    return {
        **result,
        "enabled": True,
        "authoritative": bool(result.get("ready")),
    }


async def _probe_gemma_readiness(
    client: httpx.AsyncClient,
    settings: Settings,
) -> dict[str, Any]:
    if settings.gemma_runtime_mode == GEMMA_RUNTIME_DISABLED:
        return {
            "ready": False,
            "health": False,
            "model": False,
            "disabled": True,
            "id": settings.gemma_model_id,
            "revision": settings.gemma_model_revision,
            "quantization": "Q4_0",
            "detail": "Gemma 4 12B performed-utterance perception is disabled",
        }
    result: dict[str, Any] = {
        "ready": False,
        "health": False,
        "model": False,
        "id": settings.gemma_model_id,
        "revision": settings.gemma_model_revision,
        "quantization": GEMMA_QUANTIZATION,
    }
    timeout = 3.0 if settings.gemma_runtime_mode == GEMMA_RUNTIME_MANAGED_LOCAL else 1.0
    try:
        health, models = await asyncio.gather(
            client.get(f"{settings.gemma_http_url}/health", timeout=timeout),
            client.get(f"{settings.gemma_http_url}/v1/models", timeout=timeout),
        )
        result["health"] = health.status_code == 200
        if models.status_code == 200:
            result["model"] = settings.gemma_model_id in _extract_model_ids(
                models.json()
            )
        result["ready"] = bool(result["health"] and result["model"])
        if not result["ready"]:
            result["detail"] = "health or pinned Gemma registration check failed"
    except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
        result["detail"] = f"Gemma readiness probe failed: {type(exc).__name__}"
    return result


async def _probe_qwen_readiness(
    client: httpx.AsyncClient,
    settings: Settings,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ready": False,
        "health": False,
        "model": False,
        "voice": False,
    }
    try:
        health, models, voices = await asyncio.gather(
            client.get(f"{settings.vllm_http_url}/health", timeout=3.0),
            client.get(f"{settings.vllm_http_url}/v1/models", timeout=3.0),
            client.get(f"{settings.vllm_http_url}/v1/audio/voices", timeout=3.0),
        )
        result["health"] = health.status_code == 200
        if models.status_code == 200:
            result["model"] = settings.model_id in _extract_model_ids(models.json())
        if voices.status_code == 200:
            result["voice"] = settings.voice.casefold() in {
                name.casefold() for name in _extract_voice_names(voices.json())
            }
        result["ready"] = bool(result["health"] and result["model"] and result["voice"])
        if not result["ready"]:
            result["detail"] = "health, pinned model, or Ryan voice check failed"
    except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
        result["detail"] = f"Qwen readiness probe failed: {type(exc).__name__}"
    return result


def _startup_status(
    settings: Settings,
    *,
    readiness: dict[str, Any],
    gemma_readiness: dict[str, Any],
    transcript_readiness: dict[str, Any] | None = None,
    input_statuses: dict[str, dict[str, Any]],
    model_snapshot_present: bool,
    gemma_snapshot_present: bool | None,
    ready: bool,
    degraded: bool = False,
) -> dict[str, Any]:
    transcript_readiness = transcript_readiness or {"ready": True}
    log_path = settings.state_root / "logs" / "qwen-vllm.log"
    elapsed_seconds = 0
    log_tail = ""
    try:
        stat = log_path.stat()
        started_at = (
            settings.started_at_epoch
            if settings.started_at_epoch > 0
            else stat.st_mtime
        )
        elapsed_seconds = max(0, round(time.time() - started_at))
        with log_path.open("rb") as stream:
            stream.seek(max(0, stat.st_size - 256 * 1024))
            log_tail = stream.read().decode("utf-8", errors="replace")
    except OSError:
        pass

    phase = "supervisor_starting"
    label = "Starting WSL voice supervisor"
    detail = "Validating the pinned runtime and local model snapshot."
    active_step = 0

    if log_tail:
        phase = "qwen_process_launched"
        label = "Qwen process launched"
        detail = "The local Qwen3-TTS process is initializing."
        active_step = 1
    if "Initializing a V1 LLM engine" in log_tail:
        phase = "loading_model_weights"
        label = "Loading Qwen model weights"
        detail = "Loading the pinned 1.7B CustomVoice model from WSL ext4."
        active_step = 2
    if (
        "Capturing CUDA graphs" in log_tail
        or "torch.compile took" in log_tail
        or "CUDA Graph warmup" in log_tail
    ):
        phase = "warming_cuda"
        label = "Warming CUDA execution"
        detail = "Compiling kernels and capturing CUDA graphs for low-latency speech."
        active_step = 3
    if readiness.get("health"):
        phase = "validating_qwen"
        label = "Validating Qwen API"
        detail = "Checking the pinned model registration and Ryan voice catalog."
        active_step = 4
    gemma_required = settings.gemma_runtime_mode == GEMMA_RUNTIME_MANAGED_LOCAL
    gemma_enabled = settings.gemma_runtime_mode != GEMMA_RUNTIME_DISABLED
    if readiness.get("model") and readiness.get("voice"):
        if gemma_required:
            phase = "starting_gemma"
            label = "Starting Gemma 4 12B voice perception"
            detail = "Loading the pinned Gemma 4 12B decoder and audio projector."
        elif gemma_enabled:
            phase = "checking_external_gemma"
            label = "Checking external Gemma 4 12B voice perception"
            detail = "Checking the loopback endpoint for transient performed-utterance perception."
        else:
            phase = "starting_listener"
            label = "Starting local listener"
            detail = "Gemma is disabled; checking canonical Faster Whisper recognition."
        active_step = 5
    if gemma_readiness.get("ready") or not gemma_enabled:
        phase = "starting_listener"
        label = "Starting local listener"
        detail = (
            "Checking Silero, Smart Turn, and endpoint speech-perception readiness."
        )
        active_step = 6
    if not model_snapshot_present:
        phase = "model_snapshot_missing"
        label = "Model snapshot missing"
        detail = "The pinned Qwen model snapshot is not present."
        active_step = 2
    elif gemma_required and not gemma_snapshot_present:
        phase = "gemma_snapshot_missing"
        label = "Gemma snapshot missing"
        detail = "The pinned Gemma decoder or multimodal projector is not present."
        active_step = 5
    elif any(
        status.get("required") and status.get("state") != "ready"
        for status in input_statuses.values()
    ):
        phase = "starting_listener"
        label = "Starting local listener"
        detail = "A required local listening component is still loading."
        active_step = 6
    if ready:
        phase = "ready"
        if degraded:
            label = "Local voice ready with reduced capability"
            if (
                settings.gemma_runtime_mode == GEMMA_RUNTIME_EXTERNAL
                and not gemma_readiness.get("ready")
            ):
                detail = (
                    "Qwen and canonical Faster Whisper recognition are ready. "
                    "Gemma 4 12B performed-utterance perception is unavailable."
                )
            else:
                detail = (
                    "Qwen and the required listener are ready; an optional "
                    "component is unavailable."
                )
        else:
            label = "Local voice ready"
            detail = (
                "Qwen, Ryan, canonical Faster Whisper, Gemma 4 12B, "
                "Silero, and Smart Turn are ready."
            )
        active_step = 7

    step_labels = (
        ("supervisor", "WSL supervisor"),
        ("qwen_process", "Qwen process"),
        ("model_weights", "Model weights"),
        ("cuda_warmup", "CUDA warmup"),
        ("qwen_api", "Qwen API + Ryan"),
        (
            "gemma_runtime",
            (
                "Gemma disabled"
                if not gemma_enabled
                else "Gemma 4 12B Q4_0"
                if gemma_required
                else "External Gemma 4 12B perception"
            ),
        ),
        ("listener", "Local listener"),
    )
    steps = []
    for index, (step_id, step_label) in enumerate(step_labels):
        if ready or index < active_step:
            state = "complete"
        elif index == active_step:
            state = "active"
        else:
            state = "pending"
        steps.append({"id": step_id, "label": step_label, "state": state})

    return {
        "phase": phase,
        "label": label,
        "detail": detail,
        "elapsedSeconds": elapsed_seconds,
        "steps": steps,
    }


def _input_statuses_with_primary(
    statuses: dict[str, dict[str, Any]],
    primary: dict[str, Any],
    *,
    readiness: bool,
) -> dict[str, dict[str, Any]]:
    combined = {name: dict(status) for name, status in statuses.items()}
    if primary.get("disabled"):
        combined["faster_whisper_gpu"] = {
            "state": "disabled",
            "detail": "Canonical Faster Whisper recognition is disabled",
            "required": False,
            "enabled": False,
            "authoritative": False,
            "role": "canonical_recognizer",
        }
        return combined
    available = (
        bool(primary.get("ready"))
        if readiness
        else (primary.get("status") == "reachable")
    )
    transcript_runtime = str(primary.get("runtime") or "remote")
    combined["faster_whisper_gpu"] = {
        "state": "ready" if available else "degraded",
        "detail": (
            f"{transcript_runtime.title()} CUDA Faster Whisper is ready"
            if available
            else f"Canonical {transcript_runtime} CUDA Faster Whisper is unavailable"
        ),
        "required": True,
        "authoritative": available,
        "role": "canonical_recognizer",
        "runtime": transcript_runtime,
    }
    return combined


def _extract_model_ids(payload: Any) -> set[str]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return set()
    result: set[str] = set()
    for entry in payload["data"]:
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            result.add(entry["id"])
    return result


def _extract_voice_names(payload: Any) -> set[str]:
    candidates: Any
    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict):
        candidates = payload.get("voices", payload.get("data", []))
    else:
        return set()
    if isinstance(candidates, dict):
        candidates = list(candidates)
    if not isinstance(candidates, list):
        return set()
    names: set[str] = set()
    for entry in candidates:
        if isinstance(entry, str):
            names.add(entry)
        elif isinstance(entry, dict):
            for key in ("name", "id", "voice"):
                value = entry.get(key)
                if isinstance(value, str):
                    names.add(value)
                    break
    return names


def _origin_allowed(websocket: WebSocket, settings: Settings) -> bool:
    origin = websocket.headers.get("origin")
    return origin is None or origin.rstrip("/") in settings.allowed_origins


def _http_origin_allowed(request: Request, settings: Settings) -> bool:
    origin = request.headers.get("origin")
    return origin is None or origin.rstrip("/") in settings.allowed_origins


async def _listen_error(
    websocket: WebSocket,
    code: str,
    message: str,
    *,
    recoverable: bool,
) -> None:
    with suppress(RuntimeError):
        await websocket.send_json(
            {
                "type": "error",
                "code": code,
                "message": message,
                "recoverable": recoverable,
            }
        )
