#!/usr/bin/env python3
"""Loopback-only, RAM-only Faster Whisper service for Maya's LAN GPU host."""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import importlib.metadata
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from remote_faster_whisper_common import (
    CHANNELS,
    COMPUTE_TYPE,
    DEVICE,
    LISTEN_HOST,
    LISTEN_PORT,
    MAX_AUDIO_SECONDS,
    MAX_JOBS,
    MAX_PCM_BYTES,
    MODEL_ID,
    MODEL_REVISION,
    PACKAGE_PINS,
    RUN_TOKEN_ENV,
    SAMPLE_RATE,
    IntegrityError,
    RuntimePaths,
    normalize_state_root,
    runtime_paths,
    valid_run_token,
    verify_manifest,
)
from starlette.middleware.trustedhost import TrustedHostMiddleware

SERVICE_NAME = "maya-public-remote-faster-whisper"
HEALTH_SCHEMA = "maya.remote-faster-whisper.health.v1"
READY_SCHEMA = "maya.remote-faster-whisper.ready.v1"
TRANSCRIPTION_SCHEMA = "maya.remote-faster-whisper.transcription.v1"
ERROR_SCHEMA = "maya.remote-faster-whisper.error.v1"
CONTEXT_HEADER = "x-maya-context"
REQUEST_ID_HEADER = "x-maya-request-id"
MAX_REQUEST_ID_CHARS = 128
MAX_CONTEXT_HEADER_CHARS = 12_000
MAX_CONTEXT_BYTES = 8_192
MAX_INITIAL_PROMPT_CHARS = 1_000
MAX_HOTWORDS = 32
MAX_HOTWORD_CHARS = 64
MAX_HOTWORDS_TOTAL_CHARS = 512


class ServiceConfigurationError(RuntimeError):
    pass


class RequestCancelled(RuntimeError):
    pass


class ApiError(RuntimeError):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ServiceSettings:
    paths: RuntimePaths
    host: str = LISTEN_HOST
    port: int = LISTEN_PORT

    @classmethod
    def from_env(cls) -> ServiceSettings:
        host = os.getenv("MAYA_PUBLIC_REMOTE_FASTER_WHISPER_HOST", LISTEN_HOST)
        if host != LISTEN_HOST:
            raise ServiceConfigurationError(
                f"MAYA_PUBLIC_REMOTE_FASTER_WHISPER_HOST must remain {LISTEN_HOST}"
            )
        try:
            port = int(os.getenv("MAYA_PUBLIC_REMOTE_FASTER_WHISPER_PORT", str(LISTEN_PORT)))
        except ValueError as exc:
            raise ServiceConfigurationError(
                "MAYA_PUBLIC_REMOTE_FASTER_WHISPER_PORT must be an integer"
            ) from exc
        if port != LISTEN_PORT:
            raise ServiceConfigurationError(
                f"MAYA_PUBLIC_REMOTE_FASTER_WHISPER_PORT must remain {LISTEN_PORT}"
            )
        token = os.getenv(RUN_TOKEN_ENV, "")
        if not valid_run_token(token):
            raise ServiceConfigurationError(f"{RUN_TOKEN_ENV} is missing or invalid")
        state_root = normalize_state_root(
            os.getenv(
                "MAYA_PUBLIC_REMOTE_FASTER_WHISPER_STATE_ROOT",
                str(Path.home() / ".local" / "share" / "maya-public-remote-faster-whisper"),
            )
        )
        return cls(paths=runtime_paths(state_root), host=host, port=port)


@dataclass(frozen=True, slots=True)
class TranscriptionContext:
    initial_prompt: str | None = None
    hotwords: tuple[str, ...] = ()


@dataclass(slots=True)
class _Job:
    request_id: str
    cancel: threading.Event
    created_monotonic: float
    phase: str = "queued"


def _printable_text(value: str) -> bool:
    return all(character.isprintable() for character in value)


def decode_context_header(value: str | None) -> TranscriptionContext:
    if value is None or not value.strip():
        return TranscriptionContext()
    encoded = value.strip()
    if (
        len(encoded) > MAX_CONTEXT_HEADER_CHARS
        or not encoded.isascii()
        or re.fullmatch(r"[A-Za-z0-9_-]+", encoded) is None
    ):
        raise ApiError(
            400,
            "invalid_context",
            "X-Maya-Context must be bounded, unpadded base64url text",
        )
    padding = "=" * (-len(encoded) % 4)
    try:
        decoded = base64.b64decode(
            encoded + padding,
            altchars=b"-_",
            validate=True,
        )
    except (ValueError, binascii.Error) as exc:
        raise ApiError(
            400,
            "invalid_context",
            "X-Maya-Context must be unpadded base64url JSON",
        ) from exc
    if len(decoded) > MAX_CONTEXT_BYTES:
        raise ApiError(400, "invalid_context", "decoded transcription context is too large")
    try:
        payload = json.loads(decoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApiError(
            400,
            "invalid_context",
            "X-Maya-Context must contain UTF-8 JSON",
        ) from exc
    if not isinstance(payload, dict) or not set(payload) <= {
        "initialPrompt",
        "hotwords",
    }:
        raise ApiError(
            400,
            "invalid_context",
            "transcription context accepts only initialPrompt and hotwords",
        )

    raw_prompt = payload.get("initialPrompt")
    if raw_prompt is None:
        prompt = None
    elif isinstance(raw_prompt, str):
        prompt = raw_prompt.strip()
        if (
            not prompt
            or len(prompt) > MAX_INITIAL_PROMPT_CHARS
            or not _printable_text(prompt)
        ):
            raise ApiError(
                400,
                "invalid_context",
                "initialPrompt must contain 1 to 1000 printable characters",
            )
    else:
        raise ApiError(400, "invalid_context", "initialPrompt must be a string or null")

    raw_hotwords = payload.get("hotwords", [])
    if not isinstance(raw_hotwords, list) or len(raw_hotwords) > MAX_HOTWORDS:
        raise ApiError(
            400,
            "invalid_context",
            f"hotwords must be an array of at most {MAX_HOTWORDS} strings",
        )
    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_hotwords:
        if not isinstance(item, str):
            raise ApiError(400, "invalid_context", "every hotword must be a string")
        hotword = item.strip()
        if (
            not hotword
            or len(hotword) > MAX_HOTWORD_CHARS
            or not _printable_text(hotword)
        ):
            raise ApiError(
                400,
                "invalid_context",
                "each hotword must contain 1 to 64 printable characters",
            )
        key = hotword.casefold()
        if key not in seen:
            seen.add(key)
            normalized.append(hotword)
    if sum(len(item) for item in normalized) > MAX_HOTWORDS_TOTAL_CHARS:
        raise ApiError(
            400,
            "invalid_context",
            "hotwords may contain at most 512 characters in total",
        )
    return TranscriptionContext(prompt, tuple(normalized))


def validate_request_id(value: str | None) -> str:
    request_id = str(value or "").strip()
    if (
        not request_id
        or len(request_id) > MAX_REQUEST_ID_CHARS
        or not _printable_text(request_id)
    ):
        raise ApiError(
            400,
            "invalid_request_id",
            "X-Maya-Request-Id must contain 1 to 128 printable characters",
        )
    return request_id


def validate_audio_headers(request: Request) -> None:
    expected = {
        "x-maya-audio-format": "pcm_s16le",
        "x-maya-sample-rate": str(SAMPLE_RATE),
        "x-maya-channels": str(CHANNELS),
    }
    for name, value in expected.items():
        if request.headers.get(name) != value:
            raise ApiError(415, "invalid_audio_format", f"{name} must be {value}")
    content_type = request.headers.get("content-type", "").partition(";")[0].strip()
    if content_type != "application/octet-stream":
        raise ApiError(
            415,
            "invalid_content_type",
            "Content-Type must be application/octet-stream",
        )
    if request.headers.get("content-encoding"):
        raise ApiError(415, "content_encoding_unsupported", "Content-Encoding is not supported")
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            size = int(content_length)
        except ValueError as exc:
            raise ApiError(400, "invalid_content_length", "Content-Length is invalid") from exc
        if size <= 0:
            raise ApiError(400, "empty_audio", "PCM body must not be empty")
        if size > MAX_PCM_BYTES:
            raise ApiError(413, "audio_too_large", "PCM body exceeds the 240-second limit")


async def read_bounded_pcm(
    request: Request,
    *,
    cancel: threading.Event | None = None,
) -> bytearray:
    pcm = bytearray()
    try:
        async for chunk in request.stream():
            if cancel is not None and cancel.is_set():
                raise RequestCancelled
            if len(chunk) > MAX_PCM_BYTES - len(pcm):
                raise ApiError(
                    413,
                    "audio_too_large",
                    "PCM body exceeds the 240-second limit",
                )
            pcm.extend(chunk)
        if not pcm:
            raise ApiError(400, "empty_audio", "PCM body must not be empty")
        if len(pcm) % 2:
            raise ApiError(
                400,
                "invalid_pcm_length",
                "PCM16LE body must contain complete two-byte samples",
            )
        return pcm
    except BaseException:
        if pcm:
            np.frombuffer(pcm, dtype=np.uint8).fill(0)
            pcm.clear()
        raise


def _installed_package_versions() -> dict[str, str]:
    installed: dict[str, str] = {}
    for name, expected in PACKAGE_PINS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise IntegrityError(f"required package is missing: {name}") from exc
        if actual != expected:
            raise IntegrityError(
                f"{name} must remain pinned at {expected}, found {actual}"
            )
        installed[name] = actual
    return installed


class FasterWhisperRuntime:
    """One warm GPU model with one active inference and one bounded waiter."""

    def __init__(
        self,
        settings: ServiceSettings,
        *,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.settings = settings
        self._model_factory = model_factory
        self._model: Any | None = None
        self._package_versions: dict[str, str] = {}
        self._inference_lock = asyncio.Lock()
        self._jobs_lock = asyncio.Lock()
        self._jobs: dict[str, _Job] = {}
        self.ready = False

    @property
    def model_metadata(self) -> dict[str, Any]:
        return {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "device": DEVICE,
            "computeType": COMPUTE_TYPE,
        }

    @property
    def package_versions(self) -> dict[str, str]:
        return dict(self._package_versions)

    def load(self) -> None:
        verify_manifest(self.settings.paths)
        self._package_versions = _installed_package_versions()
        factory = self._model_factory
        if factory is None:
            from faster_whisper import WhisperModel

            factory = WhisperModel
        self._model = factory(
            str(self.settings.paths.model_path),
            device=DEVICE,
            device_index=0,
            compute_type=COMPUTE_TYPE,
            cpu_threads=8,
            num_workers=1,
            local_files_only=True,
        )
        warmup = np.zeros(SAMPLE_RATE, dtype=np.float32)
        try:
            segments, _info = self._model.transcribe(
                warmup,
                language="en",
                task="transcribe",
                beam_size=5,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt=None,
                hotwords=None,
                vad_filter=False,
                word_timestamps=False,
            )
            list(segments)
        finally:
            warmup.fill(0)
        self.ready = True

    async def register(self, request_id: str) -> _Job:
        async with self._jobs_lock:
            if request_id in self._jobs:
                raise ApiError(
                    409,
                    "duplicate_request",
                    "a transcription with this request ID is already active",
                )
            if len(self._jobs) >= MAX_JOBS:
                raise ApiError(
                    429,
                    "transcription_capacity",
                    "the GPU transcriber already has one active and one pending request",
                )
            job = _Job(
                request_id=request_id,
                cancel=threading.Event(),
                created_monotonic=time.perf_counter(),
            )
            self._jobs[request_id] = job
            return job

    async def unregister(self, job: _Job) -> None:
        async with self._jobs_lock:
            if self._jobs.get(job.request_id) is job:
                self._jobs.pop(job.request_id, None)

    async def cancel(self, request_id: str) -> bool:
        async with self._jobs_lock:
            job = self._jobs.get(request_id)
            if job is None:
                return False
            job.cancel.set()
            return True

    async def transcribe(
        self,
        *,
        job: _Job,
        pcm: bytearray,
        context: TranscriptionContext,
        request: Request,
    ) -> dict[str, Any]:
        acquired = False
        queue_started = time.perf_counter()
        try:
            while not acquired:
                if job.cancel.is_set() or await request.is_disconnected():
                    job.cancel.set()
                    raise RequestCancelled
                try:
                    await asyncio.wait_for(self._inference_lock.acquire(), timeout=0.05)
                    acquired = True
                except TimeoutError:
                    continue
            if job.cancel.is_set() or await request.is_disconnected():
                job.cancel.set()
                raise RequestCancelled
            queue_completed = time.perf_counter()
            job.phase = "running"
            worker = asyncio.create_task(
                asyncio.to_thread(
                    self._transcribe_sync,
                    pcm,
                    context,
                    job.cancel,
                )
            )
            disconnect_watcher = asyncio.create_task(
                self._watch_disconnect(request, job.cancel)
            )
            try:
                result = await asyncio.shield(worker)
            except asyncio.CancelledError:
                job.cancel.set()
                with suppress(Exception):
                    await worker
                raise
            finally:
                disconnect_watcher.cancel()
                await asyncio.gather(disconnect_watcher, return_exceptions=True)
            if job.cancel.is_set():
                raise RequestCancelled
            completed = time.perf_counter()
            return {
                **result,
                "timing": {
                    "queueMs": (queue_completed - queue_started) * 1_000,
                    "inferenceMs": (completed - queue_completed) * 1_000,
                    "totalMs": (completed - job.created_monotonic) * 1_000,
                },
            }
        finally:
            job.phase = "complete"
            if acquired:
                self._inference_lock.release()

    async def _watch_disconnect(
        self,
        request: Request,
        cancel: threading.Event,
    ) -> None:
        while not cancel.is_set():
            if await request.is_disconnected():
                cancel.set()
                return
            await asyncio.sleep(0.05)

    def _transcribe_sync(
        self,
        pcm: bytearray,
        context: TranscriptionContext,
        cancel: threading.Event,
    ) -> dict[str, Any]:
        if cancel.is_set():
            raise RequestCancelled
        model = self._model
        if model is None or not self.ready:
            raise RuntimeError("Faster Whisper runtime is not ready")
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        samples /= 32768.0
        try:
            segments, info = model.transcribe(
                samples,
                language="en",
                task="transcribe",
                beam_size=5,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt=context.initial_prompt,
                hotwords=" ".join(context.hotwords) or None,
                vad_filter=False,
                word_timestamps=False,
            )
            parts: list[str] = []
            segment_count = 0
            for segment in segments:
                if cancel.is_set():
                    raise RequestCancelled
                text = str(getattr(segment, "text", "") or "").strip()
                if text:
                    parts.append(text)
                segment_count += 1
            if cancel.is_set():
                raise RequestCancelled
            language_probability = float(
                getattr(info, "language_probability", 0.0) or 0.0
            )
            if not math.isfinite(language_probability):
                language_probability = 0.0
            return {
                "text": " ".join(parts).strip(),
                "language": str(getattr(info, "language", "en") or "en"),
                "languageProbability": max(0.0, min(1.0, language_probability)),
                "segments": segment_count,
            }
        finally:
            samples.fill(0)


def create_app(
    settings: ServiceSettings,
    *,
    model_factory: Callable[..., Any] | None = None,
) -> FastAPI:
    runtime = FasterWhisperRuntime(settings, model_factory=model_factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await asyncio.to_thread(runtime.load)
        app.state.runtime = runtime
        try:
            yield
        finally:
            runtime.ready = False

    app = FastAPI(
        title="Maya remote Faster Whisper",
        version="1",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.runtime = runtime
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost"],
    )

    @app.exception_handler(ApiError)
    async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.message)

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse(
            {
                "schema": HEALTH_SCHEMA,
                "status": "alive",
                "service": SERVICE_NAME,
            }
        )

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        ready = runtime.ready
        return JSONResponse(
            {
                "schema": READY_SCHEMA,
                "status": "ready" if ready else "not_ready",
                "service": SERVICE_NAME,
                "model": runtime.model_metadata,
                "runtime": {
                    "fasterWhisper": runtime.package_versions.get("faster-whisper"),
                    "ctranslate2": runtime.package_versions.get("ctranslate2"),
                },
                "limits": {
                    "sampleRate": SAMPLE_RATE,
                    "channels": CHANNELS,
                    "format": "pcm_s16le",
                    "maxAudioSeconds": MAX_AUDIO_SECONDS,
                    "maxPcmBytes": MAX_PCM_BYTES,
                    "maxJobs": MAX_JOBS,
                },
            },
            status_code=200 if ready else 503,
        )

    @app.post("/v1/transcriptions")
    async def transcriptions(request: Request) -> JSONResponse:
        if not runtime.ready:
            raise ApiError(503, "runtime_not_ready", "Faster Whisper is not ready")
        request_id = validate_request_id(request.headers.get(REQUEST_ID_HEADER))
        validate_audio_headers(request)
        context = decode_context_header(request.headers.get(CONTEXT_HEADER))
        job = await runtime.register(request_id)
        pcm = bytearray()
        try:
            pcm = await read_bounded_pcm(request, cancel=job.cancel)
            result = await runtime.transcribe(
                job=job,
                pcm=pcm,
                context=context,
                request=request,
            )
            if not result["text"]:
                raise ApiError(
                    422,
                    "empty_transcription",
                    "Faster Whisper returned no usable text",
                )
            return JSONResponse(
                {
                    "schema": TRANSCRIPTION_SCHEMA,
                    "requestId": request_id,
                    "text": result["text"],
                    "language": result["language"],
                    "languageProbability": result["languageProbability"],
                    "segments": result["segments"],
                    "model": runtime.model_metadata,
                    "audio": {
                        "format": "pcm_s16le",
                        "sampleRate": SAMPLE_RATE,
                        "channels": CHANNELS,
                        "frames": len(pcm) // 2,
                    },
                    "timing": result["timing"],
                }
            )
        except RequestCancelled:
            raise ApiError(
                409,
                "transcription_cancelled",
                "the transcription request was cancelled",
            ) from None
        finally:
            await runtime.unregister(job)
            if pcm:
                np.frombuffer(pcm, dtype=np.uint8).fill(0)
                pcm.clear()

    @app.post("/v1/transcriptions/{request_id}/cancel")
    async def cancel_transcription(request_id: str) -> JSONResponse:
        validated = validate_request_id(request_id)
        if not await runtime.cancel(validated):
            raise ApiError(
                404,
                "transcription_not_found",
                "no active transcription has this request ID",
            )
        return JSONResponse(
            {
                "schema": TRANSCRIPTION_SCHEMA,
                "status": "cancel_requested",
                "requestId": validated,
            },
            status_code=202,
        )

    return app


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        {
            "schema": ERROR_SCHEMA,
            "error": {
                "code": code,
                "message": message,
            },
        },
        status_code=status_code,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify pins and manifest without loading the GPU model",
    )
    args = parser.parse_args()
    settings = ServiceSettings.from_env()
    if args.check:
        verify_manifest(settings.paths)
        _installed_package_versions()
        return 0

    import uvicorn

    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        access_log=False,
        proxy_headers=False,
        server_header=False,
        date_header=False,
        timeout_keep_alive=5,
        workers=1,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
