from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import numpy as np


class RefinementCancelled(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class RefinementCandidate:
    text: str
    language: str
    language_probability: float


class PrimaryTranscriptionError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class PrimaryTranscript:
    text: str
    language: str
    language_probability: float
    model_id: str
    model_revision: str
    device: str
    compute_type: str
    queue_ms: float
    inference_ms: float
    total_ms: float


class RemoteFasterWhisperTranscriber:
    """Pinned loopback client for the LAN-hosted CUDA transcription service."""

    response_schema = "maya.remote-faster-whisper.transcription.v1"
    audio_format = "pcm_s16le"
    sample_rate = 16_000
    channels = 1
    max_pcm_bytes = 7_680_000

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        model_id: str,
        model_revision: str,
        compute_type: str,
        timeout_seconds: float,
    ) -> None:
        self._client = client
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.model_revision = model_revision
        self.compute_type = compute_type
        self.device = "cuda"
        self.timeout_seconds = max(0.25, min(30.0, float(timeout_seconds)))

    async def transcribe(
        self,
        pcm: bytes | bytearray,
        *,
        request_id: str,
        initial_prompt: str | None = None,
        hotwords: tuple[str, ...] = (),
    ) -> PrimaryTranscript:
        if not request_id or len(request_id) > 128 or not request_id.isprintable():
            raise ValueError(
                "request_id must be a non-empty printable string of at most 128 characters"
            )
        if not pcm or len(pcm) % 2:
            raise ValueError("primary transcript PCM must contain int16 samples")
        if len(pcm) > self.max_pcm_bytes:
            raise ValueError("primary transcript PCM exceeds the 240 second limit")

        context = {
            "initialPrompt": initial_prompt,
            "hotwords": list(hotwords),
        }
        encoded_context = base64.urlsafe_b64encode(
            json.dumps(
                context,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).rstrip(b"=")
        headers = {
            "content-type": "application/octet-stream",
            "x-maya-request-id": request_id,
            "x-maya-audio-format": self.audio_format,
            "x-maya-sample-rate": str(self.sample_rate),
            "x-maya-channels": str(self.channels),
            "x-maya-context": encoded_context.decode("ascii"),
        }
        timeout = httpx.Timeout(
            self.timeout_seconds,
            connect=min(1.0, self.timeout_seconds),
        )
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/transcriptions",
                headers=headers,
                content=bytes(pcm),
                timeout=timeout,
            )
        except asyncio.CancelledError:
            with suppress(Exception):
                await asyncio.wait_for(
                    asyncio.shield(self.cancel(request_id)),
                    timeout=0.1,
                )
            raise
        except httpx.TimeoutException as exc:
            raise PrimaryTranscriptionError(
                "primary_timeout",
                "The primary transcript service timed out.",
            ) from exc
        except httpx.HTTPError as exc:
            raise PrimaryTranscriptionError(
                "primary_unavailable",
                "The primary transcript service was unavailable.",
            ) from exc
        if response.status_code == 429:
            raise PrimaryTranscriptionError(
                "primary_capacity",
                "The primary transcript service was at capacity.",
            )
        if response.status_code >= 400:
            raise PrimaryTranscriptionError(
                "primary_http_error",
                f"The primary transcript service returned HTTP {response.status_code}.",
            )
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise PrimaryTranscriptionError(
                "primary_invalid_response",
                "The primary transcript service returned invalid JSON.",
            ) from exc
        return self._validated_transcript(
            payload,
            request_id=request_id,
            expected_frames=len(pcm) // 2,
        )

    async def cancel(self, request_id: str) -> bool:
        if not request_id or len(request_id) > 128 or not request_id.isprintable():
            raise ValueError(
                "request_id must be a non-empty printable string of at most 128 characters"
            )
        try:
            response = await self._client.post(
                (
                    f"{self.base_url}/v1/transcriptions/{quote(request_id, safe='')}/cancel"
                ),
                timeout=httpx.Timeout(0.5, connect=0.25),
            )
        except httpx.HTTPError:
            return False
        return response.status_code == 202

    async def liveness(self) -> dict[str, Any]:
        try:
            response = await self._client.get(
                f"{self.base_url}/healthz",
                timeout=httpx.Timeout(1.0, connect=0.5),
            )
            return {
                "status": ("reachable" if response.status_code == 200 else "unhealthy"),
                "http_status": response.status_code,
                "runtime": "remote",
            }
        except httpx.HTTPError as exc:
            return {
                "status": "unreachable",
                "error": type(exc).__name__,
                "runtime": "remote",
            }

    async def readiness(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ready": False,
            "id": self.model_id,
            "revision": self.model_revision,
            "device": self.device,
            "computeType": self.compute_type,
            "runtime": "remote",
        }
        try:
            response = await self._client.get(
                f"{self.base_url}/readyz",
                timeout=httpx.Timeout(1.5, connect=0.5),
            )
            if response.status_code != 200:
                result["detail"] = (
                    f"Remote Faster Whisper readiness returned HTTP {response.status_code}"
                )
                return result
            payload = response.json()
            model = _remote_model_metadata(payload)
            result["ready"] = bool(
                isinstance(payload, dict)
                and payload.get("status") in {None, "ready"}
                and model.get("id") == self.model_id
                and model.get("revision") == self.model_revision
                and model.get("device") == self.device
                and model.get("computeType") == self.compute_type
            )
            if not result["ready"]:
                result["detail"] = (
                    "Remote Faster Whisper model registration does not match the pinned endpoint"
                )
        except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
            result["detail"] = (
                f"Remote Faster Whisper readiness failed: {type(exc).__name__}"
            )
        return result

    def _validated_transcript(
        self,
        payload: Any,
        *,
        request_id: str,
        expected_frames: int,
    ) -> PrimaryTranscript:
        if not isinstance(payload, dict):
            raise PrimaryTranscriptionError(
                "primary_invalid_response",
                "The primary transcript response must be an object.",
            )
        if payload.get("schema") != self.response_schema:
            raise PrimaryTranscriptionError(
                "primary_invalid_response",
                "The primary transcript response schema is not supported.",
            )
        if payload.get("requestId") != request_id:
            raise PrimaryTranscriptionError(
                "primary_invalid_response",
                "The primary transcript response request ID did not match.",
            )
        text = str(payload.get("text") or "").strip()
        if not text:
            raise PrimaryTranscriptionError(
                "primary_empty",
                "The primary transcript service returned no usable text.",
            )
        model = _remote_model_metadata(payload)
        expected_model = {
            "id": self.model_id,
            "revision": self.model_revision,
            "device": self.device,
            "computeType": self.compute_type,
        }
        if any(model.get(key) != value for key, value in expected_model.items()):
            raise PrimaryTranscriptionError(
                "primary_model_mismatch",
                "The primary transcript model did not match the configured pin.",
            )
        audio = payload.get("audio")
        if not isinstance(audio, dict) or (
            audio.get("format") != self.audio_format
            or audio.get("sampleRate") != self.sample_rate
            or audio.get("channels") != self.channels
            or audio.get("frames") != expected_frames
        ):
            raise PrimaryTranscriptionError(
                "primary_invalid_response",
                "The primary transcript response audio receipt did not match.",
            )
        timing = payload.get("timing")
        if not isinstance(timing, dict):
            raise PrimaryTranscriptionError(
                "primary_invalid_response",
                "The primary transcript response timing receipt is missing.",
            )
        try:
            queue_ms = _nonnegative_number(timing.get("queueMs"))
            inference_ms = _nonnegative_number(timing.get("inferenceMs"))
            total_ms = _nonnegative_number(timing.get("totalMs"))
            language_probability = float(payload.get("languageProbability") or 0.0)
        except (TypeError, ValueError) as exc:
            raise PrimaryTranscriptionError(
                "primary_invalid_response",
                "The primary transcript response contains invalid metrics.",
            ) from exc
        if not 0.0 <= language_probability <= 1.0:
            raise PrimaryTranscriptionError(
                "primary_invalid_response",
                "The primary transcript language probability is out of range.",
            )
        return PrimaryTranscript(
            text=text,
            language=str(payload.get("language") or "en"),
            language_probability=language_probability,
            model_id=str(model["id"]),
            model_revision=str(model["revision"]),
            device=str(model["device"]),
            compute_type=str(model["computeType"]),
            queue_ms=queue_ms,
            inference_ms=inference_ms,
            total_ms=total_ms,
        )


class EmbeddedFasterWhisperTranscriber:
    """CUDA Faster Whisper running beside Qwen on the local voice host."""

    max_pcm_bytes = 7_680_000

    def __init__(
        self,
        *,
        model_path: Path,
        model_id: str,
        model_revision: str,
        compute_type: str,
        timeout_seconds: float,
    ) -> None:
        self.model_path = model_path
        self.model_id = model_id
        self.model_revision = model_revision
        self.compute_type = compute_type
        self.device = "cuda"
        self.timeout_seconds = max(0.25, min(30.0, float(timeout_seconds)))
        self._model: Any | None = None
        self._inference_lock = asyncio.Lock()
        self._cancelled: set[str] = set()

    def load(self) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            str(self.model_path),
            device="cuda",
            device_index=0,
            compute_type=self.compute_type,
            cpu_threads=8,
            num_workers=1,
            local_files_only=True,
        )

    async def transcribe(
        self,
        pcm: bytes | bytearray,
        *,
        request_id: str,
        initial_prompt: str | None = None,
        hotwords: tuple[str, ...] = (),
    ) -> PrimaryTranscript:
        if self._model is None:
            raise PrimaryTranscriptionError(
                "primary_unavailable",
                "Embedded Faster Whisper is not loaded.",
            )
        if not pcm or len(pcm) % 2 or len(pcm) > self.max_pcm_bytes:
            raise ValueError("primary transcript PCM is invalid")
        queued = time.perf_counter()
        async with self._inference_lock:
            queue_ms = (time.perf_counter() - queued) * 1000
            if request_id in self._cancelled:
                self._cancelled.discard(request_id)
                raise PrimaryTranscriptionError("primary_cancelled", "Cancelled")
            started = time.perf_counter()
            samples = np.frombuffer(bytes(pcm), dtype="<i2").astype(np.float32)
            samples /= 32768.0

            def run() -> tuple[str, str, float]:
                assert self._model is not None
                segments, info = self._model.transcribe(
                    samples,
                    language="en",
                    task="transcribe",
                    beam_size=5,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    initial_prompt=initial_prompt,
                    hotwords=(", ".join(hotwords) if hotwords else None),
                    vad_filter=False,
                    word_timestamps=False,
                )
                return (
                    " ".join(segment.text.strip() for segment in segments).strip(),
                    str(getattr(info, "language", "en") or "en"),
                    float(getattr(info, "language_probability", 0.0) or 0.0),
                )

            try:
                text, language, probability = await asyncio.to_thread(run)
            finally:
                samples.fill(0)
            if request_id in self._cancelled:
                self._cancelled.discard(request_id)
                raise PrimaryTranscriptionError("primary_cancelled", "Cancelled")
            if not text:
                raise PrimaryTranscriptionError("primary_empty", "No speech detected")
            inference_ms = (time.perf_counter() - started) * 1000
            return PrimaryTranscript(
                text=text,
                language=language,
                language_probability=max(0.0, min(1.0, probability)),
                model_id=self.model_id,
                model_revision=self.model_revision,
                device=self.device,
                compute_type=self.compute_type,
                queue_ms=queue_ms,
                inference_ms=inference_ms,
                total_ms=queue_ms + inference_ms,
            )

    async def cancel(self, request_id: str) -> bool:
        self._cancelled.add(request_id)
        return True

    async def liveness(self) -> dict[str, Any]:
        return {
            "status": "reachable" if self._model is not None else "unavailable",
            "runtime": "embedded",
        }

    async def readiness(self) -> dict[str, Any]:
        return {
            "ready": self._model is not None,
            "id": self.model_id,
            "revision": self.model_revision,
            "device": self.device,
            "computeType": self.compute_type,
            "runtime": "embedded",
        }


class FasterWhisperRefiner:
    """Lazy, serial CPU-int8 post-turn transcription supervisor."""

    def __init__(
        self,
        *,
        model_path: Path,
        model_id: str,
        model_revision: str,
        compute_type: str = "int8",
    ) -> None:
        self.model_path = model_path
        self.model_id = model_id
        self.model_revision = model_revision
        self.compute_type = compute_type
        self.device = "cpu"
        self._model: Any | None = None
        self._model_lock = threading.Lock()
        self._inference_lock = asyncio.Lock()

    async def refine(
        self,
        samples: np.ndarray,
        *,
        cancel: threading.Event,
        initial_prompt: str | None = None,
        hotwords: tuple[str, ...] = (),
    ) -> RefinementCandidate:
        if samples.dtype != np.int16 or samples.ndim != 1:
            raise ValueError("refinement samples must be one-dimensional int16 PCM")
        if cancel.is_set():
            raise RefinementCancelled("transcript refinement was cancelled")
        acquired = False
        try:
            while not acquired:
                if cancel.is_set():
                    raise RefinementCancelled("transcript refinement was cancelled")
                try:
                    await asyncio.wait_for(
                        self._inference_lock.acquire(),
                        timeout=0.05,
                    )
                    acquired = True
                except TimeoutError:
                    continue
            if cancel.is_set():
                raise RefinementCancelled("transcript refinement was cancelled")
            worker = asyncio.create_task(
                asyncio.to_thread(
                    self._refine_sync,
                    samples,
                    cancel,
                    initial_prompt,
                    hotwords,
                )
            )
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancel.set()
                with suppress(Exception):
                    await worker
                raise
        finally:
            if acquired:
                self._inference_lock.release()

    def _refine_sync(
        self,
        samples: np.ndarray,
        cancel: threading.Event,
        initial_prompt: str | None,
        hotwords: tuple[str, ...],
    ) -> RefinementCandidate:
        if cancel.is_set():
            raise RefinementCancelled("transcript refinement was cancelled")
        model = self._get_model()
        audio = samples.astype(np.float32) / 32768.0
        try:
            segments, info = model.transcribe(
                audio,
                language="en",
                task="transcribe",
                beam_size=5,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt=initial_prompt,
                hotwords=" ".join(hotwords) or None,
                vad_filter=False,
                word_timestamps=False,
            )
            parts: list[str] = []
            for segment in segments:
                if cancel.is_set():
                    raise RefinementCancelled("transcript refinement was cancelled")
                text = str(getattr(segment, "text", "") or "").strip()
                if text:
                    parts.append(text)
            if cancel.is_set():
                raise RefinementCancelled("transcript refinement was cancelled")
            return RefinementCandidate(
                text=" ".join(parts).strip(),
                language=str(getattr(info, "language", "en") or "en"),
                language_probability=float(
                    getattr(info, "language_probability", 0.0) or 0.0
                ),
            )
        finally:
            audio.fill(0)

    def _get_model(self) -> Any:
        with self._model_lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                str(self.model_path),
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=8,
                num_workers=1,
                local_files_only=True,
            )
            return self._model


def _remote_model_metadata(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    model = payload.get("model")
    if isinstance(model, dict):
        return model
    runtime = payload.get("transcriber")
    if isinstance(runtime, dict) and isinstance(runtime.get("model"), dict):
        return runtime["model"]
    return {}


def _nonnegative_number(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError("boolean is not a timing number")
    number = float(value)
    if number < 0:
        raise ValueError("timing values must be non-negative")
    return round(number, 3)
