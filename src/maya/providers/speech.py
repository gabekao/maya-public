from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from maya.config import Settings
from maya.delivery import DeliveryPlan


@dataclass(slots=True)
class SpeechProviderStatus:
    name: str
    configured: bool
    retention_mode: str
    role: str


@dataclass(slots=True)
class SynthesizedAudio:
    content: bytes
    media_type: str
    provider: str
    voice_mode: str
    model: str
    sample_rate: int = 24_000


class SpeechSynthesisError(RuntimeError):
    pass


class DisabledSpeechSynthesizer:
    name = "disabled"
    configured = False
    voice_mode = "disabled"
    model = "disabled"

    async def status(self) -> dict[str, Any]:
        return {
            "state": "disabled",
            "provider": self.name,
            "configured": False,
        }

    async def synthesize(
        self,
        text: str,
        voice_profile: dict[str, Any],
        *,
        delivery_plan: DeliveryPlan | dict[str, Any] | None = None,
        response_format: str = "wav",
    ) -> SynthesizedAudio:
        raise SpeechSynthesisError("Local Qwen speech synthesis is disabled")

    async def stream_pcm(
        self,
        text: str,
        *,
        delivery_plan: DeliveryPlan | dict[str, Any] | None = None,
    ) -> AsyncIterator[bytes]:
        raise SpeechSynthesisError("Local Qwen speech synthesis is disabled")
        yield b""

    async def stream_performance_pcm(
        self,
        text: str,
        *,
        delivery_plan: DeliveryPlan | dict[str, Any] | None = None,
        performance_events: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[bytes]:
        raise SpeechSynthesisError("Local Qwen speech synthesis is disabled")
        yield b""


class QwenSpeechSynthesizer:
    name = "qwen3_tts"
    voice_mode = "preset"

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.enabled = bool(settings.local_voice_enabled)
        self.base_url = settings.local_voice_sidecar_url.rstrip("/")
        self.ws_url = settings.local_voice_sidecar_ws_url.rstrip("/")
        self.model = settings.local_voice_model
        self.revision = settings.local_voice_model_revision
        self.speaker = settings.local_voice_speaker
        self.language = settings.local_voice_language
        self.sample_rate = settings.local_voice_sample_rate
        self.transport = transport

    @property
    def configured(self) -> bool:
        return self.enabled and bool(self.base_url)

    async def status(self) -> dict[str, Any]:
        if not self.configured:
            return self._status_payload("disabled")
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(2.5, connect=1.0),
                transport=self.transport,
            ) as client:
                response = await client.get(f"{self.base_url}/readyz")
            payload = response.json() if response.content else {}
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as error:
            detail = str(error).strip()
            if not detail:
                detail = (
                    "The local voice sidecar did not accept a connection "
                    f"({type(error).__name__})."
                )
            return {
                **self._status_payload("unavailable"),
                "error": detail,
            }
        return {
            **self._status_payload(
                "ready"
                if response.status_code < 400
                else (
                    "starting"
                    if response.status_code == 503
                    and isinstance(payload.get("startup"), dict)
                    else "unavailable"
                )
            ),
            "sidecar": payload,
        }

    async def synthesize(
        self,
        text: str,
        voice_profile: dict[str, Any],
        *,
        delivery_plan: DeliveryPlan | dict[str, Any] | None = None,
        response_format: str = "wav",
    ) -> SynthesizedAudio:
        if not self.configured:
            raise SpeechSynthesisError("Local Qwen voice is disabled")
        normalized_format = "pcm" if response_format == "pcm" else "wav"
        payload = self._payload(
            text,
            delivery_plan=delivery_plan,
            response_format=normalized_format,
        )
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(300, connect=5),
                transport=self.transport,
            ) as client:
                response = await client.post(
                    f"{self.base_url}/v1/audio/speech",
                    json=payload,
                )
        except httpx.HTTPError as error:
            raise SpeechSynthesisError(
                f"Qwen speech sidecar network error: {error}"
            ) from error
        if response.status_code >= 400:
            raise SpeechSynthesisError(
                f"Qwen speech sidecar returned {response.status_code}: "
                f"{response.text[:1000]}"
            )
        if not response.content:
            raise SpeechSynthesisError("Qwen speech sidecar returned empty audio")
        return SynthesizedAudio(
            content=response.content,
            media_type=(
                "audio/pcm"
                if normalized_format == "pcm"
                else response.headers.get("content-type", "audio/wav").split(";")[0]
            ),
            provider=self.name,
            voice_mode=self.voice_mode,
            model=self.model,
            sample_rate=self.sample_rate,
        )

    async def stream_pcm(
        self,
        text: str,
        *,
        delivery_plan: DeliveryPlan | dict[str, Any] | None = None,
    ) -> AsyncIterator[bytes]:
        if not self.configured:
            raise SpeechSynthesisError("Local Qwen voice is disabled")
        payload = {
            **self._payload(
                text,
                delivery_plan=delivery_plan,
                response_format="pcm",
            ),
            "stream": True,
            "stream_format": "audio",
        }
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(300, connect=5),
                transport=self.transport,
            ) as client, client.stream(
                "POST",
                f"{self.base_url}/v1/audio/speech",
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode(
                        "utf-8",
                        errors="replace",
                    )
                    raise SpeechSynthesisError(
                        f"Qwen speech sidecar returned {response.status_code}: "
                        f"{detail[:1000]}"
                    )
                emitted_audio = False
                async for chunk in response.aiter_bytes():
                    if chunk:
                        emitted_audio = True
                        yield chunk
                if not emitted_audio:
                    raise SpeechSynthesisError(
                        "Qwen speech sidecar returned an empty audio stream"
                    )
        except SpeechSynthesisError:
            raise
        except httpx.HTTPError as error:
            raise SpeechSynthesisError(
                f"Qwen speech sidecar streaming error: {error}"
            ) from error

    async def stream_performance_pcm(
        self,
        text: str,
        *,
        delivery_plan: DeliveryPlan | dict[str, Any] | None = None,
        performance_events: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[bytes]:
        """Stream one spoken fragment plus deterministic break events."""

        if not self.configured:
            raise SpeechSynthesisError("Local Qwen voice is disabled")
        plan = (
            delivery_plan.as_dict()
            if isinstance(delivery_plan, DeliveryPlan)
            else DeliveryPlan.from_value(delivery_plan).as_dict()
        )
        events = sorted(
            [
                event
                for event in (performance_events or [])
                if event.get("kind") in {"micro", "beat", "held", "restart"}
            ],
            key=lambda event: max(0, int(event.get("anchor") or 0)),
        )[:6]
        try:
            async with connect(
                self.ws_url + "/v1/audio/speech/stream",
                open_timeout=10,
                close_timeout=5,
                max_size=None,
            ) as socket:
                await socket.send(
                    json.dumps(
                        {
                            "type": "session.config",
                            "model": self.model,
                            "voice": self.speaker,
                            "language": self.language,
                            "task_type": "CustomVoice",
                            "response_format": "pcm",
                            "speed": 1.0,
                            "delivery_plan": plan,
                        },
                        separators=(",", ":"),
                    )
                )
                offset = 0
                fragment_sequence = 0
                for event in events:
                    anchor = min(len(text), max(offset, int(event.get("anchor") or 0)))
                    segment = text[offset:anchor]
                    if segment:
                        fragment_sequence += 1
                        await socket.send(
                            json.dumps(
                                {
                                    "type": "input.text",
                                    "text": segment,
                                    "fragment_id": (
                                        f"speech-text-{fragment_sequence}"
                                    ),
                                },
                                separators=(",", ":"),
                            )
                        )
                    fragment_sequence += 1
                    await socket.send(
                        json.dumps(
                            {
                                "type": "input.break",
                                "kind": str(event["kind"]),
                                "fragment_id": (
                                    f"speech-break-{fragment_sequence}"
                                ),
                            },
                            separators=(",", ":"),
                        )
                    )
                    offset = anchor
                if remaining := text[offset:]:
                    fragment_sequence += 1
                    await socket.send(
                        json.dumps(
                            {
                                "type": "input.text",
                                "text": remaining,
                                "fragment_id": (
                                    f"speech-text-{fragment_sequence}"
                                ),
                            },
                            separators=(",", ":"),
                        )
                    )
                await socket.send('{"type":"input.done"}')
                async for message in socket:
                    if isinstance(message, bytes):
                        if message:
                            yield message
                        continue
                    event = json.loads(message)
                    if event.get("type") == "error":
                        raise SpeechSynthesisError(
                            str(event.get("message") or "Qwen performance error")
                        )
                    if event.get("type") == "session.done":
                        return
        except SpeechSynthesisError:
            raise
        except (OSError, TimeoutError, ConnectionClosed, ValueError) as error:
            raise SpeechSynthesisError(
                f"Qwen performance streaming error: {error}"
            ) from error

    def _payload(
        self,
        text: str,
        *,
        delivery_plan: DeliveryPlan | dict[str, Any] | None,
        response_format: str,
    ) -> dict[str, Any]:
        return {
            "input": text,
            "model": self.model,
            "model_revision": self.revision,
            "voice": self.speaker,
            "language": self.language,
            "task_type": "CustomVoice",
            "delivery_plan": (
                delivery_plan.as_dict()
                if isinstance(delivery_plan, DeliveryPlan)
                else DeliveryPlan.from_value(delivery_plan).as_dict()
            ),
            "response_format": response_format,
            "speed": 1.0,
        }

    def _status_payload(self, state: str) -> dict[str, Any]:
        return {
            "state": state,
            "provider": self.name,
            "model": self.model,
            "revision": self.revision,
            "speaker": "Ryan",
            "speakerId": self.speaker,
            "language": self.language,
            "sampleRate": self.sample_rate,
            "sidecarUrl": self.base_url,
            "configured": self.configured,
        }


def build_speech_synthesizer(
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
):
    provider = (settings.tts_provider or "qwen").strip().lower()
    if provider in {"qwen", "qwen3", "qwen3_tts", "local"}:
        return QwenSpeechSynthesizer(settings, transport=transport)
    return DisabledSpeechSynthesizer()


def load_voice_profile(profile_path: Path) -> dict[str, Any]:
    return json.loads(profile_path.read_text(encoding="utf-8"))


def speech_status(settings: Settings) -> list[SpeechProviderStatus]:
    return [
        SpeechProviderStatus(
            name="qwen3_tts",
            configured=settings.local_voice_enabled,
            retention_mode="local-ram-audio",
            role="speech_synthesis",
        ),
        SpeechProviderStatus(
            name="faster_whisper_gpu",
            configured=settings.local_voice_enabled,
            retention_mode="local-ram-audio",
            role="speech_recognition",
        ),
        SpeechProviderStatus(
            name="gemma_4_12b_audio",
            configured=settings.local_voice_enabled,
            retention_mode="local-ram-audio",
            role="performed_utterance_perception",
        ),
        SpeechProviderStatus(
            name="smart_turn_v3",
            configured=settings.local_voice_enabled,
            retention_mode="local-ram-audio",
            role="turn_detection",
        ),
    ]
