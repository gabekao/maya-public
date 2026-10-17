from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from maya.config import Settings
from maya.providers.speech import voice_description
from maya.util import new_id


class VoiceAuditionError(RuntimeError):
    pass


class VoiceAuditionService:
    """Provider previews remain ephemeral until the voice lab shortlists them."""

    def __init__(
        self,
        settings: Settings,
        profile_path: Path,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.settings = settings
        self.profile = json.loads(profile_path.read_text(encoding="utf-8"))
        self.transport = transport

    @property
    def description(self) -> str:
        return voice_description(self.profile)

    async def generate(
        self,
        provider: str,
        text: str,
        *,
        description: str | None = None,
        generation_mode: str = "initial_design",
        design_source_candidate_id: str | None = None,
    ) -> dict[str, Any]:
        normalized_description = (description or self.description).strip()
        if provider == "hume":
            return await self._hume(
                text,
                description=normalized_description,
                generation_mode=generation_mode,
                design_source_candidate_id=design_source_candidate_id,
            )
        if provider == "elevenlabs":
            return await self._elevenlabs(text, description=normalized_description)
        raise VoiceAuditionError(f"Unsupported audition provider: {provider}")

    async def _hume(
        self,
        text: str,
        *,
        description: str,
        generation_mode: str,
        design_source_candidate_id: str | None,
    ) -> dict[str, Any]:
        if not self.settings.hume_api_key:
            raise VoiceAuditionError("MAYA_HUME_API_KEY is not configured")
        response = await self._post(
            "https://api.hume.ai/v0/tts",
            headers={"X-Hume-Api-Key": self.settings.hume_api_key},
            payload={
                "utterances": [{"text": text, "description": description}],
                "format": {"type": "mp3"},
                "num_generations": 3,
                "version": "1",
                "instant_mode": False,
            },
        )
        return self._normalize_hume(
            response,
            text=text,
            description=description,
            parent_candidate_id=None,
            design_source_candidate_id=design_source_candidate_id,
            generation_mode=generation_mode,
            refinement_notes="",
        )

    async def refine_hume(
        self,
        *,
        parent_generation_id: str,
        parent_candidate_id: str,
        design_prompt: str,
        text: str,
        refinement_notes: str,
    ) -> dict[str, Any]:
        if not self.settings.hume_api_key:
            raise VoiceAuditionError("MAYA_HUME_API_KEY is not configured")
        acting_instruction = refinement_notes.strip()
        response = await self._post(
            "https://api.hume.ai/v0/tts",
            headers={"X-Hume-Api-Key": self.settings.hume_api_key},
            payload={
                "utterances": [
                    {"text": text, "description": acting_instruction}
                ],
                "context": {"generation_id": parent_generation_id},
                "format": {"type": "mp3"},
                "num_generations": 3,
                "version": "1",
                "instant_mode": False,
            },
        )
        return self._normalize_hume(
            response,
            text=text,
            description=design_prompt,
            parent_candidate_id=parent_candidate_id,
            design_source_candidate_id=None,
            generation_mode="performance_refinement",
            refinement_notes=acting_instruction,
        )

    async def save_hume_voice(
        self,
        *,
        generation_id: str,
        name: str,
    ) -> dict[str, Any]:
        if not self.settings.hume_api_key:
            raise VoiceAuditionError("MAYA_HUME_API_KEY is not configured")
        response = await self._post(
            "https://api.hume.ai/v0/tts/voices",
            headers={"X-Hume-Api-Key": self.settings.hume_api_key},
            payload={"generation_id": generation_id, "name": name},
        )
        if not response.get("id"):
            raise VoiceAuditionError("Hume did not return a saved voice ID")
        return {
            "id": str(response["id"]),
            "name": str(response.get("name", name)),
            "provider": str(response.get("provider", "CUSTOM_VOICE")),
        }

    def _normalize_hume(
        self,
        response: dict[str, Any],
        *,
        text: str,
        description: str,
        parent_candidate_id: str | None,
        design_source_candidate_id: str | None,
        generation_mode: str,
        refinement_notes: str,
    ) -> dict[str, Any]:
        previews = [
            {
                "candidateId": generation["generation_id"],
                "audioBase64": generation["audio"],
                "mediaType": "audio/mpeg",
            }
            for generation in response.get("generations", [])
            if generation.get("generation_id") and generation.get("audio")
        ]
        if not previews:
            raise VoiceAuditionError("Hume returned no voice previews")
        return {
            "provider": "hume",
            "batchId": new_id("voice_batch"),
            "parentCandidateId": parent_candidate_id,
            "designSourceCandidateId": design_source_candidate_id,
            "generationMode": generation_mode,
            "refinementNotes": refinement_notes,
            "description": description,
            "text": text,
            "previews": previews,
            "persisted": False,
        }

    async def _elevenlabs(
        self,
        text: str,
        *,
        description: str,
    ) -> dict[str, Any]:
        if not self.settings.elevenlabs_api_key:
            raise VoiceAuditionError("MAYA_ELEVENLABS_API_KEY is not configured")
        response = await self._post(
            "https://api.elevenlabs.io/v1/text-to-voice/design",
            headers={"xi-api-key": self.settings.elevenlabs_api_key},
            payload={
                "voice_description": description,
                "model_id": "eleven_ttv_v3",
                "text": text,
                "auto_generate_text": False,
                "guidance_scale": 5,
            },
        )
        previews = [
            {
                "candidateId": preview["generated_voice_id"],
                "audioBase64": preview["audio_base_64"],
                "mediaType": preview.get("media_type", "audio/mpeg"),
            }
            for preview in response.get("previews", [])
            if preview.get("generated_voice_id") and preview.get("audio_base_64")
        ]
        if not previews:
            raise VoiceAuditionError("ElevenLabs returned no voice previews")
        return {
            "provider": "elevenlabs",
            "batchId": new_id("voice_batch"),
            "parentCandidateId": None,
            "designSourceCandidateId": None,
            "generationMode": "initial_design",
            "refinementNotes": "",
            "description": description,
            "text": response.get("text", text),
            "previews": previews,
            "persisted": False,
        }

    async def _post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(120, connect=20),
                transport=self.transport,
            ) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as error:
            raise VoiceAuditionError(f"Voice provider network error: {error}") from error
        if response.status_code >= 400:
            raise VoiceAuditionError(
                f"Voice provider returned {response.status_code}: {response.text[:1000]}"
            )
        try:
            return response.json()
        except ValueError as error:
            raise VoiceAuditionError("Voice provider returned invalid JSON") from error
