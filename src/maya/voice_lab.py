from __future__ import annotations

import base64
import binascii
from typing import Any

from maya.db import Database
from maya.util import new_id, sha256_bytes, utc_now
from maya.voice_auditions import VoiceAuditionService


class VoiceLabError(RuntimeError):
    pass


class VoiceLabService:
    MAX_SHORTLIST_PER_BATCH = 2
    MAX_AUDIO_BYTES = 10 * 1024 * 1024

    def __init__(
        self,
        database: Database,
        auditions: VoiceAuditionService,
        profile: dict[str, Any],
    ):
        self.database = database
        self.auditions = auditions
        self.profile = profile

    def state(self) -> dict[str, Any]:
        return {
            "candidates": self.list_candidates(),
            "activeBinding": self.active_binding(),
            "maxShortlistPerBatch": self.MAX_SHORTLIST_PER_BATCH,
            "profileDesignPrompt": self.auditions.description,
        }

    def shortlist(
        self,
        *,
        provider: str,
        provider_generation_id: str,
        batch_id: str,
        parent_candidate_id: str | None,
        design_source_candidate_id: str | None,
        generation_mode: str,
        description: str,
        audition_text: str,
        refinement_notes: str,
        media_type: str,
        audio_base64: str,
    ) -> dict[str, Any]:
        if provider != "hume":
            raise VoiceLabError("Only Hume candidates can enter this refinement lab")
        if generation_mode not in {
            "initial_design",
            "performance_refinement",
            "design_revision",
        }:
            raise VoiceLabError("Unsupported voice generation mode")
        existing = self._candidate_by_generation(provider_generation_id)
        if existing is not None:
            return self._serialize_candidate(existing)
        if media_type not in {"audio/mpeg", "audio/mp3"}:
            raise VoiceLabError(f"Unsupported candidate audio type: {media_type}")
        try:
            audio = base64.b64decode(audio_base64, validate=True)
        except (binascii.Error, ValueError) as error:
            raise VoiceLabError("Candidate audio is not valid base64") from error
        if not audio:
            raise VoiceLabError("Candidate audio is empty")
        if len(audio) > self.MAX_AUDIO_BYTES:
            raise VoiceLabError("Candidate audio exceeds the 10 MB retention limit")

        parent = None
        round_no = 0
        if generation_mode == "performance_refinement":
            if parent_candidate_id is None:
                raise VoiceLabError("Performance refinement requires one parent")
            parent = self._candidate(parent_candidate_id)
            if parent is None:
                raise VoiceLabError("Refinement parent is not shortlisted")
            round_no = int(parent["round_no"]) + 1
            if design_source_candidate_id is not None:
                raise VoiceLabError(
                    "Performance refinement cannot have a design source"
                )
        elif parent_candidate_id is not None:
            raise VoiceLabError(
                "Only performance refinement may have an acoustic parent"
            )

        if generation_mode == "design_revision":
            if design_source_candidate_id is None:
                raise VoiceLabError("Design revision requires a source candidate")
            if self._candidate(design_source_candidate_id) is None:
                raise VoiceLabError("Design source candidate is not shortlisted")
        elif design_source_candidate_id is not None:
            raise VoiceLabError(
                "Only design revision may have a design source candidate"
            )

        now = utc_now()
        candidate_id = new_id("voice_candidate")
        with self.database.transaction() as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM voice_candidates WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()[0]
            if count >= self.MAX_SHORTLIST_PER_BATCH:
                raise VoiceLabError(
                    "At most two candidates may be shortlisted from one batch"
                )
            connection.execute(
                """
                INSERT INTO voice_candidates(
                    id, provider, provider_generation_id, batch_id,
                    parent_candidate_id, design_source_candidate_id,
                    generation_mode, round_no, profile_id, profile_version,
                    description, audition_text, refinement_notes, media_type,
                    audio_blob, audio_sha256, rating, notes, status,
                    created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    NULL, '', ?, ?, ?
                )
                """,
                (
                    candidate_id,
                    provider,
                    provider_generation_id,
                    batch_id,
                    parent_candidate_id,
                    design_source_candidate_id,
                    generation_mode,
                    round_no,
                    self.profile["profileId"],
                    self.profile["version"],
                    description,
                    audition_text,
                    refinement_notes.strip(),
                    media_type,
                    audio,
                    sha256_bytes(audio),
                    "shortlisted",
                    now,
                    now,
                ),
            )
        candidate = self._candidate(candidate_id)
        if candidate is None:
            raise VoiceLabError("Shortlisted candidate could not be reloaded")
        return self._serialize_candidate(candidate)

    async def refine(
        self,
        *,
        candidate_id: str,
        text: str,
        refinement_notes: str,
    ) -> dict[str, Any]:
        parent = self._candidate(candidate_id)
        if parent is None:
            raise VoiceLabError("Refinement parent is not shortlisted")
        return await self.auditions.refine_hume(
            parent_generation_id=str(parent["provider_generation_id"]),
            parent_candidate_id=candidate_id,
            design_prompt=str(parent["description"]),
            text=text,
            refinement_notes=refinement_notes,
        )

    async def redesign(
        self,
        *,
        candidate_id: str,
        text: str,
        description: str,
    ) -> dict[str, Any]:
        if self._candidate(candidate_id) is None:
            raise VoiceLabError("Design source candidate is not shortlisted")
        return await self.auditions.generate(
            "hume",
            text,
            description=description,
            generation_mode="design_revision",
            design_source_candidate_id=candidate_id,
        )

    def update_candidate(
        self,
        candidate_id: str,
        *,
        rating: int | None,
        notes: str,
    ) -> dict[str, Any]:
        if rating is not None and not 1 <= rating <= 5:
            raise VoiceLabError("Candidate rating must be between 1 and 5")
        with self.database.transaction() as connection:
            changed = connection.execute(
                """
                UPDATE voice_candidates
                SET rating = ?, notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (rating, notes.strip(), utc_now(), candidate_id),
            ).rowcount
            if not changed:
                raise VoiceLabError("Voice candidate not found")
        candidate = self._candidate(candidate_id)
        if candidate is None:
            raise VoiceLabError("Voice candidate could not be reloaded")
        return self._serialize_candidate(candidate)

    async def lock(self, candidate_id: str, *, name: str) -> dict[str, Any]:
        candidate = self._candidate(candidate_id)
        if candidate is None:
            raise VoiceLabError("Voice candidate not found")
        normalized_name = name.strip()
        if not normalized_name:
            raise VoiceLabError("A saved Hume voice name is required")

        existing = self._binding_for_candidate(candidate_id)
        if existing is not None and existing["status"] == "active":
            return self._serialize_binding(existing)

        saved = await self.auditions.save_hume_voice(
            generation_id=str(candidate["provider_generation_id"]),
            name=normalized_name,
        )
        now = utc_now()
        binding_id = new_id("voice_binding")
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE voice_bindings
                SET status = 'retired', retired_at = ?
                WHERE status = 'active'
                """,
                (now,),
            )
            connection.execute(
                """
                INSERT INTO voice_bindings(
                    id, provider, provider_voice_id, provider_voice_name,
                    candidate_id, profile_id, status, created_at, retired_at
                ) VALUES (?, 'hume', ?, ?, ?, ?, 'active', ?, NULL)
                ON CONFLICT(provider, provider_voice_id) DO UPDATE SET
                    provider_voice_name = excluded.provider_voice_name,
                    candidate_id = excluded.candidate_id,
                    profile_id = excluded.profile_id,
                    status = 'active',
                    retired_at = NULL
                """,
                (
                    binding_id,
                    saved["id"],
                    saved["name"],
                    candidate_id,
                    self.profile["profileId"],
                    now,
                ),
            )
            connection.execute(
                """
                UPDATE voice_candidates
                SET status = 'locked', updated_at = ?
                WHERE id = ?
                """,
                (now, candidate_id),
            )
        binding = self.active_binding()
        if binding is None:
            raise VoiceLabError("Saved voice did not become active")
        return binding

    def active_binding(self) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM voice_bindings
                WHERE status = 'active'
                ORDER BY created_at DESC
                LIMIT 1
                """
            ).fetchone()
        return None if row is None else self._serialize_binding(row)

    def active_hume_voice_id(self) -> str | None:
        binding = self.active_binding()
        if binding is None or binding["provider"] != "hume":
            return None
        return str(binding["providerVoiceId"])

    def list_candidates(self) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM voice_candidates ORDER BY created_at, id"
            ).fetchall()
        serialized = [self._serialize_candidate(row) for row in rows]
        by_id = {item["id"]: item for item in serialized}
        for item in serialized:
            depth = 0
            parent_id = item["parentCandidateId"]
            seen: set[str] = set()
            while parent_id and parent_id in by_id and parent_id not in seen:
                seen.add(parent_id)
                depth += 1
                parent_id = by_id[parent_id]["parentCandidateId"]
            item["depth"] = depth
        return serialized

    def _candidate(self, candidate_id: str):
        with self.database.connect() as connection:
            return connection.execute(
                "SELECT * FROM voice_candidates WHERE id = ?",
                (candidate_id,),
            ).fetchone()

    def _candidate_by_generation(self, generation_id: str):
        with self.database.connect() as connection:
            return connection.execute(
                "SELECT * FROM voice_candidates WHERE provider_generation_id = ?",
                (generation_id,),
            ).fetchone()

    def _binding_for_candidate(self, candidate_id: str):
        with self.database.connect() as connection:
            return connection.execute(
                """
                SELECT * FROM voice_bindings
                WHERE candidate_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (candidate_id,),
            ).fetchone()

    @staticmethod
    def _serialize_candidate(row) -> dict[str, Any]:
        audio = bytes(row["audio_blob"])
        return {
            "id": row["id"],
            "provider": row["provider"],
            "providerGenerationId": row["provider_generation_id"],
            "batchId": row["batch_id"],
            "parentCandidateId": row["parent_candidate_id"],
            "designSourceCandidateId": row["design_source_candidate_id"],
            "generationMode": row["generation_mode"],
            "round": row["round_no"],
            "depth": row["round_no"],
            "profileId": row["profile_id"],
            "profileVersion": row["profile_version"],
            "description": row["description"],
            "auditionText": row["audition_text"],
            "refinementNotes": row["refinement_notes"],
            "mediaType": row["media_type"],
            "audioBase64": base64.b64encode(audio).decode("ascii"),
            "audioSha256": row["audio_sha256"],
            "rating": row["rating"],
            "notes": row["notes"],
            "status": row["status"],
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }

    @staticmethod
    def _serialize_binding(row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "provider": row["provider"],
            "providerVoiceId": row["provider_voice_id"],
            "providerVoiceName": row["provider_voice_name"],
            "candidateId": row["candidate_id"],
            "profileId": row["profile_id"],
            "status": row["status"],
            "createdAt": row["created_at"],
            "retiredAt": row["retired_at"],
        }
