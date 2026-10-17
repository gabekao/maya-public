from __future__ import annotations

import json
from typing import Any

from maya.app_settings import AppSettingsService
from maya.db import Database
from maya.history import HistoricalArchive
from maya.identity import IdentityError, IdentityService
from maya.main_prompt import MainPromptService
from maya.memory import (
    MAX_MEMORY_MAINTENANCE_BATCH_MEMORIES as MEMORY_MAINTENANCE_BATCH_LIMIT,
)
from maya.memory import MemoryService
from maya.sessions import SessionService
from maya.util import new_id, sha256_bytes, utc_now


class RevisionCoordinator:
    MAX_PENDING_MEMORY_CREATES_PER_SESSION = MEMORY_MAINTENANCE_BATCH_LIMIT
    MAX_MEMORY_MAINTENANCE_BATCH_MEMORIES = MEMORY_MAINTENANCE_BATCH_LIMIT

    def __init__(
        self,
        database: Database,
        identity_service: IdentityService,
        memory_service: MemoryService,
        session_service: SessionService,
        main_prompt_service: MainPromptService,
        history_service: HistoricalArchive,
        app_settings: AppSettingsService,
    ):
        self.database = database
        self.identity_service = identity_service
        self.memory_service = memory_service
        self.session_service = session_service
        self.main_prompt_service = main_prompt_service
        self.history_service = history_service
        self.app_settings = app_settings

    def propose(
        self,
        *,
        session_id: str,
        kind: str,
        patch: list[dict[str, Any]],
        rationale: str,
        source_refs: list[str],
    ) -> dict[str, Any]:
        active = self.identity_service.active()
        revision_id = new_id("revision")
        state = "draft"
        error: str | None = None
        try:
            if kind == "identity_patch":
                self.identity_service.apply_patch(active["content"], patch)
            elif kind == "memory_create":
                payload = self._object_from_patch(patch)
                content = payload.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("memory_create requires non-empty content")
                pending = self.staged_memory_candidates()
                if (
                    self._pending_memory_create_count(session_id)
                    >= self.MAX_PENDING_MEMORY_CREATES_PER_SESSION
                ):
                    raise ValueError(
                        "This session already has the maximum number of pending "
                        "memory proposals"
                    )
                duplicate = self.memory_service.find_duplicate(
                    content,
                    source_refs=source_refs,
                    additional_candidates=pending,
                )
                if duplicate is not None:
                    duplicate_id = str(
                        duplicate.get("id")
                        or duplicate.get("revisionId")
                        or "existing memory"
                    )
                    raise ValueError(
                        "Duplicate memory proposal matches " + duplicate_id
                    )
            elif kind == "memory_update":
                payload = self._object_from_patch(patch, required="memoryId")
                changes = {key: value for key, value in payload.items() if key != "memoryId"}
                if not changes:
                    raise ValueError("memory_update requires at least one changed field")
                forbidden = set(changes) - {
                    "kind",
                    "subject",
                    "content",
                    "importance",
                    "confidence",
                    "confidenceBasis",
                }
                if forbidden:
                    raise ValueError(
                        "Memory updates cannot change governance or consent fields: "
                        + ", ".join(sorted(forbidden))
                    )
                if "content" in changes:
                    content = changes["content"]
                    if not isinstance(content, str) or not content.strip():
                        raise ValueError("Memory content must be a non-empty string")
                    duplicate = self.memory_service.find_duplicate(
                        content,
                        source_refs=source_refs,
                        additional_candidates=self.staged_memory_candidates(),
                        exclude_memory_id=str(payload["memoryId"]),
                    )
                    if duplicate is not None:
                        duplicate_id = str(
                            duplicate.get("id")
                            or duplicate.get("revisionId")
                            or "existing memory"
                        )
                        raise ValueError(
                            "Duplicate memory update matches " + duplicate_id
                        )
            elif kind == "memory_maintenance_batch":
                payload = self._object_from_patch(patch, required="operations")
                unknown = set(payload) - {"operations"}
                if unknown:
                    raise ValueError(
                        "memory_maintenance_batch only supports /operations; "
                        "unsupported fields: " + ", ".join(sorted(unknown))
                    )
                self.memory_service.validate_maintenance_batch(payload["operations"])
            elif kind == "retention_change":
                payload = self._object_from_patch(
                    patch,
                    required="transcriptDefaultDays",
                )
                days = payload["transcriptDefaultDays"]
                if not isinstance(days, int) or days < -1:
                    raise ValueError(
                        "transcriptDefaultDays must be -1 or a non-negative integer"
                    )
            elif kind == "main_prompt_change":
                payload = self._object_from_patch(patch)
                content = payload["content"]
                if not isinstance(content, str):
                    raise ValueError("Main prompt content must be a string")
                if not (
                    self.main_prompt_service.MIN_LENGTH
                    <= len(content.strip())
                    <= self.main_prompt_service.MAX_LENGTH
                ):
                    raise ValueError(
                        "Main prompt is outside the supported length boundary"
                    )
            elif kind == "technical_setting_change":
                payload = self._object_from_patch(patch, required="key")
                if "value" not in payload:
                    raise ValueError("Patch requires /value")
                self.app_settings.validate(str(payload["key"]), payload["value"])
            elif kind == "history_lifecycle_change":
                payload = self._object_from_patch(patch, required="sourceId")
                lifecycle = str(payload.get("lifecycle", ""))
                if lifecycle not in {
                    "quarantined",
                    "classified",
                    "active",
                    "soft_deleted",
                }:
                    raise ValueError("Unsupported history lifecycle")
                if not any(
                    source["id"] == str(payload["sourceId"])
                    for source in self.history_service.list()
                ):
                    raise KeyError(str(payload["sourceId"]))
            else:
                raise ValueError(f"Unsupported revision kind: {kind}")
            state = "staged"
        except (IdentityError, ValueError, KeyError) as caught:
            state = "rejected"
            error = str(caught)
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO revisions(
                    id, kind, base_identity_hash, state, patch_json, rationale,
                    source_refs_json, created_session_id, activate_after_session_id,
                    previous_identity_hash, result_identity_hash, error,
                    created_at, activated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, NULL)
                """,
                (
                    revision_id,
                    kind,
                    active["contentHash"],
                    state,
                    json.dumps(patch, ensure_ascii=False),
                    rationale,
                    json.dumps(source_refs),
                    session_id,
                    session_id,
                    error,
                    utc_now(),
                ),
            )
        return {
            "revisionId": revision_id,
            "state": state,
            "error": error,
            "baseIdentityHash": active["contentHash"],
        }

    def activate_pending(self) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT revision.*
                FROM revisions AS revision
                JOIN sessions AS session
                  ON session.id = revision.activate_after_session_id
                WHERE revision.state = 'staged' AND session.status = 'closed'
                ORDER BY revision.created_at
                """
            ).fetchall()
        results = []
        for row in rows:
            results.append(self._activate(dict(row)))
        return results

    def _activate(self, revision: dict[str, Any]) -> dict[str, Any]:
        active = self.identity_service.active()
        revision_id = revision["id"]
        if revision["base_identity_hash"] != active["contentHash"]:
            self._set_state(revision_id, "stale", error="Active identity changed")
            return {"revisionId": revision_id, "state": "stale"}
        try:
            if revision["kind"] == "identity_patch":
                candidate = self.identity_service.apply_patch(
                    active["content"],
                    json.loads(revision["patch_json"]),
                )
                result_hash = self.identity_service.activate(
                    candidate,
                    active["contentHash"],
                    revision["rationale"],
                )
            elif revision["kind"] == "memory_create":
                payload = self._object_from_patch(json.loads(revision["patch_json"]))
                result_hash = self.memory_service.create(
                    kind=payload.get("kind", "episodic"),
                    subject=payload.get("subject", "maya"),
                    content=payload["content"],
                    importance=payload.get("importance", "normal"),
                    confidence=float(payload.get("confidence", 0.5)),
                    confidence_basis=payload.get("confidenceBasis", "maya_inference"),
                    source_refs=json.loads(revision["source_refs_json"]),
                    lifecycle="active",
                )
            elif revision["kind"] == "memory_update":
                payload = self._object_from_patch(
                    json.loads(revision["patch_json"]),
                    required="memoryId",
                )
                memory_id = str(payload.pop("memoryId"))
                result_hash = self.memory_service.update(
                    memory_id,
                    changes=payload,
                    source_refs=json.loads(revision["source_refs_json"]),
                )
            elif revision["kind"] == "memory_maintenance_batch":
                payload = self._object_from_patch(
                    json.loads(revision["patch_json"]),
                    required="operations",
                )
                result = self.memory_service.apply_maintenance_batch(
                    payload["operations"],
                    source_refs=json.loads(revision["source_refs_json"]),
                )
                result_hash = "memory-maintenance:" + sha256_bytes(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                        sort_keys=True,
                    ).encode("utf-8")
                )
            elif revision["kind"] == "retention_change":
                payload = self._object_from_patch(
                    json.loads(revision["patch_json"]),
                    required="transcriptDefaultDays",
                )
                days = int(payload["transcriptDefaultDays"])
                self.session_service.set_retention_days(days)
                result_hash = f"transcript-retention-days:{days}"
            elif revision["kind"] == "main_prompt_change":
                payload = self._object_from_patch(
                    json.loads(revision["patch_json"])
                )
                updated = self.main_prompt_service.update(
                    str(payload["content"]),
                    created_by="maya",
                    rationale=revision["rationale"],
                    source_ref=f"revision:{revision_id}",
                    session_id=revision["created_session_id"],
                )
                result_hash = str(updated["id"])
            elif revision["kind"] == "technical_setting_change":
                payload = self._object_from_patch(
                    json.loads(revision["patch_json"]),
                    required="key",
                )
                updated = self.app_settings.set(
                    str(payload["key"]),
                    payload["value"],
                )
                if updated["key"] == "transcript_default_days":
                    self.session_service.set_retention_days(int(updated["value"]))
                result_hash = f"setting:{updated['key']}:{updated['value']}"
            elif revision["kind"] == "history_lifecycle_change":
                payload = self._object_from_patch(
                    json.loads(revision["patch_json"]),
                    required="sourceId",
                )
                source_id = str(payload["sourceId"])
                lifecycle = str(payload["lifecycle"])
                self.history_service.set_lifecycle(source_id, lifecycle)
                result_hash = f"history:{source_id}:{lifecycle}"
            else:
                raise ValueError(f"Activation not implemented for {revision['kind']}")
        except Exception as error:
            self._set_state(revision_id, "rejected", error=str(error))
            return {"revisionId": revision_id, "state": "rejected", "error": str(error)}
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE revisions
                SET state = 'active', previous_identity_hash = ?,
                    result_identity_hash = ?, activated_at = ?
                WHERE id = ?
                """,
                (
                    active["contentHash"],
                    result_hash,
                    utc_now(),
                    revision_id,
                ),
            )
        return {"revisionId": revision_id, "state": "active", "result": result_hash}

    def rollback(self, revision_id: str) -> None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM revisions
                WHERE id = ? AND state = 'active'
                """,
                (revision_id,),
            ).fetchone()
        if row is None:
            raise KeyError(revision_id)
        if row["kind"] != "identity_patch" or not row["previous_identity_hash"]:
            raise ValueError("Only active identity revisions can currently be rolled back")
        self.identity_service.reactivate(
            row["previous_identity_hash"],
            f"Rollback of {revision_id}",
        )
        self._set_state(revision_id, "rolled_back")

    def list(self) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM revisions ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "revisionId": row["id"],
                "kind": row["kind"],
                "baseIdentityHash": row["base_identity_hash"],
                "state": row["state"],
                "patch": json.loads(row["patch_json"]),
                "rationale": row["rationale"],
                "sourceRefs": json.loads(row["source_refs_json"]),
                "createdSessionId": row["created_session_id"],
                "activateAfterSessionId": row["activate_after_session_id"],
                "previousIdentityHash": row["previous_identity_hash"],
                "resultIdentityHash": row["result_identity_hash"],
                "error": row["error"],
                "createdAt": row["created_at"],
                "activatedAt": row["activated_at"],
            }
            for row in rows
        ]

    def _set_state(self, revision_id: str, state: str, error: str | None = None) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "UPDATE revisions SET state = ?, error = ? WHERE id = ?",
                (state, error, revision_id),
            )

    def staged_memory_candidates(self) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, kind, patch_json, source_refs_json,
                       created_session_id
                FROM revisions
                WHERE kind IN (
                    'memory_create',
                    'memory_update',
                    'memory_maintenance_batch'
                )
                  AND state = 'staged'
                ORDER BY created_at
                """
            ).fetchall()
        candidates: list[dict[str, Any]] = []
        for row in rows:
            patch = json.loads(row["patch_json"])
            if row["kind"] == "memory_maintenance_batch":
                payload = self._object_from_patch(patch, required="operations")
                for operation in payload["operations"]:
                    if (
                        not isinstance(operation, dict)
                        or operation.get("action") == "soft_delete"
                    ):
                        continue
                    changes = operation.get("changes")
                    content = (
                        changes.get("content")
                        if isinstance(changes, dict)
                        else None
                    )
                    if not isinstance(content, str) or not content.strip():
                        continue
                    memory_id = (
                        operation.get("memoryId")
                        or operation.get("survivorMemoryId")
                    )
                    candidates.append(
                        {
                            "id": row["id"],
                            "revisionId": row["id"],
                            "revisionKind": row["kind"],
                            "memoryId": memory_id,
                            "createdSessionId": row["created_session_id"],
                            "content": content,
                            "sourceRefs": json.loads(row["source_refs_json"]),
                        }
                    )
                continue
            payload = self._object_from_patch(
                patch,
                required=(
                    "content" if row["kind"] == "memory_create" else "memoryId"
                ),
            )
            content = payload.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            candidates.append(
                {
                    "id": row["id"],
                    "revisionId": row["id"],
                    "revisionKind": row["kind"],
                    "memoryId": payload.get("memoryId"),
                    "createdSessionId": row["created_session_id"],
                    "content": content,
                    "sourceRefs": json.loads(row["source_refs_json"]),
                }
            )
        return candidates

    def _pending_memory_create_count(self, session_id: str) -> int:
        return int(
            self.database.scalar(
                """
                SELECT COUNT(*) FROM revisions
                WHERE created_session_id = ?
                  AND kind = 'memory_create'
                  AND state = 'staged'
                """,
                (session_id,),
            )
            or 0
        )

    @staticmethod
    def _object_from_patch(
        patch: list[dict[str, Any]],
        *,
        required: str = "content",
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for operation in patch:
            if operation.get("op") not in {"add", "replace"}:
                continue
            path = str(operation.get("path", ""))
            if path.startswith("/") and "/" not in path[1:]:
                result[path[1:]] = operation.get("value")
        if required not in result:
            raise ValueError(f"Patch requires /{required}")
        return result
