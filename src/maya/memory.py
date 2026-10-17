from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from difflib import SequenceMatcher
from math import ceil
from pathlib import Path
from typing import Any

from maya.contracts import ToolInputError
from maya.db import Database
from maya.util import canonical_json, new_id, sha256_bytes, stable_id, utc_now

DEFAULT_MEMORY_SCOPES = [
    "store",
    "retrieve",
    "external_prompt",
    "self_revision_evidence",
]

LEGACY_MEMORY_SCOPES = [
    *DEFAULT_MEMORY_SCOPES,
    "relational_behavior",
]

GRAPH_HOP_LIMIT = 1
GRAPH_SEED_LIMIT = 8
GRAPH_RELATED_MEMORY_LIMIT = 4
GRAPH_RELATION_PATH_LIMIT = 8
MEMORY_CONTEXT_LIMIT = 12
MEMORY_CONTEXT_TOKEN_LIMIT = 6_000
MEMORY_UNREVIEWED_LIMIT = 2
SEMANTIC_ONLY_LIMIT = 3
SEMANTIC_ONLY_MIN_SCORE = 0.58
MAX_MEMORY_MAINTENANCE_BATCH_MEMORIES = 50
MEMORY_MUTABLE_FIELDS = frozenset(
    {
        "kind",
        "subject",
        "content",
        "importance",
        "confidence",
        "confidenceBasis",
        "claimMetadata",
    }
)
RRF_K = 60.0
LOW_SIGNAL_MEMORY_QUERY = re.compile(
    r"^\s*(?:hi|hiya|hey|hello|yo|good (?:morning|afternoon|evening)|"
    r"thanks|thank you|okay|ok|got it|sure|yes|yeah|yep|nope)[.!?\s]*$",
    re.IGNORECASE,
)

LEXICAL_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "again",
        "all",
        "am",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "hello",
        "her",
        "hey",
        "here",
        "hers",
        "hi",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "me",
        "more",
        "my",
        "nope",
        "of",
        "ok",
        "okay",
        "on",
        "or",
        "our",
        "ours",
        "please",
        "she",
        "so",
        "some",
        "sure",
        "tell",
        "thanks",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "up",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "yeah",
        "yes",
        "yep",
        "you",
        "your",
        "yours",
        "assistant",
        "maya",
        "user",
    }
)

GENERIC_ALIASES = frozenset(
    {
        "assistant",
        "i",
        "maya",
        "me",
        "the assistant",
        "the user",
        "user",
        "you",
    }
)


class StaleMemoryReviewError(ValueError):
    """Raised when a review targets a version that is no longer current."""


def normalize_memory_content(content: str) -> str:
    """Return a stable comparison form without erasing meaningful word differences."""

    normalized = unicodedata.normalize("NFKC", str(content)).casefold()
    return " ".join(re.findall(r"\w+", normalized, flags=re.UNICODE))


def memory_contents_are_duplicate(
    candidate_content: str,
    existing_content: str,
    *,
    candidate_source_refs: Iterable[str] = (),
    existing_source_refs: Iterable[str] = (),
) -> bool:
    """Conservatively identify exact or very-high-similarity memory content."""

    candidate = normalize_memory_content(candidate_content)
    existing = normalize_memory_content(existing_content)
    if not candidate or not existing:
        return False
    if candidate == existing:
        return True

    candidate_words = candidate.split()
    existing_words = existing.split()
    if (
        min(len(candidate), len(existing)) < 48
        or min(len(candidate_words), len(existing_words)) < 8
    ):
        return False

    similarity = SequenceMatcher(None, candidate, existing, autojunk=False).ratio()
    if similarity >= 0.94:
        return True

    cited_together = bool(
        {str(ref) for ref in candidate_source_refs}
        & {str(ref) for ref in existing_source_refs}
    )
    if not cited_together or similarity < 0.90:
        return False
    candidate_vocabulary = set(candidate_words)
    existing_vocabulary = set(existing_words)
    vocabulary_overlap = len(candidate_vocabulary & existing_vocabulary) / max(
        len(candidate_vocabulary | existing_vocabulary),
        1,
    )
    return vocabulary_overlap >= 0.90


def find_memory_duplicate(
    content: str,
    candidates: Iterable[Mapping[str, Any]],
    *,
    source_refs: Iterable[str] = (),
) -> Mapping[str, Any] | None:
    """Return the first deterministic duplicate candidate, if one exists."""

    for candidate in candidates:
        if memory_contents_are_duplicate(
            content,
            str(candidate.get("content", "")),
            candidate_source_refs=source_refs,
            existing_source_refs=candidate.get("sourceRefs") or (),
        ):
            return candidate
    return None


class MemoryService:
    def __init__(self, database: Database, embeddings: Any | None = None):
        self.database = database
        self.embeddings = embeddings

    def set_embedding_service(self, embeddings: Any | None) -> None:
        """Attach the optional local derived-index service after runtime construction."""

        self.embeddings = embeddings

    def import_legacy(self, path: Path) -> dict[str, Any]:
        raw_bytes = path.read_bytes()
        source_hash = sha256_bytes(raw_bytes)
        payload = json.loads(raw_bytes)
        records = payload.get("memoryLogs")
        if not isinstance(records, list):
            raise ValueError("Legacy memory file must contain memoryLogs[]")
        source_id = stable_id("source", "legacy-memory-log", source_hash)
        batch_id = stable_id("batch", source_hash)
        now = utc_now()
        inserted = 0
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO historical_sources(
                    id, batch_id, kind, title, content_hash, lifecycle, retention_mode,
                    expires_at, consent_scopes_json, raw_content, metadata_json,
                    imported_at, soft_deleted_at
                ) VALUES (?, ?, 'legacy_memory_log', ?, ?, 'active', 'indefinite',
                          NULL, ?, ?, ?, ?, NULL)
                """,
                (
                    source_id,
                    batch_id,
                    path.name,
                    source_hash,
                    json.dumps(LEGACY_MEMORY_SCOPES),
                    raw_bytes.decode("utf-8"),
                    json.dumps(
                        {
                            "legacyPath": str(path),
                            "recordCount": len(records),
                            "sourceSha256": source_hash,
                        }
                    ),
                    now,
                ),
            )
            for index, record in enumerate(records):
                segment_id = stable_id("segment", source_id, str(index))
                segment_content = json.dumps(record, ensure_ascii=False, sort_keys=True)
                connection.execute(
                    """
                    INSERT OR IGNORE INTO source_segments(
                        id, source_id, ordinal, content, content_hash, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        segment_id,
                        source_id,
                        index,
                        segment_content,
                        sha256_bytes(segment_content.encode("utf-8")),
                        json.dumps({"legacyIndex": index}),
                    ),
                )
                memory_id = stable_id("memory", source_hash, str(index))
                if connection.execute(
                    "SELECT 1 FROM memory_items WHERE id = ?",
                    (memory_id,),
                ).fetchone():
                    continue
                version_id = stable_id("memver", memory_id, "1")
                importance = self._legacy_importance(str(record.get("state", "")))
                content = str(record.get("coreMemory", ""))
                connection.execute(
                    """
                    INSERT INTO memory_items(
                        id, kind, subject, lifecycle, importance, sensitivity,
                        current_version_id, created_at, updated_at, soft_deleted_at
                    ) VALUES (?, 'legacy', 'maya', 'active', ?, 'relational',
                              ?, ?, ?, NULL)
                    """,
                    (memory_id, importance, version_id, now, now),
                )
                connection.execute(
                    """
                    INSERT INTO memory_versions(
                        id, memory_id, version_no, content, confidence,
                        confidence_basis, legacy_json, created_by, created_at
                    ) VALUES (?, ?, 1, ?, ?, 'legacy_unverified', ?, 'legacy_import', ?)
                    """,
                    (
                        version_id,
                        memory_id,
                        content,
                        float(record.get("confidence", 0.0)),
                        json.dumps(record, ensure_ascii=False, sort_keys=True),
                        now,
                    ),
                )
                connection.execute(
                    "INSERT INTO memory_sources(memory_version_id, source_ref) VALUES (?, ?)",
                    (version_id, f"history:{source_id}#segment:{index}"),
                )
                connection.executemany(
                    "INSERT INTO memory_consent(memory_id, scope) VALUES (?, ?)",
                    [(memory_id, scope) for scope in LEGACY_MEMORY_SCOPES],
                )
                connection.execute(
                    "INSERT INTO memory_fts(memory_id, content) VALUES (?, ?)",
                    (memory_id, content),
                )
                connection.execute(
                    """
                    INSERT INTO memory_events(
                        id, memory_id, event_type, actor, metadata_json, created_at
                    ) VALUES (?, ?, 'legacy_imported', 'systems_engineer', ?, ?)
                    """,
                    (
                        new_id("mevent"),
                        memory_id,
                        json.dumps({"sourceHash": source_hash, "legacyIndex": index}),
                        now,
                    ),
                )
                inserted += 1
        return {
            "sourceId": source_id,
            "sourceSha256": source_hash,
            "records": len(records),
            "inserted": inserted,
        }

    def create(
        self,
        *,
        kind: str,
        subject: str,
        content: str,
        importance: str,
        confidence: float,
        confidence_basis: str,
        source_refs: list[str],
        consent_scopes: list[str] | None = None,
        sensitivity: str = "normal",
        claim_metadata: Mapping[str, Any] | None = None,
        lifecycle: str = "active",
        created_by: str = "maya",
    ) -> str:
        with self.database.transaction() as connection:
            memory_id, _ = self._create_in_transaction(
                connection,
                kind=kind,
                subject=subject,
                content=content,
                importance=importance,
                confidence=confidence,
                confidence_basis=confidence_basis,
                source_refs=source_refs,
                consent_scopes=consent_scopes,
                sensitivity=sensitivity,
                claim_metadata=claim_metadata,
                lifecycle=lifecycle,
                created_by=created_by,
            )
        return memory_id

    def _create_in_transaction(
        self,
        connection: Any,
        *,
        kind: str,
        subject: str,
        content: str,
        importance: str,
        confidence: float,
        confidence_basis: str,
        source_refs: Iterable[str],
        consent_scopes: Iterable[str] | None = None,
        sensitivity: str = "normal",
        claim_metadata: Mapping[str, Any] | None = None,
        lifecycle: str = "active",
        created_by: str = "maya",
        event_metadata: Mapping[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Create a memory inside a caller-owned transaction.

        Rolling intake uses this primitive so activating a candidate and recording
        its result are one atomic operation.
        """

        memory_content = str(content)
        if not memory_content.strip():
            raise ValueError("Memory content must be a non-empty string")
        normalized_confidence = float(confidence)
        if not 0 <= normalized_confidence <= 1:
            raise ValueError("Memory confidence must be between 0 and 1")
        if lifecycle not in {"candidate", "staged", "active", "superseded"}:
            raise ValueError(
                "New memory lifecycle must be candidate, staged, active, or superseded"
            )
        scopes = list(
            dict.fromkeys(
                str(scope).strip()
                for scope in (consent_scopes or DEFAULT_MEMORY_SCOPES)
                if str(scope).strip()
            )
        )
        if not scopes:
            raise ValueError("Memory requires at least one consent scope")
        metadata = dict(claim_metadata or {})
        memory_id = new_id("memory")
        version_id = stable_id("memver", memory_id, "1")
        now = utc_now()
        connection.execute(
            """
            INSERT INTO memory_items(
                id, kind, subject, lifecycle, importance, sensitivity,
                current_version_id, created_at, updated_at, soft_deleted_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                memory_id,
                str(kind),
                str(subject),
                lifecycle,
                str(importance),
                str(sensitivity),
                version_id,
                now,
                now,
            ),
        )
        connection.execute(
            """
            INSERT INTO memory_versions(
                id, memory_id, version_no, content, confidence,
                confidence_basis, claim_metadata_json, legacy_json,
                created_by, created_at
            ) VALUES (?, ?, 1, ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                version_id,
                memory_id,
                memory_content,
                normalized_confidence,
                str(confidence_basis),
                canonical_json(metadata),
                created_by,
                now,
            ),
        )
        normalized_sources = list(
            dict.fromkeys(
                str(source_ref).strip()
                for source_ref in source_refs
                if str(source_ref).strip()
            )
        )
        connection.executemany(
            "INSERT INTO memory_sources(memory_version_id, source_ref) VALUES (?, ?)",
            [(version_id, source_ref) for source_ref in normalized_sources],
        )
        connection.executemany(
            "INSERT INTO memory_consent(memory_id, scope) VALUES (?, ?)",
            [(memory_id, scope) for scope in scopes],
        )
        if lifecycle == "active":
            connection.execute(
                "INSERT INTO memory_fts(memory_id, content) VALUES (?, ?)",
                (memory_id, memory_content),
            )
        self._event(
            connection,
            memory_id,
            "created",
            created_by,
            {
                "memoryVersionId": version_id,
                **dict(event_metadata or {}),
            },
        )
        return memory_id, version_id

    def list(self, lifecycle: str | None = None) -> list[dict[str, Any]]:
        where = "" if lifecycle is None else "WHERE item.lifecycle = ?"
        parameters: tuple[Any, ...] = () if lifecycle is None else (lifecycle,)
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT item.*, version.content, version.confidence,
                       version.confidence_basis, version.claim_metadata_json,
                       version.legacy_json,
                       (
                           SELECT COUNT(*)
                           FROM memory_tread_events AS tread
                           WHERE tread.memory_version_id = item.current_version_id
                             AND tread.tread_kind = 'hygiene'
                       ) AS hygiene_tread,
                       (
                           SELECT COUNT(*)
                           FROM memory_tread_events AS tread
                           WHERE tread.memory_version_id = item.current_version_id
                             AND tread.tread_kind = 'conversation'
                       ) AS conversation_tread,
                       (
                           SELECT COUNT(*)
                           FROM memory_tread_events AS tread
                           WHERE tread.memory_version_id = item.current_version_id
                             AND tread.tread_kind = 'tool_read'
                       ) AS tool_read_tread,
                       COALESCE(
                           (
                               SELECT review.review_state
                               FROM memory_reviews AS review
                               WHERE review.memory_id = item.id
                                 AND review.memory_version_id = item.current_version_id
                               ORDER BY review.created_at DESC, review.rowid DESC
                               LIMIT 1
                           ),
                           'unreviewed'
                       ) AS review_state,
                       (
                           SELECT review.rationale
                           FROM memory_reviews AS review
                           WHERE review.memory_id = item.id
                             AND review.memory_version_id = item.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ) AS review_rationale,
                       (
                           SELECT review.reviewed_by
                           FROM memory_reviews AS review
                           WHERE review.memory_id = item.id
                             AND review.memory_version_id = item.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ) AS reviewed_by,
                       (
                           SELECT review.created_at
                           FROM memory_reviews AS review
                           WHERE review.memory_id = item.id
                             AND review.memory_version_id = item.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ) AS reviewed_at,
                       (
                           SELECT review.memory_version_id
                           FROM memory_reviews AS review
                           WHERE review.memory_id = item.id
                             AND review.memory_version_id = item.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ) AS reviewed_version_id,
                       COALESCE(GROUP_CONCAT(DISTINCT consent.scope), '') AS scopes
                FROM memory_items AS item
                JOIN memory_versions AS version ON version.id = item.current_version_id
                LEFT JOIN memory_consent AS consent ON consent.memory_id = item.id
                {where}
                GROUP BY item.id
                ORDER BY
                    CASE item.importance WHEN 'high-impact' THEN 0 ELSE 1 END,
                    item.updated_at DESC
                """,
                parameters,
            ).fetchall()
            result = []
            for row in rows:
                source_rows = connection.execute(
                    """
                    SELECT source_ref FROM memory_sources
                    WHERE memory_version_id = ?
                    ORDER BY source_ref
                    """,
                    (row["current_version_id"],),
                ).fetchall()
                result.append(self._row_to_dict(row, [item[0] for item in source_rows]))
            return result

    def update(
        self,
        memory_id: str,
        *,
        changes: dict[str, Any],
        source_refs: list[str],
        actor: str = "maya",
    ) -> str:
        self._validate_memory_changes(changes)
        with self.database.transaction() as connection:
            self._update_in_transaction(
                connection,
                memory_id,
                changes=changes,
                source_refs=source_refs,
                actor=actor,
            )
        return memory_id

    def validate_maintenance_batch(
        self,
        operations: Any,
    ) -> list[dict[str, Any]]:
        if not isinstance(operations, list) or not operations:
            raise ToolInputError(
                "memory_maintenance_batch requires a non-empty operations array",
                code="invalid_maintenance_operations",
                path="payload.operations",
                details={"expected": "a non-empty array of update, merge, or soft_delete"},
            )

        active_memories = {
            str(memory["id"]): memory for memory in self.list("active")
        }
        normalized: list[dict[str, Any]] = []
        affected_ids: set[str] = set()

        def require_active(
            memory_id: str,
            expected_version_id: str,
            label: str,
            *,
            version_field: str = "expectedVersionId",
        ) -> dict[str, Any]:
            memory = active_memories.get(memory_id)
            if memory is None:
                raise ToolInputError(
                    f"{label} must reference an active memory: {memory_id}",
                    code="inactive_memory",
                    path=label,
                    details={"memoryId": memory_id},
                )
            current_version_id = str(memory["currentVersionId"])
            if expected_version_id != current_version_id:
                raise ToolInputError(
                    f"{label} is stale for {memory_id}: expected "
                    f"{expected_version_id}, current {current_version_id}",
                    code="stale_memory_version",
                    path=f"{label}.{version_field}",
                    details={
                        "memoryId": memory_id,
                        "suppliedVersionId": expected_version_id,
                        "currentVersionId": current_version_id,
                        "repair": (
                            f"Replace {version_field} with currentVersionId exactly; "
                            "do not resend any batch that already staged."
                        ),
                    },
                )
            return memory

        def claim(memory_id: str, label: str) -> None:
            if memory_id in affected_ids:
                raise ToolInputError(
                    f"{label} targets memory {memory_id} more than once in the batch",
                    code="duplicate_maintenance_target",
                    path=label,
                    details={
                        "memoryId": memory_id,
                        "repair": (
                            "Each memory may appear only once. Put every absorbed "
                            "memory for one survivor into that merge's sourceMemories[]."
                        ),
                    },
                )
            affected_ids.add(memory_id)

        for index, raw_operation in enumerate(operations):
            label = f"operations[{index}]"
            if not isinstance(raw_operation, dict):
                raise ToolInputError(
                    f"{label} must be an object",
                    code="invalid_maintenance_operation",
                    path=label,
                )
            action = str(raw_operation.get("action") or "").strip()
            rationale = str(raw_operation.get("rationale") or "").strip()
            if len(rationale) < 3:
                raise ToolInputError(
                    f"{label}.rationale must be at least 3 characters",
                    code="invalid_maintenance_rationale",
                    path=f"{label}.rationale",
                )

            if action == "update":
                allowed = {
                    "action",
                    "memoryId",
                    "expectedVersionId",
                    "changes",
                    "rationale",
                }
                self._reject_unknown_maintenance_fields(raw_operation, allowed, label)
                memory_id = str(raw_operation.get("memoryId") or "").strip()
                expected_version_id = str(
                    raw_operation.get("expectedVersionId") or ""
                ).strip()
                require_active(memory_id, expected_version_id, label)
                claim(memory_id, label)
                changes = raw_operation.get("changes")
                if not isinstance(changes, dict):
                    raise ToolInputError(
                        f"{label}.changes must be an object",
                        code="invalid_maintenance_changes",
                        path=f"{label}.changes",
                    )
                self._validate_memory_changes(changes)
                normalized.append(
                    {
                        "action": action,
                        "memoryId": memory_id,
                        "expectedVersionId": expected_version_id,
                        "changes": dict(changes),
                        "rationale": rationale,
                    }
                )
                continue

            if action == "soft_delete":
                allowed = {
                    "action",
                    "memoryId",
                    "expectedVersionId",
                    "rationale",
                }
                self._reject_unknown_maintenance_fields(raw_operation, allowed, label)
                memory_id = str(raw_operation.get("memoryId") or "").strip()
                expected_version_id = str(
                    raw_operation.get("expectedVersionId") or ""
                ).strip()
                require_active(memory_id, expected_version_id, label)
                claim(memory_id, label)
                normalized.append(
                    {
                        "action": action,
                        "memoryId": memory_id,
                        "expectedVersionId": expected_version_id,
                        "rationale": rationale,
                    }
                )
                continue

            if action == "merge":
                allowed = {
                    "action",
                    "survivorMemoryId",
                    "expectedSurvivorVersionId",
                    "sourceMemories",
                    "changes",
                    "rationale",
                }
                self._reject_unknown_maintenance_fields(raw_operation, allowed, label)
                survivor_id = str(
                    raw_operation.get("survivorMemoryId") or ""
                ).strip()
                survivor_version_id = str(
                    raw_operation.get("expectedSurvivorVersionId") or ""
                ).strip()
                require_active(
                    survivor_id,
                    survivor_version_id,
                    label,
                    version_field="expectedSurvivorVersionId",
                )
                claim(survivor_id, label)
                changes = raw_operation.get("changes")
                if not isinstance(changes, dict):
                    raise ToolInputError(
                        f"{label}.changes must be an object",
                        code="invalid_maintenance_changes",
                        path=f"{label}.changes",
                    )
                self._validate_memory_changes(changes)
                if "content" not in changes:
                    raise ToolInputError(
                        f"{label}.changes.content is required for a merge",
                        code="missing_merge_content",
                        path=f"{label}.changes.content",
                    )
                source_memories = raw_operation.get("sourceMemories")
                if not isinstance(source_memories, list) or not source_memories:
                    raise ToolInputError(
                        f"{label}.sourceMemories must contain at least one memory",
                        code="missing_merge_sources",
                        path=f"{label}.sourceMemories",
                        details={
                            "expectedShape": [
                                {
                                    "memoryId": "memory_...",
                                    "expectedVersionId": "memver_...",
                                }
                            ]
                        },
                    )
                normalized_sources: list[dict[str, str]] = []
                for source_index, raw_source in enumerate(source_memories):
                    source_label = f"{label}.sourceMemories[{source_index}]"
                    if not isinstance(raw_source, dict):
                        raise ToolInputError(
                            f"{source_label} must be an object",
                            code="invalid_merge_source",
                            path=source_label,
                        )
                    self._reject_unknown_maintenance_fields(
                        raw_source,
                        {"memoryId", "expectedVersionId"},
                        source_label,
                    )
                    source_id = str(raw_source.get("memoryId") or "").strip()
                    source_version_id = str(
                        raw_source.get("expectedVersionId") or ""
                    ).strip()
                    require_active(source_id, source_version_id, source_label)
                    claim(source_id, source_label)
                    normalized_sources.append(
                        {
                            "memoryId": source_id,
                            "expectedVersionId": source_version_id,
                        }
                    )
                normalized.append(
                    {
                        "action": action,
                        "survivorMemoryId": survivor_id,
                        "expectedSurvivorVersionId": survivor_version_id,
                        "sourceMemories": normalized_sources,
                        "changes": dict(changes),
                        "rationale": rationale,
                    }
                )
                continue

            raise ToolInputError(
                f"{label}.action must be update, merge, or soft_delete",
                code="invalid_maintenance_action",
                path=f"{label}.action",
                details={"allowedValues": ["update", "merge", "soft_delete"]},
            )

        if len(affected_ids) > MAX_MEMORY_MAINTENANCE_BATCH_MEMORIES:
            raise ToolInputError(
                "memory_maintenance_batch may affect at most "
                f"{MAX_MEMORY_MAINTENANCE_BATCH_MEMORIES} distinct memories",
                code="maintenance_batch_too_large",
                path="payload.operations",
                details={
                    "affectedMemoryCount": len(affected_ids),
                    "maximumAffectedMemories": MAX_MEMORY_MAINTENANCE_BATCH_MEMORIES,
                    "repair": (
                        "Split the approved plan into disjoint batches; never resend "
                        "a batch that already staged."
                    ),
                },
            )

        unaffected_candidates = [
            memory
            for memory_id, memory in active_memories.items()
            if memory_id not in affected_ids
        ]
        planned_candidates: dict[str, dict[str, Any]] = {}
        for operation in normalized:
            if operation["action"] == "soft_delete":
                continue
            changes = operation["changes"]
            memory_id = str(
                operation.get("memoryId") or operation["survivorMemoryId"]
            )
            source_refs = list(active_memories[memory_id].get("sourceRefs") or [])
            if operation["action"] == "merge":
                for source in operation["sourceMemories"]:
                    source_memory = active_memories[source["memoryId"]]
                    source_refs.extend(source_memory.get("sourceRefs") or [])
                    source_refs.append(f"memory:{source['memoryId']}")
            planned_candidates[memory_id] = {
                "id": memory_id,
                "content": str(
                    changes.get("content", active_memories[memory_id]["content"])
                ),
                "sourceRefs": source_refs,
            }

        for operation in normalized:
            if (
                operation["action"] == "soft_delete"
                or "content" not in operation["changes"]
            ):
                continue
            changes = operation["changes"]
            memory_id = str(
                operation.get("memoryId") or operation["survivorMemoryId"]
            )
            planned = planned_candidates[memory_id]
            duplicate = find_memory_duplicate(
                str(changes["content"]),
                [
                    *unaffected_candidates,
                    *(
                        candidate
                        for candidate_id, candidate in planned_candidates.items()
                        if candidate_id != memory_id
                    ),
                ],
                source_refs=planned["sourceRefs"],
            )
            if duplicate is not None:
                duplicate_id = str(
                    duplicate.get("id")
                    or duplicate.get("revisionId")
                    or "existing memory"
                )
                raise ToolInputError(
                    f"Maintenance output for {memory_id} duplicates {duplicate_id}",
                    code="duplicate_maintenance_output",
                    path="payload.operations",
                    details={
                        "memoryId": memory_id,
                        "duplicateMemoryId": duplicate_id,
                    },
                )
        return normalized

    def apply_maintenance_batch(
        self,
        operations: Any,
        *,
        source_refs: list[str],
        actor: str = "maya",
    ) -> dict[str, Any]:
        normalized = self.validate_maintenance_batch(operations)
        expected_versions: dict[str, str] = {}
        for operation in normalized:
            if operation["action"] in {"update", "soft_delete"}:
                expected_versions[operation["memoryId"]] = operation[
                    "expectedVersionId"
                ]
            else:
                expected_versions[operation["survivorMemoryId"]] = operation[
                    "expectedSurvivorVersionId"
                ]
                expected_versions.update(
                    {
                        source["memoryId"]: source["expectedVersionId"]
                        for source in operation["sourceMemories"]
                    }
                )

        updated: list[str] = []
        merged: list[dict[str, Any]] = []
        soft_deleted: list[str] = []
        with self.database.transaction() as connection:
            placeholders = ",".join("?" for _ in expected_versions)
            rows = connection.execute(
                f"""
                SELECT id, current_version_id, lifecycle
                FROM memory_items
                WHERE id IN ({placeholders})
                """,
                tuple(expected_versions),
            ).fetchall()
            current = {str(row["id"]): row for row in rows}
            for memory_id, expected_version_id in expected_versions.items():
                row = current.get(memory_id)
                if row is None or row["lifecycle"] != "active":
                    raise ValueError(
                        f"Maintenance target is no longer active: {memory_id}"
                    )
                if str(row["current_version_id"]) != expected_version_id:
                    raise ValueError(
                        f"Maintenance target became stale: {memory_id} expected "
                        f"{expected_version_id}, current {row['current_version_id']}"
                    )

            for operation in normalized:
                action = operation["action"]
                operation_refs = [
                    *source_refs,
                    f"maintenance-action:{action}",
                ]
                if action == "update":
                    self._update_in_transaction(
                        connection,
                        operation["memoryId"],
                        changes=operation["changes"],
                        source_refs=operation_refs,
                        actor=actor,
                        event_metadata={"rationale": operation["rationale"]},
                    )
                    updated.append(operation["memoryId"])
                    continue
                if action == "soft_delete":
                    self._soft_delete_in_transaction(
                        connection,
                        operation["memoryId"],
                        actor=actor,
                        metadata={
                            "rationale": operation["rationale"],
                            "sourceRefs": operation_refs,
                        },
                    )
                    soft_deleted.append(operation["memoryId"])
                    continue

                survivor_id = operation["survivorMemoryId"]
                source_ids = [
                    source["memoryId"] for source in operation["sourceMemories"]
                ]
                merged_source_refs = [
                    f"memory:{source_id}" for source_id in source_ids
                ]
                for source_id in source_ids:
                    source_version_id = expected_versions[source_id]
                    rows = connection.execute(
                        """
                        SELECT source_ref
                        FROM memory_sources
                        WHERE memory_version_id = ?
                        """,
                        (source_version_id,),
                    ).fetchall()
                    merged_source_refs.extend(str(row[0]) for row in rows)
                self._update_in_transaction(
                    connection,
                    survivor_id,
                    changes=operation["changes"],
                    source_refs=[
                        *operation_refs,
                        *merged_source_refs,
                    ],
                    actor=actor,
                    event_metadata={
                        "rationale": operation["rationale"],
                        "mergedMemoryIds": source_ids,
                    },
                )
                for source_id in source_ids:
                    self._soft_delete_in_transaction(
                        connection,
                        source_id,
                        actor=actor,
                        metadata={
                            "rationale": operation["rationale"],
                            "mergedIntoMemoryId": survivor_id,
                            "sourceRefs": operation_refs,
                        },
                    )
                    soft_deleted.append(source_id)
                merged.append(
                    {
                        "survivorMemoryId": survivor_id,
                        "absorbedMemoryIds": source_ids,
                    }
                )

        return {
            "updatedMemoryIds": updated,
            "merges": merged,
            "softDeletedMemoryIds": soft_deleted,
            "affectedMemoryIds": list(expected_versions),
        }

    @staticmethod
    def _reject_unknown_maintenance_fields(
        value: dict[str, Any],
        allowed: set[str],
        label: str,
    ) -> None:
        unknown = set(value) - allowed
        if unknown:
            action = str(value.get("action") or "")
            details: dict[str, Any] = {
                "action": action or None,
                "unsupportedFields": sorted(unknown),
                "allowedFields": sorted(allowed),
            }
            if action == "merge":
                details["expectedShape"] = {
                    "action": "merge",
                    "survivorMemoryId": "memory_...",
                    "expectedSurvivorVersionId": "memver_...",
                    "sourceMemories": [
                        {
                            "memoryId": "memory_...",
                            "expectedVersionId": "memver_...",
                        }
                    ],
                    "changes": {"content": "consolidated memory text"},
                    "rationale": "why these memories should be merged",
                }
                details["repair"] = (
                    "For merge, memoryId and expectedVersionId belong inside "
                    "sourceMemories[], not at the operation's top level."
                )
            raise ToolInputError(
                f"{label} has unsupported fields: " + ", ".join(sorted(unknown)),
                code="unsupported_maintenance_fields",
                path=label,
                details=details,
            )

    @staticmethod
    def _validate_memory_changes(changes: dict[str, Any]) -> None:
        unknown = set(changes) - MEMORY_MUTABLE_FIELDS
        if unknown:
            raise ValueError(
                "Memory updates cannot change governance or consent fields: "
                + ", ".join(sorted(unknown))
            )
        if not changes:
            raise ValueError("memory_update requires at least one changed field")
        if "content" in changes:
            content = changes["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Memory content must be a non-empty string")
        if "confidence" in changes:
            try:
                confidence = float(changes["confidence"])
            except (TypeError, ValueError) as error:
                raise ValueError("Memory confidence must be a number") from error
            if not 0 <= confidence <= 1:
                raise ValueError("Memory confidence must be between 0 and 1")
        if "claimMetadata" in changes and not isinstance(
            changes["claimMetadata"],
            Mapping,
        ):
            raise ValueError("Memory claimMetadata must be an object")

    def _update_in_transaction(
        self,
        connection: Any,
        memory_id: str,
        *,
        changes: dict[str, Any],
        source_refs: Iterable[str],
        actor: str,
        event_metadata: Mapping[str, Any] | None = None,
    ) -> str:
        current = connection.execute(
            """
            SELECT item.*, version.version_no, version.content, version.confidence,
                   version.confidence_basis, version.claim_metadata_json
            FROM memory_items AS item
            JOIN memory_versions AS version ON version.id = item.current_version_id
            WHERE item.id = ? AND item.lifecycle != 'purged'
            """,
            (memory_id,),
        ).fetchone()
        if current is None:
            raise KeyError(memory_id)
        latest_version_no = connection.execute(
            """
            SELECT COALESCE(MAX(version_no), 0)
            FROM memory_versions
            WHERE memory_id = ?
            """,
            (memory_id,),
        ).fetchone()[0]
        # Rollback reactivates an earlier immutable version; it never deletes the
        # superseded branch. Continue after the highest retained sequence number
        # so the memory can evolve again without colliding with that history.
        version_no = int(latest_version_no) + 1
        content = str(changes.get("content", current["content"]))
        confidence = float(changes.get("confidence", current["confidence"]))
        if not 0 <= confidence <= 1:
            raise ValueError("Memory confidence must be between 0 and 1")
        confidence_basis = str(
            changes.get("confidenceBasis", current["confidence_basis"])
        )
        claim_metadata_value = changes.get("claimMetadata")
        if claim_metadata_value is None:
            claim_metadata_json = str(current["claim_metadata_json"] or "{}")
        elif not isinstance(claim_metadata_value, Mapping):
            raise ValueError("Memory claimMetadata must be an object")
        else:
            claim_metadata_json = canonical_json(dict(claim_metadata_value))
        prior_sources = connection.execute(
            """
            SELECT source_ref
            FROM memory_sources
            WHERE memory_version_id = ?
            """,
            (current["current_version_id"],),
        ).fetchall()
        lineage = sorted(
            {
                *(str(row[0]) for row in prior_sources),
                *(str(source_ref) for source_ref in source_refs),
            }
        )
        version_id = stable_id(
            "memver",
            memory_id,
            str(version_no),
            sha256_bytes(content.encode("utf-8")),
        )
        now = utc_now()
        connection.execute(
            """
            INSERT INTO memory_versions(
                id, memory_id, version_no, content, confidence,
                confidence_basis, claim_metadata_json, legacy_json,
                created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                version_id,
                memory_id,
                version_no,
                content,
                confidence,
                confidence_basis,
                claim_metadata_json,
                actor,
                now,
            ),
        )
        connection.executemany(
            "INSERT INTO memory_sources(memory_version_id, source_ref) VALUES (?, ?)",
            [(version_id, source_ref) for source_ref in lineage],
        )
        connection.execute(
            """
            UPDATE memory_items
            SET kind = ?, subject = ?, importance = ?, current_version_id = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                str(changes.get("kind", current["kind"])),
                str(changes.get("subject", current["subject"])),
                str(changes.get("importance", current["importance"])),
                version_id,
                now,
                memory_id,
            ),
        )
        connection.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
        if current["lifecycle"] == "active":
            connection.execute(
                "INSERT INTO memory_fts(memory_id, content) VALUES (?, ?)",
                (memory_id, content),
            )
        metadata = {
            "version": version_no,
            "changedFields": sorted(changes),
            **dict(event_metadata or {}),
        }
        self._event(
            connection,
            memory_id,
            "updated",
            actor,
            metadata,
        )
        return version_id

    def _soft_delete_in_transaction(
        self,
        connection: Any,
        memory_id: str,
        *,
        actor: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        now = utc_now()
        changed = connection.execute(
            """
            UPDATE memory_items
            SET lifecycle = 'soft_deleted', soft_deleted_at = ?, updated_at = ?
            WHERE id = ? AND lifecycle = 'active'
            """,
            (now, now, memory_id),
        ).rowcount
        if not changed:
            raise KeyError(memory_id)
        connection.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
        self._event(
            connection,
            memory_id,
            "soft_deleted",
            actor,
            dict(metadata or {}),
        )

    def _restore_in_transaction(
        self,
        connection: Any,
        memory_id: str,
        *,
        actor: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Restore a soft-deleted memory inside a caller-owned transaction."""

        now = utc_now()
        row = connection.execute(
            """
            SELECT version.content
            FROM memory_items AS item
            JOIN memory_versions AS version ON version.id = item.current_version_id
            WHERE item.id = ? AND item.lifecycle = 'soft_deleted'
            """,
            (memory_id,),
        ).fetchone()
        if row is None:
            raise KeyError(memory_id)
        connection.execute(
            """
            UPDATE memory_items
            SET lifecycle = 'active', soft_deleted_at = NULL, updated_at = ?
            WHERE id = ?
            """,
            (now, memory_id),
        )
        connection.execute(
            "INSERT INTO memory_fts(memory_id, content) VALUES (?, ?)",
            (memory_id, row["content"]),
        )
        self._event(
            connection,
            memory_id,
            "restored",
            actor,
            dict(metadata or {}),
        )

    def search(self, query: str, limit: int = 24) -> list[dict[str, Any]]:
        tokens = self._lexical_tokens(query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{token}"' for token in tokens[:12])
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT item.*, version.content, version.confidence,
                       version.confidence_basis, version.claim_metadata_json,
                       version.legacy_json,
                       (
                           SELECT COUNT(*)
                           FROM memory_tread_events AS tread
                           WHERE tread.memory_version_id = item.current_version_id
                             AND tread.tread_kind = 'hygiene'
                       ) AS hygiene_tread,
                       (
                           SELECT COUNT(*)
                           FROM memory_tread_events AS tread
                           WHERE tread.memory_version_id = item.current_version_id
                             AND tread.tread_kind = 'conversation'
                       ) AS conversation_tread,
                       (
                           SELECT COUNT(*)
                           FROM memory_tread_events AS tread
                           WHERE tread.memory_version_id = item.current_version_id
                             AND tread.tread_kind = 'tool_read'
                       ) AS tool_read_tread,
                       COALESCE(
                           (
                               SELECT review.review_state
                               FROM memory_reviews AS review
                               WHERE review.memory_id = item.id
                                 AND review.memory_version_id = item.current_version_id
                               ORDER BY review.created_at DESC, review.rowid DESC
                               LIMIT 1
                           ),
                           'unreviewed'
                       ) AS review_state,
                       (
                           SELECT review.rationale
                           FROM memory_reviews AS review
                           WHERE review.memory_id = item.id
                             AND review.memory_version_id = item.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ) AS review_rationale,
                       (
                           SELECT review.reviewed_by
                           FROM memory_reviews AS review
                           WHERE review.memory_id = item.id
                             AND review.memory_version_id = item.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ) AS reviewed_by,
                       (
                           SELECT review.created_at
                           FROM memory_reviews AS review
                           WHERE review.memory_id = item.id
                             AND review.memory_version_id = item.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ) AS reviewed_at,
                       (
                           SELECT review.memory_version_id
                           FROM memory_reviews AS review
                           WHERE review.memory_id = item.id
                             AND review.memory_version_id = item.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ) AS reviewed_version_id,
                       bm25(memory_fts) AS relevance,
                       COALESCE(
                           (
                               SELECT GROUP_CONCAT(DISTINCT consent.scope)
                               FROM memory_consent AS consent
                               WHERE consent.memory_id = item.id
                           ),
                           ''
                       ) AS scopes
                FROM memory_fts
                JOIN memory_items AS item ON item.id = memory_fts.memory_id
                JOIN memory_versions AS version ON version.id = item.current_version_id
                WHERE memory_fts MATCH ? AND item.lifecycle = 'active'
                ORDER BY relevance
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
            result = []
            for row in rows:
                source_rows = connection.execute(
                    "SELECT source_ref FROM memory_sources WHERE memory_version_id = ?",
                    (row["current_version_id"],),
                ).fetchall()
                result.append(self._row_to_dict(row, [item[0] for item in source_rows]))
            return result

    def soft_delete(self, memory_id: str, actor: str = "maya") -> None:
        now = utc_now()
        with self.database.transaction() as connection:
            changed = connection.execute(
                """
                UPDATE memory_items
                SET lifecycle = 'soft_deleted', soft_deleted_at = ?, updated_at = ?
                WHERE id = ? AND lifecycle != 'purged'
                """,
                (now, now, memory_id),
            ).rowcount
            if not changed:
                raise KeyError(memory_id)
            connection.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
            self._event(connection, memory_id, "soft_deleted", actor, {})

    def restore(self, memory_id: str, actor: str = "maya") -> None:
        with self.database.transaction() as connection:
            self._restore_in_transaction(
                connection,
                memory_id,
                actor=actor,
            )

    def purge(self, memory_id: str, actor: str = "user") -> None:
        now = utc_now()
        with self.database.transaction() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM memory_items
                WHERE id = ? AND lifecycle = 'soft_deleted'
                """,
                (memory_id,),
            ).fetchone()
            if row is None:
                raise KeyError(memory_id)
            connection.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
            connection.execute("DELETE FROM memory_items WHERE id = ?", (memory_id,))
            connection.execute(
                """
                INSERT INTO memory_events(
                    id, memory_id, event_type, actor, metadata_json, created_at
                ) VALUES (?, ?, 'purged', ?, '{}', ?)
                """,
                (new_id("mevent"), memory_id, actor, now),
            )

    def purge_all_soft_deleted(self, actor: str = "user") -> int:
        now = utc_now()
        with self.database.transaction() as connection:
            rows = connection.execute(
                """
                SELECT id FROM memory_items
                WHERE lifecycle = 'soft_deleted'
                ORDER BY soft_deleted_at, id
                """
            ).fetchall()
            memory_ids = [str(row["id"]) for row in rows]
            connection.executemany(
                "DELETE FROM memory_fts WHERE memory_id = ?",
                [(memory_id,) for memory_id in memory_ids],
            )
            connection.executemany(
                "DELETE FROM memory_items WHERE id = ?",
                [(memory_id,) for memory_id in memory_ids],
            )
            connection.executemany(
                """
                INSERT INTO memory_events(
                    id, memory_id, event_type, actor, metadata_json, created_at
                ) VALUES (?, ?, 'purged', ?, '{"batch":true}', ?)
                """,
                [
                    (new_id("mevent"), memory_id, actor, now)
                    for memory_id in memory_ids
                ],
            )
        return len(memory_ids)

    def eligible_for_context(self, query: str, exact_limit: int = 12) -> dict[str, Any]:
        """Build a relevance-earned prompt bundle; corpus size never implies inclusion."""

        total_limit = min(MEMORY_CONTEXT_LIMIT, max(0, int(exact_limit)))
        if total_limit < 1 or not self._has_retrieval_signal(query):
            return self._empty_context()

        eligible = [
            memory
            for memory in self.list("active")
            if self._is_context_eligible(memory)
        ]
        eligible_by_id = {str(memory["id"]): memory for memory in eligible}
        if not eligible_by_id:
            return self._empty_context()

        lane_limit = max(24, total_limit * 3)
        lexical = [
            memory
            for memory in self.search(query, lane_limit)
            if str(memory["id"]) in eligible_by_id
        ]
        semantic = self._semantic_matches(
            query,
            eligible,
            limit=lane_limit,
        )
        aliases = self._alias_matches(query, eligible_by_id, limit=lane_limit)

        lane_ranks: dict[str, dict[str, int]] = {}
        fused_scores: dict[str, float] = {}

        def add_lane(
            lane: str,
            ranked_ids: Iterable[str],
            weight: float,
        ) -> None:
            seen: set[str] = set()
            for rank, memory_id in enumerate(ranked_ids, start=1):
                if memory_id in seen or memory_id not in eligible_by_id:
                    continue
                seen.add(memory_id)
                lane_ranks.setdefault(memory_id, {})[lane] = rank
                fused_scores[memory_id] = fused_scores.get(memory_id, 0.0) + (
                    weight / (RRF_K + rank)
                )

        add_lane("lexical", (str(memory["id"]) for memory in lexical), 1.0)
        add_lane(
            "semantic",
            (str(match["memoryId"]) for match in semantic),
            0.8,
        )
        add_lane(
            "alias",
            (str(match["memoryId"]) for match in aliases),
            1.3,
        )

        semantic_scores = {
            str(match["memoryId"]): float(match.get("score") or 0.0)
            for match in semantic
        }
        ranked_ids = sorted(
            fused_scores,
            key=lambda memory_id: (
                -fused_scores[memory_id],
                eligible_by_id[memory_id].get("reviewState") != "accepted",
                eligible_by_id[memory_id].get("importance") != "high-impact",
                -float(eligible_by_id[memory_id].get("confidence") or 0.0),
                str(eligible_by_id[memory_id].get("updatedAt") or ""),
                memory_id,
            ),
        )

        direct_cap = min(GRAPH_SEED_LIMIT, total_limit)
        direct: list[Mapping[str, Any]] = []
        direct_ids: set[str] = set()
        unreviewed_count = 0
        semantic_only_count = 0
        estimated_tokens = 0
        for memory_id in ranked_ids:
            if len(direct) >= direct_cap:
                break
            memory = eligible_by_id[memory_id]
            lanes = set(lane_ranks.get(memory_id, {}))
            # Aliases resolve references; they do not make every ABOUT attachment
            # independently relevant.
            if lanes == {"alias"}:
                continue
            semantic_only = lanes == {"semantic"}
            if semantic_only:
                if semantic_only_count >= SEMANTIC_ONLY_LIMIT:
                    continue
                if semantic_scores.get(memory_id, 0.0) < SEMANTIC_ONLY_MIN_SCORE:
                    continue
            if (
                memory.get("reviewState") == "unreviewed"
                and unreviewed_count >= MEMORY_UNREVIEWED_LIMIT
            ):
                continue
            if any(
                memory_contents_are_duplicate(
                    str(memory.get("content") or ""),
                    str(selected.get("content") or ""),
                    candidate_source_refs=memory.get("sourceRefs") or (),
                    existing_source_refs=selected.get("sourceRefs") or (),
                )
                for selected in direct
            ):
                continue
            memory_tokens = self._estimate_prompt_memory_tokens(memory)
            if estimated_tokens + memory_tokens > MEMORY_CONTEXT_TOKEN_LIMIT:
                continue
            direct.append(memory)
            direct_ids.add(memory_id)
            estimated_tokens += memory_tokens
            if semantic_only:
                semantic_only_count += 1
            if memory.get("reviewState") == "unreviewed":
                unreviewed_count += 1

        graph_seed_ids = [
            str(memory["id"])
            for memory in direct
            if memory.get("reviewState") == "accepted"
        ]
        related, relation_paths = self._graph_context_neighbors(
            graph_seed_ids,
            eligible_by_id,
        )
        graph_related: list[Mapping[str, Any]] = []
        graph_related_ids: list[str] = []
        related_cap = min(GRAPH_RELATED_MEMORY_LIMIT, total_limit - len(direct))
        for memory in related:
            if len(graph_related) >= related_cap:
                break
            memory_id = str(memory["id"])
            if memory_id in direct_ids or memory.get("reviewState") != "accepted":
                continue
            if any(
                memory_contents_are_duplicate(
                    str(memory.get("content") or ""),
                    str(selected.get("content") or ""),
                    candidate_source_refs=memory.get("sourceRefs") or (),
                    existing_source_refs=selected.get("sourceRefs") or (),
                )
                for selected in [*direct, *graph_related]
            ):
                continue
            memory_tokens = self._estimate_prompt_memory_tokens(memory)
            if estimated_tokens + memory_tokens > MEMORY_CONTEXT_TOKEN_LIMIT:
                continue
            graph_related.append(memory)
            graph_related_ids.append(memory_id)
            estimated_tokens += memory_tokens

        exact = [*direct, *graph_related]
        selected_ids = {str(memory["id"]) for memory in exact}
        relation_paths = [
            path
            for path in relation_paths
            if path["sourceMemoryId"] in selected_ids
            and path["targetMemoryId"] in selected_ids
        ][:GRAPH_RELATION_PATH_LIMIT]
        bounded_paths: list[dict[str, Any]] = []
        for path in relation_paths:
            path_tokens = self._estimate_tokens(path)
            if estimated_tokens + path_tokens > MEMORY_CONTEXT_TOKEN_LIMIT:
                break
            bounded_paths.append(path)
            estimated_tokens += path_tokens
        relation_paths = bounded_paths

        digest = [
            {
                "id": item["id"],
                "kind": item["kind"],
                "subject": item["subject"],
                "importance": item["importance"],
                "reviewState": item["reviewState"],
                "summary": item["content"][:240],
            }
            for item in exact
        ]
        return {
            "digest": digest,
            "exact": exact,
            "relations": relation_paths,
            "retrieval": {
                "hopLimit": GRAPH_HOP_LIMIT,
                "totalLimit": total_limit,
                "directLimit": direct_cap,
                "relatedLimit": related_cap,
                "tokenLimit": MEMORY_CONTEXT_TOKEN_LIMIT,
                "estimatedTokens": estimated_tokens,
                "seedMemoryIds": [str(memory["id"]) for memory in direct],
                "graphRelatedMemoryIds": graph_related_ids,
                "lexicalMemoryIds": [str(memory["id"]) for memory in lexical],
                "semanticMemoryIds": [
                    str(match["memoryId"]) for match in semantic
                ],
                "aliasMemoryIds": [str(match["memoryId"]) for match in aliases],
                "laneRanks": {
                    memory_id: lane_ranks[memory_id]
                    for memory_id in selected_ids
                    if memory_id in lane_ranks
                },
            },
        }

    def _graph_context_neighbors(
        self,
        seed_memory_ids: list[str],
        eligible_by_id: Mapping[str, Mapping[str, Any]],
    ) -> tuple[list[Mapping[str, Any]], list[dict[str, Any]]]:
        """Return bounded one-hop neighbors after independently checking both memories."""

        seeds = list(dict.fromkeys(seed_memory_ids))[:GRAPH_SEED_LIMIT]
        if not seeds:
            return [], []
        placeholders = ", ".join("?" for _ in seeds)
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT edge_id, source_memory_id, target_memory_id,
                       relation_type, confidence
                FROM memory_graph_retrieval_edges
                WHERE source_memory_id IN ({placeholders})
                   OR target_memory_id IN ({placeholders})
                ORDER BY confidence DESC, relation_type, edge_id
                LIMIT ?
                """,
                (*seeds, *seeds, GRAPH_RELATION_PATH_LIMIT),
            ).fetchall()

        seed_set = set(seeds)
        related: list[Mapping[str, Any]] = []
        related_ids: set[str] = set()
        relation_paths: list[dict[str, Any]] = []
        per_seed_count: dict[str, int] = {}
        for row in rows:
            source_memory_id = str(row["source_memory_id"])
            target_memory_id = str(row["target_memory_id"])
            if source_memory_id == target_memory_id:
                continue
            source = eligible_by_id.get(source_memory_id)
            target = eligible_by_id.get(target_memory_id)
            if (
                source is None
                or target is None
                or not self._is_context_eligible(source)
                or not self._is_context_eligible(target)
            ):
                continue
            if (
                source_memory_id not in seed_set
                and target_memory_id not in seed_set
            ):
                continue

            relation_paths.append(
                {
                    "edgeId": str(row["edge_id"]),
                    "sourceMemoryId": source_memory_id,
                    "targetMemoryId": target_memory_id,
                    "relationType": str(row["relation_type"]),
                    "confidence": float(row["confidence"]),
                }
            )
            neighbor_id = (
                target_memory_id
                if source_memory_id in seed_set
                else source_memory_id
            )
            seed_id = (
                source_memory_id
                if source_memory_id in seed_set
                else target_memory_id
            )
            if neighbor_id in seed_set or neighbor_id in related_ids:
                continue
            if eligible_by_id[neighbor_id].get("reviewState") != "accepted":
                continue
            if per_seed_count.get(seed_id, 0) >= 2:
                continue
            related.append(eligible_by_id[neighbor_id])
            related_ids.add(neighbor_id)
            per_seed_count[seed_id] = per_seed_count.get(seed_id, 0) + 1
            if len(related) >= GRAPH_RELATED_MEMORY_LIMIT:
                break
        return related, relation_paths

    def _semantic_matches(
        self,
        query: str,
        eligible: list[Mapping[str, Any]],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        if self.embeddings is None:
            return []
        try:
            raw_matches = self.embeddings.rank(query, eligible, limit=limit)
        except Exception:
            return []
        matches: list[dict[str, Any]] = []
        eligible_versions = {
            (str(memory["id"]), str(memory.get("currentVersionId") or ""))
            for memory in eligible
        }
        for raw in raw_matches or []:
            if not isinstance(raw, Mapping):
                continue
            memory_id = str(
                raw.get("memoryId") or raw.get("memory_id") or ""
            )
            version_id = str(
                raw.get("memoryVersionId")
                or raw.get("memory_version_id")
                or ""
            )
            if (memory_id, version_id) not in eligible_versions:
                continue
            try:
                score = float(raw.get("score") or 0.0)
            except (TypeError, ValueError):
                continue
            matches.append(
                {
                    "memoryId": memory_id,
                    "memoryVersionId": version_id,
                    "score": score,
                }
            )
            if len(matches) >= limit:
                break
        return matches

    def _alias_matches(
        self,
        query: str,
        eligible_by_id: Mapping[str, Mapping[str, Any]],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        normalized_query = f" {normalize_memory_content(query)} "
        try:
            with self.database.connect() as connection:
                rows = connection.execute(
                    """
                    SELECT *
                    FROM memory_graph_retrieval_aliases
                    ORDER BY alias_confidence DESC, about_confidence DESC,
                             entity_node_id, memory_id
                    """
                ).fetchall()
        except Exception:
            return []

        matches: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        per_entity: dict[str, int] = {}
        for row in rows:
            keys = set(row.keys())
            alias_text = str(
                row["normalized_alias"]
                if "normalized_alias" in keys
                else row["alias_text"]
            )
            normalized_alias = normalize_memory_content(alias_text)
            if (
                not normalized_alias
                or normalized_alias in GENERIC_ALIASES
                or f" {normalized_alias} " not in normalized_query
            ):
                continue
            memory_id = str(row["memory_id"])
            entity_id = str(row["entity_node_id"])
            if memory_id not in eligible_by_id:
                continue
            dedupe_key = (entity_id, memory_id)
            if dedupe_key in seen or per_entity.get(entity_id, 0) >= GRAPH_SEED_LIMIT:
                continue
            seen.add(dedupe_key)
            per_entity[entity_id] = per_entity.get(entity_id, 0) + 1
            matches.append(
                {
                    "memoryId": memory_id,
                    "aliasId": str(row["alias_id"]),
                    "entityNodeId": entity_id,
                    "alias": (
                        str(row["alias_text"])
                        if "alias_text" in keys
                        else normalized_alias
                    ),
                }
            )
            if len(matches) >= limit:
                break
        return matches

    @classmethod
    def _lexical_tokens(cls, query: str) -> list[str]:
        normalized = unicodedata.normalize("NFKC", str(query)).casefold()
        tokens = re.findall(r"[\w'-]+", normalized, flags=re.UNICODE)
        return list(
            dict.fromkeys(
                token
                for token in tokens
                if token not in LEXICAL_STOPWORDS
                and (len(token) >= 3 or any(character.isdigit() for character in token))
            )
        )

    @classmethod
    def _has_retrieval_signal(cls, query: str) -> bool:
        stripped = str(query).strip()
        if not stripped or LOW_SIGNAL_MEMORY_QUERY.fullmatch(stripped):
            return False
        return bool(cls._lexical_tokens(stripped))

    @classmethod
    def _estimate_prompt_memory_tokens(cls, memory: Mapping[str, Any]) -> int:
        return cls._estimate_tokens(
            {
                "id": memory.get("id"),
                "kind": memory.get("kind"),
                "subject": memory.get("subject"),
                "content": memory.get("content"),
                "currentVersionId": memory.get("currentVersionId"),
                "reviewState": memory.get("reviewState"),
                "reviewRationale": memory.get("reviewRationale"),
                "confidence": memory.get("confidence"),
                "confidenceBasis": memory.get("confidenceBasis"),
                "sourceRefs": memory.get("sourceRefs") or [],
                "retrievalRole": "direct",
            }
        )

    @staticmethod
    def _estimate_tokens(value: Any) -> int:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return max(1, ceil(len(encoded) / 4))

    @staticmethod
    def _empty_context() -> dict[str, Any]:
        return {
            "digest": [],
            "exact": [],
            "relations": [],
            "retrieval": {
                "hopLimit": GRAPH_HOP_LIMIT,
                "totalLimit": MEMORY_CONTEXT_LIMIT,
                "directLimit": GRAPH_SEED_LIMIT,
                "relatedLimit": GRAPH_RELATED_MEMORY_LIMIT,
                "tokenLimit": MEMORY_CONTEXT_TOKEN_LIMIT,
                "estimatedTokens": 0,
                "seedMemoryIds": [],
                "graphRelatedMemoryIds": [],
                "lexicalMemoryIds": [],
                "semanticMemoryIds": [],
                "aliasMemoryIds": [],
                "laneRanks": {},
            },
        }

    @staticmethod
    def _is_context_eligible(memory: Mapping[str, Any]) -> bool:
        scopes = memory.get("consentScopes") or ()
        return (
            memory.get("lifecycle") == "active"
            and "retrieve" in scopes
            and "external_prompt" in scopes
            and memory.get("reviewState") not in {"unsure", "disputed", "rejected"}
        )

    def record_tread(
        self,
        memory_version_id: str,
        *,
        tread_kind: str,
        operation_id: str,
        disposition: str | None = None,
        source_ref: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """Record one idempotent encounter with an exact memory version."""

        if tread_kind not in {"hygiene", "conversation", "tool_read"}:
            raise ValueError(
                "tread_kind must be hygiene, conversation, or tool_read"
            )
        normalized_operation_id = str(operation_id).strip()
        if not normalized_operation_id:
            raise ValueError("operation_id is required for idempotent tread recording")
        with self.database.transaction() as connection:
            exists = connection.execute(
                "SELECT 1 FROM memory_versions WHERE id = ?",
                (memory_version_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(memory_version_id)
            inserted = connection.execute(
                """
                INSERT OR IGNORE INTO memory_tread_events(
                    id, memory_version_id, tread_kind, operation_id,
                    disposition, source_ref, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stable_id(
                        "mtread",
                        memory_version_id,
                        tread_kind,
                        normalized_operation_id,
                    ),
                    memory_version_id,
                    tread_kind,
                    normalized_operation_id,
                    disposition,
                    source_ref,
                    canonical_json(dict(metadata or {})),
                    utc_now(),
                ),
            ).rowcount
        return bool(inserted)

    def tread_summary(self, memory_version_id: str) -> dict[str, int]:
        with self.database.connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM memory_versions WHERE id = ?",
                (memory_version_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(memory_version_id)
            rows = connection.execute(
                """
                SELECT tread_kind, COUNT(*) AS event_count
                FROM memory_tread_events
                WHERE memory_version_id = ?
                GROUP BY tread_kind
                """,
                (memory_version_id,),
            ).fetchall()
        counts = {"hygiene": 0, "conversation": 0, "toolRead": 0}
        for row in rows:
            key = (
                "toolRead"
                if str(row["tread_kind"]) == "tool_read"
                else str(row["tread_kind"])
            )
            counts[key] = int(row["event_count"])
        return counts

    def version_snapshot(self, memory_version_id: str) -> dict[str, Any]:
        """Return immutable claim and evidence data for an exact version."""

        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT version.*, item.kind, item.subject, item.importance,
                       item.sensitivity, item.lifecycle,
                       item.current_version_id
                FROM memory_versions AS version
                JOIN memory_items AS item ON item.id = version.memory_id
                WHERE version.id = ?
                """,
                (memory_version_id,),
            ).fetchone()
            if row is None:
                raise KeyError(memory_version_id)
            source_rows = connection.execute(
                """
                SELECT source_ref
                FROM memory_sources
                WHERE memory_version_id = ?
                ORDER BY source_ref
                """,
                (memory_version_id,),
            ).fetchall()
        return {
            "id": str(row["id"]),
            "memoryId": str(row["memory_id"]),
            "versionNo": int(row["version_no"]),
            "isCurrent": str(row["current_version_id"]) == str(row["id"]),
            "lifecycle": str(row["lifecycle"]),
            "kind": str(row["kind"]),
            "subject": str(row["subject"]),
            "importance": str(row["importance"]),
            "sensitivity": str(row["sensitivity"]),
            "content": str(row["content"]),
            "confidence": float(row["confidence"]),
            "confidenceBasis": str(row["confidence_basis"]),
            "claimMetadata": json.loads(str(row["claim_metadata_json"] or "{}")),
            "sourceRefs": [str(source["source_ref"]) for source in source_rows],
            "createdBy": str(row["created_by"]),
            "createdAt": str(row["created_at"]),
            "treads": self.tread_summary(memory_version_id),
        }

    def review(
        self,
        memory_id: str,
        *,
        review_state: str,
        rationale: str,
        reviewed_by: str,
        source_ref: str,
        session_id: str | None = None,
        expected_version_id: str | None = None,
        background_run_id: str | None = None,
    ) -> dict[str, Any]:
        with self.database.transaction() as connection:
            return self._review_in_transaction(
                connection,
                memory_id,
                review_state=review_state,
                rationale=rationale,
                reviewed_by=reviewed_by,
                source_ref=source_ref,
                session_id=session_id,
                expected_version_id=expected_version_id,
                background_run_id=background_run_id,
            )

    def _review_in_transaction(
        self,
        connection: Any,
        memory_id: str,
        *,
        review_state: str,
        rationale: str,
        reviewed_by: str,
        source_ref: str,
        session_id: str | None = None,
        expected_version_id: str | None = None,
        background_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Record a memory review inside a caller-owned transaction."""

        if review_state not in {
            "unreviewed",
            "unsure",
            "accepted",
            "disputed",
            "rejected",
        }:
            raise ValueError(
                "review_state must be unreviewed, unsure, accepted, disputed, or rejected"
            )
        normalized_rationale = rationale.strip()
        if len(normalized_rationale) < 3:
            raise ValueError("Memory review rationale must be at least 3 characters.")
        now = utc_now()
        review_id = new_id("mreview")
        current = connection.execute(
            """
            SELECT current_version_id FROM memory_items
            WHERE id = ? AND lifecycle != 'purged'
            """,
            (memory_id,),
        ).fetchone()
        if current is None:
            raise KeyError(memory_id)
        current_version_id = str(current["current_version_id"])
        if (
            expected_version_id is not None
            and expected_version_id != current_version_id
        ):
            raise StaleMemoryReviewError(
                "Stale memory review: "
                f"{memory_id} expected version {expected_version_id}, "
                f"but current version is {current_version_id}."
            )
        connection.execute(
            """
            INSERT INTO memory_reviews(
                id, memory_id, memory_version_id, review_state, rationale,
                reviewed_by, reviewed_session_id, source_ref,
                background_run_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_id,
                memory_id,
                current_version_id,
                review_state,
                normalized_rationale,
                reviewed_by,
                session_id,
                source_ref,
                background_run_id,
                now,
            ),
        )
        self._event(
            connection,
            memory_id,
            "reviewed",
            reviewed_by,
            {
                "reviewId": review_id,
                "reviewState": review_state,
                "rationale": normalized_rationale,
                "sourceRef": source_ref,
                "memoryVersionId": current_version_id,
                "backgroundRunId": background_run_id,
            },
        )
        return {
            "reviewId": review_id,
            "memoryId": memory_id,
            "reviewedVersionId": current_version_id,
            "reviewState": review_state,
            "rationale": normalized_rationale,
            "reviewedBy": reviewed_by,
            "reviewedSessionId": session_id,
            "sourceRef": source_ref,
            "backgroundRunId": background_run_id,
            "createdAt": now,
        }

    def find_duplicate(
        self,
        content: str,
        *,
        source_refs: Iterable[str] = (),
        additional_candidates: Iterable[Mapping[str, Any]] = (),
        exclude_memory_id: str | None = None,
    ) -> Mapping[str, Any] | None:
        """Check active retained memory plus any caller-supplied staged candidates."""

        retained_candidates = [
            candidate
            for candidate in self.list("active")
            if exclude_memory_id is None
            or candidate.get("id") != exclude_memory_id
        ]
        candidates = [*retained_candidates, *additional_candidates]
        return find_memory_duplicate(content, candidates, source_refs=source_refs)

    def review_counts(self) -> dict[str, int]:
        counts = {
            "unreviewed": 0,
            "unsure": 0,
            "accepted": 0,
            "disputed": 0,
            "rejected": 0,
        }
        for memory in self.list("active"):
            counts[memory["reviewState"]] += 1
        return counts

    @staticmethod
    def _legacy_importance(state: str) -> str:
        return "high-impact" if "high-impact" in state.lower() else "normal"

    @staticmethod
    def _row_to_dict(row: Any, source_refs: list[str]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "kind": row["kind"],
            "subject": row["subject"],
            "lifecycle": row["lifecycle"],
            "importance": row["importance"],
            "sensitivity": row["sensitivity"],
            "content": row["content"],
            "confidence": row["confidence"],
            "confidenceBasis": row["confidence_basis"],
            "claimMetadata": json.loads(
                row["claim_metadata_json"] or "{}"
            ),
            "currentVersionId": row["current_version_id"],
            "reviewState": row["review_state"],
            "reviewRationale": row["review_rationale"],
            "reviewedBy": row["reviewed_by"],
            "reviewedAt": row["reviewed_at"],
            "reviewedVersionId": row["reviewed_version_id"],
            "legacy": json.loads(row["legacy_json"]) if row["legacy_json"] else None,
            "sourceRefs": source_refs,
            "consentScopes": [scope for scope in row["scopes"].split(",") if scope],
            "hygieneTread": int(row["hygiene_tread"]),
            "conversationTread": int(row["conversation_tread"]),
            "toolReadTread": int(row["tool_read_tread"]),
            "treads": {
                "hygiene": int(row["hygiene_tread"]),
                "conversation": int(row["conversation_tread"]),
                "toolRead": int(row["tool_read_tread"]),
            },
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
            "softDeletedAt": row["soft_deleted_at"],
        }

    @staticmethod
    def _event(
        connection: Any,
        memory_id: str,
        event_type: str,
        actor: str,
        metadata: dict[str, Any],
    ) -> None:
        connection.execute(
            """
            INSERT INTO memory_events(
                id, memory_id, event_type, actor, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                new_id("mevent"),
                memory_id,
                event_type,
                actor,
                json.dumps(metadata),
                utc_now(),
            ),
        )
