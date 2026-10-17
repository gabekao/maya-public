from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from maya.db import Database
from maya.memory import (
    DEFAULT_MEMORY_SCOPES,
    MemoryService,
    memory_contents_are_duplicate,
)
from maya.util import canonical_json, new_id, sha256_text, stable_id, utc_now

INTAKE_CANDIDATE_TYPES = frozenset(
    {
        "direct_fact",
        "attributed_belief",
        "episodic_event",
        "time_bounded_state",
        "commitment",
        "self_relational_observation",
        "inference",
        "synthesis",
    }
)
INTAKE_ACTIONS = frozenset({"create", "update", "merge", "no_op"})
INTAKE_DISPOSITIONS = frozenset({"apply", "apply_and_flag", "hold", "no_op"})
INTAKE_TERMINAL_JOB_STATES = frozenset(
    {"complete", "stale", "cancelled", "error"}
)
INTAKE_TERMINAL_CANDIDATE_STATES = frozenset(
    {"applied", "applied_flagged", "no_op", "stale", "failed"}
)
SUCCESSFUL_ACTION_STATES = frozenset(
    {"applied", "complete", "completed", "success", "succeeded"}
)


def _future_timestamp(seconds: int) -> str:
    return (
        datetime.now(UTC) + timedelta(seconds=max(0, seconds))
    ).isoformat().replace("+00:00", "Z")


def _past_timestamp(seconds: int) -> str:
    return (
        datetime.now(UTC) - timedelta(seconds=max(0, seconds))
    ).isoformat().replace("+00:00", "Z")


def _json_object(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    parsed = json.loads(value)
    return parsed if isinstance(parsed, dict) else {}


def _json_list(value: str | None) -> list[Any]:
    if not value:
        return []
    parsed = json.loads(value)
    return parsed if isinstance(parsed, list) else []


def transcript_revision_evidence(
    connection: Any,
    revision_id: str,
    *,
    require_active: bool = True,
) -> dict[str, Any]:
    """Resolve immutable user evidence without forwarding acoustic metadata."""

    row = connection.execute(
        """
        SELECT revision.id, revision.turn_id, revision.revision_no,
               revision.content, revision.source_kind, revision.lifecycle,
               revision.parent_revision_id, revision.provider, revision.model,
               revision.model_revision, revision.change_class,
               revision.confidence, revision.created_at,
               turn.session_id, turn.ordinal, turn.role
        FROM transcript_turn_revisions AS revision
        JOIN transcript_turns AS turn ON turn.id = revision.turn_id
        WHERE revision.id = ?
        """,
        (revision_id,),
    ).fetchone()
    if row is None:
        raise KeyError(revision_id)
    if str(row["role"]) != "user":
        raise ValueError("Memory intake evidence must be a user transcript revision")
    if require_active and str(row["lifecycle"]) != "active":
        raise ValueError("Memory intake requires the active transcript revision")
    content = str(row["content"])
    return {
        "ref": f"transcript-revision:{row['id']}",
        "type": "transcript_revision",
        "id": str(row["id"]),
        "turnId": str(row["turn_id"]),
        "sessionId": str(row["session_id"]),
        "ordinal": int(row["ordinal"]),
        "revisionNo": int(row["revision_no"]),
        "content": content,
        "contentHash": sha256_text(content),
        "sourceKind": str(row["source_kind"]),
        "lifecycle": str(row["lifecycle"]),
        "parentRevisionId": row["parent_revision_id"],
        "provider": row["provider"],
        "model": row["model"],
        "modelRevision": row["model_revision"],
        "changeClass": str(row["change_class"]),
        "confidence": row["confidence"],
        "createdAt": str(row["created_at"]),
    }


class MemoryIntakeService:
    """Durable evidence boundaries and checkpointed memory application.

    Conversation events only seal immutable evidence. Provider work and canonical
    memory mutation occur later through one coherent checkpoint job.
    """

    def __init__(
        self,
        database: Database,
        memories: MemoryService,
        settings: Any | None = None,
    ):
        self.database = database
        self.memories = memories
        self.settings = settings

    @property
    def checkpoint_idle_seconds(self) -> int:
        return int(
            getattr(
                self.settings,
                "memory_intake_checkpoint_idle_seconds",
                900,
            )
        )

    @property
    def checkpoint_max_exchanges(self) -> int:
        return int(
            getattr(
                self.settings,
                "memory_intake_checkpoint_max_exchanges",
                12,
            )
        )

    @property
    def checkpoint_create_budget(self) -> int:
        return int(
            getattr(
                self.settings,
                "memory_intake_checkpoint_create_budget",
                6,
            )
        )

    def enqueue_exchange(
        self,
        *,
        session_id: str,
        user_turn_id: str,
        transcript_revision_id: str,
        assistant_turn_ids: Sequence[str] = (),
        action_receipt_ids: Sequence[str] = (),
        finalization_id: str | None = None,
        job_kind: str = "exchange",
        not_before: str | None = None,
    ) -> dict[str, Any]:
        if job_kind not in {"exchange", "reconciliation", "finalization_backfill"}:
            raise ValueError("Unsupported memory intake job kind")
        with self.database.transaction() as connection:
            evidence = transcript_revision_evidence(
                connection,
                transcript_revision_id,
            )
            if evidence["sessionId"] != session_id:
                raise ValueError("Transcript revision does not belong to the session")
            if evidence["turnId"] != user_turn_id:
                raise ValueError("Transcript revision does not belong to the user turn")
            assistant_acts = self._assistant_acts(
                connection,
                session_id=session_id,
                assistant_turn_ids=assistant_turn_ids,
            )
            action_receipts = self._action_receipts(
                connection,
                session_id=session_id,
                receipt_ids=action_receipt_ids,
            )
            snapshot = {
                "sessionId": session_id,
                "userTurnId": user_turn_id,
                "userEvidence": evidence,
                "assistantActs": assistant_acts,
                "actionReceipts": action_receipts,
            }
            fingerprint = sha256_text(canonical_json(snapshot))
            existing = connection.execute(
                """
                SELECT *
                FROM memory_intake_jobs
                WHERE exchange_fingerprint = ?
                """,
                (fingerprint,),
            ).fetchone()
            if existing is not None:
                if finalization_id is not None and existing["finalization_id"] is None:
                    connection.execute(
                        """
                        UPDATE memory_intake_jobs
                        SET finalization_id = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (finalization_id, utc_now(), existing["id"]),
                    )
                    existing = connection.execute(
                        "SELECT * FROM memory_intake_jobs WHERE id = ?",
                        (existing["id"],),
                    ).fetchone()
                return self._job_dict(existing)
            now = utc_now()
            job_id = stable_id("mintake", fingerprint)
            connection.execute(
                """
                INSERT INTO memory_intake_jobs(
                    id, session_id, user_turn_id, transcript_revision_id,
                    finalization_id, job_kind, exchange_fingerprint, status,
                    input_snapshot_json, page_cursor_json, result_summary_json,
                    attempt_no, not_before, lease_expires_at, error_code, error,
                    created_at, started_at, updated_at, completed_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, 'queued', ?, NULL, NULL,
                    0, ?, NULL, NULL, NULL, ?, NULL, ?, NULL
                )
                """,
                (
                    job_id,
                    session_id,
                    user_turn_id,
                    transcript_revision_id,
                    finalization_id,
                    job_kind,
                    fingerprint,
                    canonical_json(snapshot),
                    not_before or now,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM memory_intake_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        return self._job_dict(row)

    def reconcile_session(
        self,
        session_id: str,
        *,
        finalization_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Seal stable evidence and enqueue at most one due checkpoint."""

        with self.database.transaction() as connection:
            session = connection.execute(
                """
                SELECT status
                FROM sessions
                WHERE id = ? AND deleted_at IS NULL
                """,
                (session_id,),
            ).fetchone()
            if session is None:
                raise KeyError(session_id)
            frozen_boundary = None
            frozen_revision_ids: set[str] = set()
            if finalization_id is not None:
                frozen_boundary = connection.execute(
                    """
                    SELECT *
                    FROM session_finalizations
                    WHERE id = ? AND session_id = ?
                    """,
                    (finalization_id, session_id),
                ).fetchone()
                if frozen_boundary is None:
                    raise ValueError(
                        "Finalization does not belong to the intake session"
                    )
                frozen_revision_ids = {
                    str(value)
                    for value in _json_list(
                        frozen_boundary["frozen_revision_ids_json"]
                    )
                }
            else:
                finalization = connection.execute(
                    """
                    SELECT 1
                    FROM session_finalizations
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()
                if str(session["status"]) != "active" or finalization is not None:
                    return []

            cutover = connection.execute(
                """
                SELECT value
                FROM app_meta
                WHERE key = 'memory_hybrid_cutover_at'
                """
            ).fetchone()
            if cutover is None:
                return []
            user_rows = connection.execute(
                """
                SELECT turn.id AS user_turn_id, turn.ordinal,
                       revision.id AS revision_id
                FROM transcript_turns AS turn
                JOIN transcript_turn_revisions AS revision
                  ON revision.turn_id = turn.id
                 AND revision.lifecycle = 'active'
                WHERE turn.session_id = ? AND turn.role = 'user'
                  AND revision.created_at >= ?
                ORDER BY turn.ordinal
                """,
                (session_id, str(cutover["value"])),
            ).fetchall()
            for user_row in user_rows:
                user_turn_id = str(user_row["user_turn_id"])
                revision_id = str(user_row["revision_id"])
                if frozen_boundary is not None and (
                    int(user_row["ordinal"])
                    > int(frozen_boundary["frozen_turn_ordinal"])
                    or revision_id not in frozen_revision_ids
                ):
                    continue
                if self._user_work_is_pending(connection, user_turn_id):
                    continue
                grouped_acts = self._terminal_assistant_cycles(
                    connection,
                    session_id=session_id,
                    user_turn_id=user_turn_id,
                    revision_id=revision_id,
                    frozen_turn_ordinal=(
                        int(frozen_boundary["frozen_turn_ordinal"])
                        if frozen_boundary is not None
                        else None
                    ),
                )
                receipt_ids = self._successful_receipt_ids(
                    connection,
                    session_id=session_id,
                    user_turn_id=user_turn_id,
                    requested_before=(
                        str(frozen_boundary["requested_at"])
                        if frozen_boundary is not None
                        else None
                    ),
                )
                if not grouped_acts:
                    if finalization_id is None:
                        continue
                    grouped_acts = {
                        f"user-only:{revision_id}": [],
                    }
                for response_cycle_id, assistant_ids in grouped_acts.items():
                    self._seal_boundary_in_transaction(
                        connection,
                        session_id=session_id,
                        user_turn_id=user_turn_id,
                        transcript_revision_id=revision_id,
                        response_cycle_id=response_cycle_id,
                        assistant_turn_ids=assistant_ids,
                        action_receipt_ids=receipt_ids,
                        finalization_id=finalization_id,
                    )

            checkpoints: list[dict[str, Any]] = []
            while True:
                checkpoint = self._enqueue_due_checkpoint_in_transaction(
                    connection,
                    session_id=session_id,
                    finalization_id=finalization_id,
                )
                if checkpoint is None:
                    break
                checkpoints.append(checkpoint)
                if finalization_id is None:
                    break
        return checkpoints

    @staticmethod
    def _user_work_is_pending(connection: Any, user_turn_id: str) -> bool:
        generation = connection.execute(
            """
            SELECT 1
            FROM text_generation_jobs
            WHERE user_turn_id = ?
              AND status IN ('queued', 'running', 'cancel_requested')
            LIMIT 1
            """,
            (user_turn_id,),
        ).fetchone()
        if generation is not None:
            return True
        invocation = connection.execute(
            """
            SELECT 1
            FROM tool_invocations
            WHERE user_turn_id = ? AND status = 'running'
            LIMIT 1
            """,
            (user_turn_id,),
        ).fetchone()
        return invocation is not None

    @staticmethod
    def _terminal_assistant_cycles(
        connection: Any,
        *,
        session_id: str,
        user_turn_id: str,
        revision_id: str,
        frozen_turn_ordinal: int | None,
    ) -> dict[str, list[str]]:
        rows = connection.execute(
            """
            SELECT turn.id, turn.ordinal,
                   COALESCE(
                       turn.authorship_cycle_id,
                       (
                           SELECT generation.id
                           FROM text_generation_jobs AS generation
                           WHERE generation.assistant_turn_id = turn.id
                           ORDER BY generation.created_at, generation.id
                           LIMIT 1
                       ),
                       turn.id
                   ) AS response_cycle_id
            FROM transcript_turns AS turn
            WHERE turn.session_id = ?
              AND turn.role = 'assistant'
              AND COALESCE(turn.authority_role, '') !=
                  'non_authoritative_preamble'
              AND turn.delivery_state IN ('complete', 'interrupted')
              AND (
                  (
                      turn.heard_through IS NOT NULL
                      AND turn.heard_through > 0
                  )
                  OR (
                      turn.heard_through IS NULL
                      AND turn.delivery_state = 'complete'
                      AND TRIM(turn.content) != ''
                  )
              )
              AND (
                  turn.triggering_revision_id = ?
                  OR EXISTS (
                      SELECT 1
                      FROM text_generation_jobs AS generation
                      WHERE generation.assistant_turn_id = turn.id
                        AND generation.user_turn_id = ?
                  )
              )
              AND NOT EXISTS (
                  SELECT 1
                  FROM text_generation_jobs AS pending
                  WHERE (
                      pending.id = turn.authorship_cycle_id
                      OR pending.assistant_turn_id = turn.id
                  )
                    AND pending.status IN (
                        'queued', 'running', 'cancel_requested'
                    )
              )
              AND (? IS NULL OR turn.ordinal <= ?)
            ORDER BY turn.ordinal, turn.id
            """,
            (
                session_id,
                revision_id,
                user_turn_id,
                frozen_turn_ordinal,
                frozen_turn_ordinal,
            ),
        ).fetchall()
        grouped: dict[str, list[str]] = {}
        for row in rows:
            grouped.setdefault(str(row["response_cycle_id"]), []).append(
                str(row["id"])
            )
        return grouped

    @staticmethod
    def _successful_receipt_ids(
        connection: Any,
        *,
        session_id: str,
        user_turn_id: str,
        requested_before: str | None,
    ) -> list[str]:
        rows = connection.execute(
            """
            SELECT id, created_at
            FROM action_receipts
            WHERE session_id = ? AND user_turn_id = ?
              AND LOWER(status) IN (
                  'applied', 'complete', 'completed',
                  'success', 'succeeded'
              )
              AND (? IS NULL OR created_at <= ?)
            ORDER BY created_at, id
            """,
            (
                session_id,
                user_turn_id,
                requested_before,
                requested_before,
            ),
        ).fetchall()
        return [str(row["id"]) for row in rows]

    def _seal_boundary_in_transaction(
        self,
        connection: Any,
        *,
        session_id: str,
        user_turn_id: str,
        transcript_revision_id: str,
        response_cycle_id: str,
        assistant_turn_ids: Sequence[str],
        action_receipt_ids: Sequence[str],
        finalization_id: str | None,
    ) -> dict[str, Any]:
        evidence = transcript_revision_evidence(
            connection,
            transcript_revision_id,
        )
        assistant_acts = self._assistant_acts(
            connection,
            session_id=session_id,
            assistant_turn_ids=assistant_turn_ids,
        )
        if any(
            str(act.get("deliveryState")) not in {"complete", "interrupted"}
            for act in assistant_acts
        ):
            raise ValueError("A pending assistant act cannot be sealed for intake")
        action_receipts = self._action_receipts(
            connection,
            session_id=session_id,
            receipt_ids=action_receipt_ids,
        )
        snapshot = {
            "boundaryVersion": 1,
            "sessionId": session_id,
            "userTurnId": user_turn_id,
            "transcriptRevisionId": transcript_revision_id,
            "responseCycleId": response_cycle_id,
            "userEvidence": evidence,
            "assistantActs": assistant_acts,
            "actionReceipts": action_receipts,
        }
        exchange_key = sha256_text(
            canonical_json(
                {
                    "sessionId": session_id,
                    "userTurnId": user_turn_id,
                    "transcriptRevisionId": transcript_revision_id,
                    "responseCycleId": response_cycle_id,
                }
            )
        )
        snapshot_json = canonical_json(snapshot)
        snapshot_hash = sha256_text(snapshot_json)
        boundary_id = stable_id("mintake-boundary", exchange_key)
        now = utc_now()
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_intake_boundaries(
                id, session_id, user_turn_id, transcript_revision_id,
                response_cycle_id, exchange_key, status, snapshot_json,
                snapshot_hash, checkpoint_job_id, finalization_id,
                created_at, sealed_at, checkpointed_at, stale_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, 'sealed', ?, ?, NULL, ?,
                ?, ?, NULL, NULL
            )
            """,
            (
                boundary_id,
                session_id,
                user_turn_id,
                transcript_revision_id,
                response_cycle_id,
                exchange_key,
                snapshot_json,
                snapshot_hash,
                finalization_id,
                now,
                now,
            ),
        )
        if finalization_id is not None:
            connection.execute(
                """
                UPDATE memory_intake_boundaries
                SET finalization_id = COALESCE(finalization_id, ?)
                WHERE exchange_key = ?
                """,
                (finalization_id, exchange_key),
            )
        row = connection.execute(
            """
            SELECT *
            FROM memory_intake_boundaries
            WHERE exchange_key = ?
            """,
            (exchange_key,),
        ).fetchone()
        return self._boundary_dict(row)

    def _enqueue_due_checkpoint_in_transaction(
        self,
        connection: Any,
        *,
        session_id: str,
        finalization_id: str | None,
    ) -> dict[str, Any] | None:
        rows = connection.execute(
            """
            SELECT *
            FROM memory_intake_boundaries
            WHERE session_id = ? AND status = 'sealed'
            ORDER BY sealed_at, id
            """,
            (session_id,),
        ).fetchall()
        if not rows:
            return None
        trigger: str | None = None
        if finalization_id is not None:
            trigger = "finalization"
            rows = rows[: self.checkpoint_max_exchanges]
        elif len(rows) >= self.checkpoint_max_exchanges:
            trigger = "size"
            rows = rows[: self.checkpoint_max_exchanges]
        else:
            latest = connection.execute(
                """
                SELECT MAX(created_at) AS latest_created_at
                FROM transcript_turns
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if (
                latest is not None
                and latest["latest_created_at"] is not None
                and str(latest["latest_created_at"])
                <= _past_timestamp(self.checkpoint_idle_seconds)
            ):
                trigger = "idle"
        if trigger is None:
            return None

        boundary_ids = [str(row["id"]) for row in rows]
        exchanges = [
            _json_object(str(row["snapshot_json"]))
            for row in rows
        ]
        checkpoint = {
            "checkpointVersion": 1,
            "sessionId": session_id,
            "trigger": trigger,
            "boundaryIds": boundary_ids,
            "createBudget": self.checkpoint_create_budget,
            "exchanges": exchanges,
        }
        fingerprint = sha256_text(canonical_json(checkpoint))
        job_id = stable_id("mintake-checkpoint", fingerprint)
        first = rows[0]
        now = utc_now()
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_intake_jobs(
                id, session_id, user_turn_id, transcript_revision_id,
                finalization_id, job_kind, exchange_fingerprint, status,
                input_snapshot_json, page_cursor_json, result_summary_json,
                attempt_no, not_before, lease_expires_at, error_code, error,
                created_at, started_at, updated_at, completed_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, 'queued', ?, NULL, NULL,
                0, ?, NULL, NULL, NULL, ?, NULL, ?, NULL
            )
            """,
            (
                job_id,
                session_id,
                str(first["user_turn_id"]),
                str(first["transcript_revision_id"]),
                finalization_id,
                (
                    "finalization_backfill"
                    if finalization_id is not None
                    else "reconciliation"
                ),
                fingerprint,
                canonical_json(checkpoint),
                now,
                now,
                now,
            ),
        )
        placeholders = ",".join("?" for _ in boundary_ids)
        connection.execute(
            f"""
            UPDATE memory_intake_boundaries
            SET status = 'checkpointed',
                checkpoint_job_id = ?,
                finalization_id = COALESCE(finalization_id, ?),
                checkpointed_at = ?
            WHERE id IN ({placeholders}) AND status = 'sealed'
            """,
            (
                job_id,
                finalization_id,
                now,
                *boundary_ids,
            ),
        )
        job = connection.execute(
            "SELECT * FROM memory_intake_jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
        return self._job_dict(job)

    def list_boundaries(
        self,
        *,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        where = "WHERE session_id = ?" if session_id is not None else ""
        parameters: tuple[Any, ...] = (
            (session_id,) if session_id is not None else ()
        )
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT *
                FROM memory_intake_boundaries
                {where}
                ORDER BY sealed_at, id
                """,
                parameters,
            ).fetchall()
        return [self._boundary_dict(row) for row in rows]

    def reconcile_all(self) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id
                FROM sessions
                WHERE deleted_at IS NULL
                ORDER BY started_at, id
                """
            ).fetchall()
        queued: list[dict[str, Any]] = []
        for row in rows:
            queued.extend(self.reconcile_session(str(row["id"])))
        return queued

    def recover_stale_jobs(self) -> int:
        now = utc_now()
        with self.database.transaction() as connection:
            recovered = connection.execute(
                """
                UPDATE memory_intake_jobs
                SET status = 'retry_pending',
                    not_before = ?,
                    lease_expires_at = NULL,
                    error_code = 'worker_lease_expired',
                    error = 'The prior intake worker lease expired.',
                    updated_at = ?
                WHERE status = 'running'
                  AND (lease_expires_at IS NULL OR lease_expires_at <= ?)
                  AND json_extract(
                        input_snapshot_json,
                        '$.checkpointVersion'
                      ) = 1
                """,
                (now, now, now),
            ).rowcount
        return int(recovered)

    def claim_next(
        self,
        *,
        session_id: str | None = None,
        lease_seconds: int = 300,
    ) -> dict[str, Any] | None:
        now = utc_now()
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE memory_intake_jobs
                SET status = 'retry_pending',
                    not_before = ?,
                    lease_expires_at = NULL,
                    error_code = 'worker_lease_expired',
                    error = 'The prior intake worker lease expired.',
                    updated_at = ?
                WHERE status = 'running'
                  AND (lease_expires_at IS NULL OR lease_expires_at <= ?)
                  AND json_extract(
                        input_snapshot_json,
                        '$.checkpointVersion'
                      ) = 1
                """,
                (now, now, now),
            )
            session_clause = "AND session_id = ?" if session_id is not None else ""
            parameters: tuple[Any, ...] = (
                (now, session_id) if session_id is not None else (now,)
            )
            row = connection.execute(
                f"""
                SELECT *
                FROM memory_intake_jobs
                WHERE status IN ('queued', 'retry_pending')
                  AND not_before <= ?
                  AND json_extract(
                        input_snapshot_json,
                        '$.checkpointVersion'
                      ) = 1
                  {session_clause}
                ORDER BY not_before, created_at, id
                LIMIT 1
                """,
                parameters,
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                """
                UPDATE memory_intake_jobs
                SET status = 'running',
                    attempt_no = attempt_no + 1,
                    started_at = COALESCE(started_at, ?),
                    lease_expires_at = ?,
                    error_code = NULL,
                    error = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    now,
                    _future_timestamp(lease_seconds),
                    now,
                    row["id"],
                ),
            )
            claimed = connection.execute(
                "SELECT * FROM memory_intake_jobs WHERE id = ?",
                (row["id"],),
            ).fetchone()
        return self._job_dict(claimed)

    def persist_candidates(
        self,
        job_id: str,
        candidates: Sequence[Mapping[str, Any]],
        *,
        has_more: bool = False,
        next_cursor: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if has_more and next_cursor is None:
            raise ValueError("A paginated intake response requires next_cursor")
        with self.database.transaction() as connection:
            job = connection.execute(
                "SELECT * FROM memory_intake_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if job is None:
                raise KeyError(job_id)
            if str(job["status"]) not in {"running", "queued", "retry_pending"}:
                raise ValueError("Candidates cannot be added to a terminal intake job")
            snapshot = _json_object(str(job["input_snapshot_json"]))
            allowed_refs = self._snapshot_source_refs(snapshot)
            next_ordinal_row = connection.execute(
                """
                SELECT COALESCE(MAX(ordinal), -1) + 1 AS next_ordinal
                FROM memory_intake_candidates
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
            next_ordinal = int(next_ordinal_row["next_ordinal"])
            for offset, candidate in enumerate(candidates):
                normalized = self._normalize_candidate(
                    candidate,
                    allowed_source_refs=allowed_refs,
                )
                fingerprint = sha256_text(canonical_json(normalized))
                candidate_id = stable_id("mcandidate", job_id, fingerprint)
                now = utc_now()
                connection.execute(
                    """
                    INSERT OR IGNORE INTO memory_intake_candidates(
                        id, job_id, ordinal, candidate_fingerprint,
                        candidate_type, subject, content, importance, sensitivity,
                        confidence, confidence_basis, claim_metadata_json,
                        source_refs_json, consent_scopes_json, explicitly_requested,
                        proposed_action, disposition, target_memory_ids_json,
                        target_version_ids_json, rationale, raw_candidate_json,
                        status, result_memory_id, result_memory_version_id,
                        error, created_at, updated_at, applied_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, 'proposed', NULL, NULL, NULL, ?, ?, NULL
                    )
                    """,
                    (
                        candidate_id,
                        job_id,
                        next_ordinal + offset,
                        fingerprint,
                        normalized["candidateType"],
                        normalized["subject"],
                        normalized["content"],
                        normalized["importance"],
                        normalized["sensitivity"],
                        normalized["confidence"],
                        normalized["confidenceBasis"],
                        canonical_json(normalized["claimMetadata"]),
                        canonical_json(normalized["sourceRefs"]),
                        canonical_json(normalized["consentScopes"]),
                        int(normalized["explicitlyRequested"]),
                        normalized["proposedAction"],
                        normalized["disposition"],
                        canonical_json(normalized["targetMemoryIds"]),
                        canonical_json(normalized["targetVersionIds"]),
                        normalized["rationale"],
                        canonical_json(dict(candidate)),
                        now,
                        now,
                    ),
                )
            connection.execute(
                """
                UPDATE memory_intake_jobs
                SET page_cursor_json = ?,
                    result_summary_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    canonical_json(dict(next_cursor)) if has_more else None,
                    canonical_json(
                        {
                            "candidateCount": connection.execute(
                                """
                                SELECT COUNT(*)
                                FROM memory_intake_candidates
                                WHERE job_id = ?
                                """,
                                (job_id,),
                            ).fetchone()[0],
                            "hasMore": has_more,
                        }
                    ),
                    utc_now(),
                    job_id,
                ),
            )
            rows = connection.execute(
                """
                SELECT *
                FROM memory_intake_candidates
                WHERE job_id = ?
                ORDER BY ordinal
                """,
                (job_id,),
            ).fetchall()
        return [self._candidate_dict(row) for row in rows]

    def apply_candidate(
        self,
        candidate_id: str,
        *,
        approve_held: bool = False,
    ) -> dict[str, Any]:
        try:
            return self._apply_candidate(
                candidate_id,
                approve_held=approve_held,
            )
        except ValueError as error:
            with self.database.transaction() as connection:
                candidate = connection.execute(
                    "SELECT * FROM memory_intake_candidates WHERE id = ?",
                    (candidate_id,),
                ).fetchone()
                if candidate is None:
                    raise KeyError(candidate_id) from error
                if str(candidate["status"]) not in INTAKE_TERMINAL_CANDIDATE_STATES:
                    connection.execute(
                        """
                        UPDATE memory_intake_candidates
                        SET status = 'failed', error = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (str(error)[:4_000], utc_now(), candidate_id),
                    )
                updated = connection.execute(
                    "SELECT * FROM memory_intake_candidates WHERE id = ?",
                    (candidate_id,),
                ).fetchone()
            return self._candidate_dict(updated)

    def _apply_candidate(
        self,
        candidate_id: str,
        *,
        approve_held: bool,
    ) -> dict[str, Any]:
        with self.database.transaction() as connection:
            candidate = connection.execute(
                "SELECT * FROM memory_intake_candidates WHERE id = ?",
                (candidate_id,),
            ).fetchone()
            if candidate is None:
                raise KeyError(candidate_id)
            parent_status = connection.execute(
                "SELECT status FROM memory_intake_jobs WHERE id = ?",
                (candidate["job_id"],),
            ).fetchone()
            if parent_status is None:
                raise KeyError(str(candidate["job_id"]))
            if str(parent_status["status"]) in {"stale", "cancelled", "error"}:
                raise ValueError(
                    "Candidates from an invalidated intake checkpoint cannot apply"
                )
            if str(candidate["status"]) in INTAKE_TERMINAL_CANDIDATE_STATES:
                return self._candidate_dict(candidate)
            disposition = str(candidate["disposition"])
            action = str(candidate["proposed_action"])
            if disposition == "hold" and not approve_held:
                self._set_candidate_status(
                    connection,
                    candidate_id,
                    status="held",
                )
            elif disposition == "no_op" or action == "no_op":
                self._set_candidate_status(
                    connection,
                    candidate_id,
                    status="no_op",
                    applied=True,
                )
            elif action == "create":
                if (
                    not bool(candidate["explicitly_requested"])
                    and not approve_held
                    and self._checkpoint_create_budget_reached(
                        connection,
                        candidate,
                    )
                ):
                    connection.execute(
                        """
                        UPDATE memory_intake_candidates
                        SET status = 'held',
                            error = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            (
                                "Checkpoint new-memory creation budget reached; "
                                "the evidence remains available for later review."
                            ),
                            utc_now(),
                            candidate_id,
                        ),
                    )
                else:
                    self._apply_create(connection, candidate)
            elif action in {"update", "merge"}:
                self._apply_update_or_merge(connection, candidate)
            else:
                raise ValueError(f"Unsupported intake action: {action}")
            updated = connection.execute(
                "SELECT * FROM memory_intake_candidates WHERE id = ?",
                (candidate_id,),
            ).fetchone()
        return self._candidate_dict(updated)

    def decide_candidate(
        self,
        candidate_id: str,
        *,
        decision: str,
    ) -> dict[str, Any]:
        """Apply or reject a held intake candidate under explicit user authority."""

        if decision not in {"approve", "reject", "rollback", "reconsider"}:
            raise ValueError(
                "Candidate decision must be approve, reject, rollback, or reconsider"
            )
        with self.database.transaction() as connection:
            candidate = connection.execute(
                "SELECT * FROM memory_intake_candidates WHERE id = ?",
                (candidate_id,),
            ).fetchone()
            if candidate is None:
                raise KeyError(candidate_id)
            status = str(candidate["status"])
            if status == "held" and decision == "approve":
                pass
            elif status == "applied_flagged" and decision == "approve":
                connection.execute(
                    """
                    UPDATE memory_intake_candidates
                    SET status = 'applied', updated_at = ?
                    WHERE id = ?
                    """,
                    (utc_now(), candidate_id),
                )
                updated = connection.execute(
                    "SELECT * FROM memory_intake_candidates WHERE id = ?",
                    (candidate_id,),
                ).fetchone()
                return self._candidate_dict(updated)
            elif status == "applied_flagged" and decision in {"reject", "rollback"}:
                self._rollback_candidate_in_transaction(connection, candidate)
                updated = connection.execute(
                    "SELECT * FROM memory_intake_candidates WHERE id = ?",
                    (candidate_id,),
                ).fetchone()
                return self._candidate_dict(updated)
            elif (
                status == "applied_flagged" and decision == "reconsider"
            ) or (status == "applied" and decision == "approve"):
                return self._candidate_dict(candidate)
            elif status == "applied" and decision in {"reject", "rollback"}:
                self._rollback_candidate_in_transaction(connection, candidate)
                updated = connection.execute(
                    "SELECT * FROM memory_intake_candidates WHERE id = ?",
                    (candidate_id,),
                ).fetchone()
                return self._candidate_dict(updated)
            elif status == "applied" and decision == "reconsider":
                connection.execute(
                    """
                    UPDATE memory_intake_candidates
                    SET status = 'applied_flagged', updated_at = ?
                    WHERE id = ?
                    """,
                    (utc_now(), candidate_id),
                )
                updated = connection.execute(
                    "SELECT * FROM memory_intake_candidates WHERE id = ?",
                    (candidate_id,),
                ).fetchone()
                return self._candidate_dict(updated)
            elif status != "held":
                raise ValueError(
                    "Only held or applied intake candidates can be decided"
                )
            if decision == "approve":
                # Leave the transaction before apply_candidate opens its own one.
                pass
            elif decision == "rollback":
                raise ValueError("A held candidate has not been applied.")
            elif decision == "reconsider":
                return self._candidate_dict(candidate)
            else:
                connection.execute(
                    """
                    UPDATE memory_intake_candidates
                    SET status = 'no_op', updated_at = ?, error = NULL
                    WHERE id = ?
                    """,
                    (utc_now(), candidate_id),
                )
                updated = connection.execute(
                    "SELECT * FROM memory_intake_candidates WHERE id = ?",
                    (candidate_id,),
                ).fetchone()
                return self._candidate_dict(updated)
        if decision == "approve":
            return self.apply_candidate(candidate_id, approve_held=True)
        raise ValueError("Unsupported candidate decision")

    def complete(
        self,
        job_id: str,
        result_summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.database.transaction() as connection:
            job = connection.execute(
                "SELECT * FROM memory_intake_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if job is None:
                raise KeyError(job_id)
            if str(job["status"]) in {"stale", "cancelled"}:
                return self._job_dict(job)
            pending = connection.execute(
                """
                SELECT COUNT(*)
                FROM memory_intake_candidates
                WHERE job_id = ? AND status = 'proposed'
                """,
                (job_id,),
            ).fetchone()[0]
            if int(pending):
                raise ValueError("An intake job cannot complete with proposed candidates")
            summary = dict(result_summary or {})
            summary.setdefault(
                "candidateCounts",
                self._candidate_counts_in_connection(connection, job_id),
            )
            connection.execute(
                """
                UPDATE memory_intake_jobs
                SET status = 'complete',
                    result_summary_json = ?,
                    page_cursor_json = NULL,
                    lease_expires_at = NULL,
                    error_code = NULL,
                    error = NULL,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (canonical_json(summary), now, now, job_id),
            )
            updated = connection.execute(
                "SELECT * FROM memory_intake_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        return self._job_dict(updated)

    def fail(
        self,
        job_id: str,
        error: str,
        *,
        code: str = "provider_error",
        retryable: bool = True,
        not_before: str | None = None,
    ) -> dict[str, Any]:
        with self.database.transaction() as connection:
            job = connection.execute(
                "SELECT * FROM memory_intake_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if job is None:
                raise KeyError(job_id)
            if str(job["status"]) in INTAKE_TERMINAL_JOB_STATES:
                return self._job_dict(job)
            now = utc_now()
            retry_at = not_before or _future_timestamp(
                min(3_600, 30 * (2 ** min(int(job["attempt_no"]), 7)))
            )
            connection.execute(
                """
                UPDATE memory_intake_jobs
                SET status = ?,
                    not_before = ?,
                    lease_expires_at = NULL,
                    error_code = ?,
                    error = ?,
                    updated_at = ?,
                    completed_at = CASE WHEN ? THEN NULL ELSE ? END
                WHERE id = ?
                """,
                (
                    "retry_pending" if retryable else "error",
                    retry_at,
                    str(code),
                    str(error)[:4_000],
                    now,
                    int(retryable),
                    now,
                    job_id,
                ),
            )
            if not retryable:
                connection.execute(
                    """
                    UPDATE memory_intake_candidates
                    SET status = 'failed', error = ?, updated_at = ?
                    WHERE job_id = ? AND status = 'proposed'
                    """,
                    (str(error)[:4_000], now, job_id),
                )
            updated = connection.execute(
                "SELECT * FROM memory_intake_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        return self._job_dict(updated)

    def stale_revision(
        self,
        revision_id: str,
        *,
        replacement_revision_id: str | None = None,
    ) -> int:
        """Quarantine memory derived from a superseded exact source revision."""

        source_ref = f"transcript-revision:{revision_id}"
        with self.database.transaction() as connection:
            boundary_rows = connection.execute(
                """
                SELECT id, checkpoint_job_id
                FROM memory_intake_boundaries
                WHERE transcript_revision_id = ?
                """,
                (revision_id,),
            ).fetchall()
            boundary_job_ids = {
                str(row["checkpoint_job_id"])
                for row in boundary_rows
                if row["checkpoint_job_id"] is not None
            }
            legacy_jobs = connection.execute(
                """
                SELECT id
                FROM memory_intake_jobs
                WHERE transcript_revision_id = ?
                  AND status != 'stale'
                  AND COALESCE(
                        json_extract(
                            input_snapshot_json,
                            '$.checkpointVersion'
                        ),
                        0
                      ) != 1
                """,
                (revision_id,),
            ).fetchall()
            legacy_job_ids = {str(row["id"]) for row in legacy_jobs}
            now = utc_now()
            affected_memories = connection.execute(
                """
                SELECT DISTINCT item.id AS memory_id, item.current_version_id
                FROM memory_items AS item
                JOIN memory_sources AS source
                  ON source.memory_version_id = item.current_version_id
                 AND source.source_ref = ?
                WHERE item.lifecycle = 'active'
                """,
                (source_ref,),
            ).fetchall()
            for memory in affected_memories:
                already_quarantined = connection.execute(
                    """
                    SELECT 1
                    FROM memory_reviews
                    WHERE memory_id = ?
                      AND memory_version_id = ?
                      AND review_state = 'unsure'
                      AND source_ref = ?
                    LIMIT 1
                    """,
                    (
                        memory["memory_id"],
                        memory["current_version_id"],
                        source_ref,
                    ),
                ).fetchone()
                if already_quarantined is not None:
                    continue
                connection.execute(
                    """
                    INSERT INTO memory_reviews(
                        id, memory_id, memory_version_id, background_run_id,
                        review_state, rationale, reviewed_by,
                        reviewed_session_id, source_ref, created_at
                    ) VALUES (?, ?, ?, NULL, 'unsure', ?, 'memory_intake',
                              NULL, ?, ?)
                    """,
                    (
                        new_id("mreview"),
                        memory["memory_id"],
                        memory["current_version_id"],
                        (
                            "The exact transcript evidence was superseded"
                            + (
                                f" by {replacement_revision_id}."
                                if replacement_revision_id
                                else "."
                            )
                        ),
                        source_ref,
                        now,
                    ),
                )

            changed = 0
            for job_id in legacy_job_ids:
                changed += connection.execute(
                    """
                    UPDATE memory_intake_candidates
                    SET status = 'stale', updated_at = ?
                    WHERE job_id = ? AND status != 'failed'
                    """,
                    (now, job_id),
                ).rowcount
                changed += connection.execute(
                    """
                    UPDATE memory_intake_jobs
                    SET status = 'stale',
                        lease_expires_at = NULL,
                        error_code = 'source_revision_superseded',
                        error = ?,
                        updated_at = ?,
                        completed_at = COALESCE(completed_at, ?)
                    WHERE id = ? AND status != 'stale'
                    """,
                    (
                        (
                            f"Superseded by {replacement_revision_id}."
                            if replacement_revision_id
                            else "The source transcript revision was superseded."
                        ),
                        now,
                        now,
                        job_id,
                    ),
                ).rowcount
            nonterminal_checkpoint_jobs: set[str] = set()
            for job_id in boundary_job_ids:
                job = connection.execute(
                    "SELECT status FROM memory_intake_jobs WHERE id = ?",
                    (job_id,),
                ).fetchone()
                if job is None:
                    continue
                if str(job["status"]) in {
                    "queued",
                    "running",
                    "retry_pending",
                }:
                    nonterminal_checkpoint_jobs.add(job_id)
                    connection.execute(
                        """
                        UPDATE memory_intake_candidates
                        SET status = 'stale', updated_at = ?
                        WHERE job_id = ?
                          AND status IN ('proposed', 'held')
                        """,
                        (now, job_id),
                    )
                    changed += connection.execute(
                        """
                        UPDATE memory_intake_jobs
                        SET status = 'stale',
                            lease_expires_at = NULL,
                            error_code = 'source_revision_superseded',
                            error = ?,
                            updated_at = ?,
                            completed_at = COALESCE(completed_at, ?)
                        WHERE id = ? AND status != 'stale'
                        """,
                        (
                            (
                                f"Superseded by {replacement_revision_id}."
                                if replacement_revision_id
                                else (
                                    "A source transcript revision was "
                                    "superseded."
                                )
                            ),
                            now,
                            now,
                            job_id,
                        ),
                    ).rowcount

                candidate_rows = connection.execute(
                    """
                    SELECT id, source_refs_json
                    FROM memory_intake_candidates
                    WHERE job_id = ? AND status != 'failed'
                    """,
                    (job_id,),
                ).fetchall()
                for candidate in candidate_rows:
                    if source_ref not in {
                        str(value)
                        for value in _json_list(
                            str(candidate["source_refs_json"])
                        )
                    }:
                        continue
                    connection.execute(
                        """
                        UPDATE memory_intake_candidates
                        SET status = 'stale', updated_at = ?
                        WHERE id = ?
                        """,
                        (now, candidate["id"]),
                    )

            for job_id in nonterminal_checkpoint_jobs:
                connection.execute(
                    """
                    UPDATE memory_intake_boundaries
                    SET status = 'sealed',
                        checkpoint_job_id = NULL,
                        checkpointed_at = NULL
                    WHERE checkpoint_job_id = ?
                      AND transcript_revision_id != ?
                    """,
                    (job_id, revision_id),
                )
            boundary_changed = connection.execute(
                """
                UPDATE memory_intake_boundaries
                SET status = 'stale', stale_at = ?
                WHERE transcript_revision_id = ? AND status != 'stale'
                """,
                (now, revision_id),
            ).rowcount
        return int(changed) + int(boundary_changed)

    def list_jobs(
        self,
        *,
        session_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            parameters.append(session_id)
        if status is not None:
            clauses.append("status = ?")
            parameters.append(status)
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        parameters.append(max(1, min(int(limit), 500)))
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT *
                FROM memory_intake_jobs
                {where}
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                tuple(parameters),
            ).fetchall()
        return [self._job_dict(row) for row in rows]

    def list_candidates(
        self,
        *,
        job_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if job_id is not None:
            clauses.append("job_id = ?")
            parameters.append(job_id)
        if status is not None:
            clauses.append("status = ?")
            parameters.append(status)
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        parameters.append(max(1, min(int(limit), 500)))
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT *
                FROM memory_intake_candidates
                {where}
                ORDER BY created_at DESC, job_id DESC, ordinal
                LIMIT ?
                """,
                tuple(parameters),
            ).fetchall()
        return [self._candidate_dict(row) for row in rows]

    def status(
        self,
        *,
        session_id: str | None = None,
        finalization_id: str | None = None,
        checkpoint_only: bool = False,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        values: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            values.append(session_id)
        if finalization_id is not None:
            clauses.append("finalization_id = ?")
            values.append(finalization_id)
        if checkpoint_only:
            clauses.append(
                "json_extract(input_snapshot_json, '$.checkpointVersion') = 1"
            )
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        parameters = tuple(values)
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT status, COUNT(*) AS job_count
                FROM memory_intake_jobs
                {where}
                GROUP BY status
                """,
                parameters,
            ).fetchall()
            latest = connection.execute(
                f"""
                SELECT *
                FROM memory_intake_jobs
                {where}
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                parameters,
            ).fetchone()
            candidate_where = (
                f"""
                WHERE job_id IN (
                    SELECT id FROM memory_intake_jobs {where}
                )
                """
                if clauses
                else ""
            )
            candidate_rows = connection.execute(
                f"""
                SELECT status, COUNT(*) AS candidate_count
                FROM memory_intake_candidates
                {candidate_where}
                GROUP BY status
                """,
                parameters,
            ).fetchall()
        counts = {
            state: 0
            for state in (
                "queued",
                "running",
                "retry_pending",
                "complete",
                "stale",
                "cancelled",
                "error",
            )
        }
        for row in rows:
            counts[str(row["status"])] = int(row["job_count"])
        candidate_counts = {
            str(row["status"]): int(row["candidate_count"])
            for row in candidate_rows
        }
        counts.update(
            {
                "applied": (
                    candidate_counts.get("applied", 0)
                    + candidate_counts.get("applied_flagged", 0)
                ),
                "held": candidate_counts.get("held", 0),
                "candidateNoOp": candidate_counts.get("no_op", 0),
                "candidateFailed": candidate_counts.get("failed", 0),
            }
        )
        return {
            "counts": counts,
            "backlog": sum(
                counts[state] for state in ("queued", "running", "retry_pending")
            ),
            "latest": self._job_dict(latest) if latest is not None else None,
        }

    def freeze_finalization(self, session_id: str) -> dict[str, Any]:
        """Create or return the immutable close boundary for one session."""

        with self.database.transaction() as connection:
            session = connection.execute(
                """
                SELECT id
                FROM sessions
                WHERE id = ? AND deleted_at IS NULL
                """,
                (session_id,),
            ).fetchone()
            if session is None:
                raise KeyError(session_id)
            existing = connection.execute(
                """
                SELECT *
                FROM session_finalizations
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if existing is not None:
                # Once requested, the original cutoff is authoritative. Recovery
                # must never rebuild it from late transport or audit writes.
                return self._finalization_dict(existing)
            turn_row = connection.execute(
                """
                SELECT COALESCE(MAX(ordinal), 0) AS frozen_ordinal
                FROM transcript_turns
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            revision_rows = connection.execute(
                """
                SELECT revision.id
                FROM transcript_turn_revisions AS revision
                JOIN transcript_turns AS turn ON turn.id = revision.turn_id
                WHERE turn.session_id = ?
                  AND turn.role = 'user'
                  AND revision.lifecycle = 'active'
                ORDER BY turn.ordinal, revision.revision_no
                """,
                (session_id,),
            ).fetchall()
            revision_ids = [str(row["id"]) for row in revision_rows]
            frozen_ordinal = int(turn_row["frozen_ordinal"])
            boundary_hash = sha256_text(
                canonical_json(
                    {
                        "sessionId": session_id,
                        "frozenTurnOrdinal": frozen_ordinal,
                        "revisionIds": revision_ids,
                    }
                )
            )
            now = utc_now()
            finalization_id = stable_id("finalize", session_id, boundary_hash)
            connection.execute(
                """
                INSERT INTO session_finalizations(
                    id, session_id, status, frozen_turn_ordinal,
                    frozen_revision_ids_json, boundary_hash, intake_status,
                    handoff_status, receipt_json, error, requested_at,
                    updated_at, completed_at
                ) VALUES (
                    ?, ?, 'requested', ?, ?, ?, 'queued', 'queued',
                    '{}', NULL, ?, ?, NULL
                )
                """,
                (
                    finalization_id,
                    session_id,
                    frozen_ordinal,
                    canonical_json(revision_ids),
                    boundary_hash,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM session_finalizations WHERE id = ?",
                (finalization_id,),
            ).fetchone()
        return self._finalization_dict(row)

    def update_finalization(
        self,
        finalization_id: str,
        *,
        status: str,
        intake_status: str,
        handoff_status: str,
        receipt: Mapping[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        if status not in {
            "requested",
            "draining",
            "complete",
            "retry_pending",
            "error",
        }:
            raise ValueError("Unsupported session finalization status")
        now = utc_now()
        with self.database.transaction() as connection:
            changed = connection.execute(
                """
                UPDATE session_finalizations
                SET status = ?,
                    intake_status = ?,
                    handoff_status = ?,
                    receipt_json = ?,
                    error = ?,
                    updated_at = ?,
                    completed_at = CASE
                        WHEN ? IN ('complete', 'error') THEN ?
                        ELSE NULL
                    END
                WHERE id = ?
                """,
                (
                    status,
                    str(intake_status),
                    str(handoff_status),
                    canonical_json(dict(receipt or {})),
                    error,
                    now,
                    status,
                    now,
                    finalization_id,
                ),
            ).rowcount
            if not changed:
                raise KeyError(finalization_id)
            row = connection.execute(
                "SELECT * FROM session_finalizations WHERE id = ?",
                (finalization_id,),
            ).fetchone()
        return self._finalization_dict(row)

    @staticmethod
    def _assistant_acts(
        connection: Any,
        *,
        session_id: str,
        assistant_turn_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        ids = list(dict.fromkeys(str(turn_id) for turn_id in assistant_turn_ids))
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        rows = connection.execute(
            f"""
            SELECT id, session_id, ordinal, content, delivery_state,
                   heard_through, author_provider, author_model,
                   authority_role, authorship_cycle_id, triggering_revision_id,
                   created_at
            FROM transcript_turns
            WHERE id IN ({placeholders}) AND role = 'assistant'
            """,
            tuple(ids),
        ).fetchall()
        by_id = {str(row["id"]): row for row in rows}
        acts: list[dict[str, Any]] = []
        for turn_id in ids:
            row = by_id.get(turn_id)
            if row is None:
                raise KeyError(turn_id)
            if str(row["session_id"]) != session_id:
                raise ValueError("Assistant turn does not belong to the session")
            if str(row["authority_role"] or "") == "non_authoritative_preamble":
                continue
            content = str(row["content"])
            heard_through = row["heard_through"]
            if heard_through is not None:
                audible = content[: max(0, min(len(content), int(heard_through)))]
            elif str(row["delivery_state"]) == "complete":
                audible = content
            else:
                audible = ""
            if not audible.strip():
                continue
            acts.append(
                {
                    "ref": f"turn:{row['id']}",
                    "type": "authoritative_assistant_act",
                    "id": str(row["id"]),
                    "ordinal": int(row["ordinal"]),
                    "content": audible,
                    "contentHash": sha256_text(audible),
                    "deliveryState": str(row["delivery_state"]),
                    "heardThrough": row["heard_through"],
                    "authorProvider": row["author_provider"],
                    "authorModel": row["author_model"],
                    "authorshipCycleId": row["authorship_cycle_id"],
                    "triggeringRevisionId": row["triggering_revision_id"],
                    "createdAt": str(row["created_at"]),
                }
            )
        acts.sort(key=lambda item: (int(item["ordinal"]), str(item["id"])))
        return acts

    @staticmethod
    def _action_receipts(
        connection: Any,
        *,
        session_id: str,
        receipt_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        ids = list(dict.fromkeys(str(receipt_id) for receipt_id in receipt_ids))
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        rows = connection.execute(
            f"""
            SELECT id, session_id, action_kind, status, summary,
                   object_refs_json, created_at
            FROM action_receipts
            WHERE id IN ({placeholders})
            """,
            tuple(ids),
        ).fetchall()
        by_id = {str(row["id"]): row for row in rows}
        receipts: list[dict[str, Any]] = []
        for receipt_id in ids:
            row = by_id.get(receipt_id)
            if row is None:
                raise KeyError(receipt_id)
            if str(row["session_id"]) != session_id:
                raise ValueError("Action receipt does not belong to the session")
            if str(row["status"]).casefold() not in SUCCESSFUL_ACTION_STATES:
                continue
            receipts.append(
                {
                    "ref": f"action-receipt:{row['id']}",
                    "type": "successful_action_receipt",
                    "id": str(row["id"]),
                    "actionKind": str(row["action_kind"]),
                    "status": str(row["status"]),
                    "summary": str(row["summary"]),
                    "objectRefs": _json_list(str(row["object_refs_json"])),
                    "createdAt": str(row["created_at"]),
                }
            )
        receipts.sort(key=lambda item: (str(item["createdAt"]), str(item["id"])))
        return receipts

    @staticmethod
    def _snapshot_source_refs(snapshot: Mapping[str, Any]) -> set[str]:
        refs: set[str] = set()
        exchanges = snapshot.get("exchanges")
        if isinstance(exchanges, list):
            for exchange in exchanges:
                if isinstance(exchange, Mapping):
                    refs.update(MemoryIntakeService._snapshot_source_refs(exchange))
        evidence = snapshot.get("userEvidence")
        if isinstance(evidence, Mapping) and evidence.get("ref"):
            refs.add(str(evidence["ref"]))
        for key in ("assistantActs", "actionReceipts"):
            values = snapshot.get(key)
            if not isinstance(values, list):
                continue
            refs.update(
                str(value["ref"])
                for value in values
                if isinstance(value, Mapping) and value.get("ref")
            )
        return refs

    def _checkpoint_create_budget_reached(
        self,
        connection: Any,
        candidate: Any,
    ) -> bool:
        job = connection.execute(
            """
            SELECT input_snapshot_json
            FROM memory_intake_jobs
            WHERE id = ?
            """,
            (candidate["job_id"],),
        ).fetchone()
        if job is None:
            raise KeyError(str(candidate["job_id"]))
        snapshot = _json_object(str(job["input_snapshot_json"]))
        if int(snapshot.get("checkpointVersion") or 0) != 1:
            return False
        budget = max(0, int(snapshot.get("createBudget") or 0))
        rows = connection.execute(
            """
            SELECT raw_candidate_json
            FROM memory_intake_candidates
            WHERE job_id = ?
              AND proposed_action = 'create'
              AND status IN ('applied', 'applied_flagged')
            """,
            (candidate["job_id"],),
        ).fetchall()
        created = 0
        for row in rows:
            raw = _json_object(str(row["raw_candidate_json"]))
            receipt = raw.get("applyReceipt")
            if (
                isinstance(receipt, Mapping)
                and receipt.get("inverseType") == "created_memory"
            ):
                created += 1
        return created >= budget

    @staticmethod
    def _normalize_candidate(
        candidate: Mapping[str, Any],
        *,
        allowed_source_refs: set[str],
    ) -> dict[str, Any]:
        candidate_type = str(candidate.get("candidateType") or "").strip()
        if candidate_type not in INTAKE_CANDIDATE_TYPES:
            raise ValueError(f"Unsupported intake candidate type: {candidate_type}")
        action = str(candidate.get("proposedAction") or "create").strip()
        if action not in INTAKE_ACTIONS:
            raise ValueError(f"Unsupported intake action: {action}")
        disposition = str(candidate.get("disposition") or "apply").strip()
        if disposition not in INTAKE_DISPOSITIONS:
            raise ValueError(f"Unsupported intake disposition: {disposition}")
        content = str(candidate.get("content") or "").strip()
        if not content and action != "no_op":
            raise ValueError("Intake candidate content is required")
        confidence = float(candidate.get("confidence", 0.5))
        if not 0 <= confidence <= 1:
            raise ValueError("Intake candidate confidence must be between 0 and 1")
        claim_metadata = candidate.get("claimMetadata") or {}
        if not isinstance(claim_metadata, Mapping):
            raise ValueError("Intake claimMetadata must be an object")
        source_refs = MemoryIntakeService._string_list(candidate.get("sourceRefs"))
        target_memory_ids = MemoryIntakeService._string_list(
            candidate.get("targetMemoryIds")
        )
        target_version_ids = MemoryIntakeService._string_list(
            candidate.get("targetVersionIds")
        )
        target_refs = {f"memory-version:{value}" for value in target_version_ids}
        if not source_refs:
            raise ValueError("Intake candidate requires exact source evidence")
        if not set(source_refs) & allowed_source_refs:
            raise ValueError(
                "Intake candidate must cite the frozen conversational exchange"
            )
        unknown_refs = set(source_refs) - allowed_source_refs - target_refs
        if unknown_refs:
            raise ValueError(
                "Intake candidate cited evidence outside the frozen exchange: "
                + ", ".join(sorted(unknown_refs))
            )
        if action in {"update", "merge"} and (
            not target_memory_ids
            or len(target_memory_ids) != len(target_version_ids)
        ):
            raise ValueError(
                "Update and merge candidates require aligned exact targets"
            )
        consent_scopes = MemoryIntakeService._string_list(
            candidate.get("consentScopes") or DEFAULT_MEMORY_SCOPES
        )
        unsupported_scopes = set(consent_scopes) - set(DEFAULT_MEMORY_SCOPES)
        if unsupported_scopes:
            raise ValueError(
                "Intake cannot grant non-private consent scopes: "
                + ", ".join(sorted(unsupported_scopes))
            )
        if "store" not in consent_scopes:
            raise ValueError("Retained memory requires the store consent scope")
        return {
            "candidateType": candidate_type,
            "subject": str(candidate.get("subject") or "user").strip() or "user",
            "content": content,
            "importance": str(candidate.get("importance") or "normal"),
            "sensitivity": str(candidate.get("sensitivity") or "normal"),
            "confidence": confidence,
            "confidenceBasis": str(
                candidate.get("confidenceBasis") or "deepseek_memory_intake"
            ),
            "claimMetadata": dict(claim_metadata),
            "sourceRefs": source_refs,
            "consentScopes": consent_scopes,
            "explicitlyRequested": bool(candidate.get("explicitlyRequested", False)),
            "proposedAction": action,
            "disposition": disposition,
            "targetMemoryIds": target_memory_ids,
            "targetVersionIds": target_version_ids,
            "rationale": str(candidate.get("rationale") or "").strip(),
        }

    def _apply_create(self, connection: Any, candidate: Any) -> None:
        source_refs = [
            str(value) for value in _json_list(str(candidate["source_refs_json"]))
        ]
        duplicate = self._find_duplicate_in_connection(
            connection,
            str(candidate["content"]),
            source_refs,
        )
        if duplicate is not None:
            self._set_candidate_status(
                connection,
                str(candidate["id"]),
                status="no_op",
                memory_id=str(duplicate["memory_id"]),
                version_id=str(duplicate["version_id"]),
                applied=True,
            )
            return
        memory_id, version_id = self.memories._create_in_transaction(
            connection,
            kind=str(candidate["candidate_type"]),
            subject=str(candidate["subject"]),
            content=str(candidate["content"]),
            importance=str(candidate["importance"]),
            confidence=float(candidate["confidence"]),
            confidence_basis=str(candidate["confidence_basis"]),
            source_refs=source_refs,
            consent_scopes=[
                str(value)
                for value in _json_list(str(candidate["consent_scopes_json"]))
            ],
            sensitivity=str(candidate["sensitivity"]),
            claim_metadata=_json_object(str(candidate["claim_metadata_json"])),
            lifecycle="active",
            created_by="deepseek_memory_intake",
            event_metadata={"intakeCandidateId": str(candidate["id"])},
        )
        self._record_intake_review(
            connection,
            candidate=candidate,
            memory_id=memory_id,
            version_id=version_id,
        )
        self._store_apply_receipt(
            connection,
            str(candidate["id"]),
            {
                "inverseType": "created_memory",
                "memoryId": memory_id,
                "resultVersionId": version_id,
                "expectedPostState": self._memory_state_in_connection(
                    connection,
                    memory_id,
                ),
            },
        )
        self._set_candidate_status(
            connection,
            str(candidate["id"]),
            status=(
                "applied_flagged"
                if str(candidate["disposition"]) == "apply_and_flag"
                else "applied"
            ),
            memory_id=memory_id,
            version_id=version_id,
            applied=True,
        )

    def _apply_update_or_merge(self, connection: Any, candidate: Any) -> None:
        memory_ids = [
            str(value)
            for value in _json_list(str(candidate["target_memory_ids_json"]))
        ]
        version_ids = [
            str(value)
            for value in _json_list(str(candidate["target_version_ids_json"]))
        ]
        if not memory_ids or len(memory_ids) != len(version_ids):
            raise ValueError("Intake update targets are incomplete")
        rollback_snapshots = self._rollback_snapshots(connection, memory_ids)
        for memory_id, version_id in zip(memory_ids, version_ids, strict=True):
            row = connection.execute(
                """
                SELECT current_version_id, lifecycle
                FROM memory_items
                WHERE id = ?
                """,
                (memory_id,),
            ).fetchone()
            if (
                row is None
                or str(row["lifecycle"]) != "active"
                or str(row["current_version_id"]) != version_id
            ):
                raise ValueError("Intake candidate targets a stale memory version")
        survivor_id = memory_ids[0]
        source_refs = [
            str(value) for value in _json_list(str(candidate["source_refs_json"]))
        ]
        changes = {
            "kind": str(candidate["candidate_type"]),
            "subject": str(candidate["subject"]),
            "content": str(candidate["content"]),
            "importance": str(candidate["importance"]),
            "confidence": float(candidate["confidence"]),
            "confidenceBasis": str(candidate["confidence_basis"]),
            "claimMetadata": _json_object(str(candidate["claim_metadata_json"])),
        }
        self.memories._validate_memory_changes(changes)
        version_id = self.memories._update_in_transaction(
            connection,
            survivor_id,
            changes=changes,
            source_refs=source_refs,
            actor="deepseek_memory_intake",
            event_metadata={
                "intakeCandidateId": str(candidate["id"]),
                "mergedMemoryIds": (
                    memory_ids[1:]
                    if str(candidate["proposed_action"]) == "merge"
                    else []
                ),
            },
        )
        connection.execute(
            """
            UPDATE memory_items
            SET sensitivity = ?
            WHERE id = ?
            """,
            (str(candidate["sensitivity"]), survivor_id),
        )
        connection.execute(
            "DELETE FROM memory_consent WHERE memory_id = ?",
            (survivor_id,),
        )
        connection.executemany(
            "INSERT INTO memory_consent(memory_id, scope) VALUES (?, ?)",
            [
                (survivor_id, str(scope))
                for scope in _json_list(str(candidate["consent_scopes_json"]))
            ],
        )
        if str(candidate["proposed_action"]) == "merge":
            for merged_id in memory_ids[1:]:
                self.memories._soft_delete_in_transaction(
                    connection,
                    merged_id,
                    actor="deepseek_memory_intake",
                    metadata={
                        "intakeCandidateId": str(candidate["id"]),
                        "mergedIntoMemoryId": survivor_id,
                    },
                )
        self._record_intake_review(
            connection,
            candidate=candidate,
            memory_id=survivor_id,
            version_id=version_id,
        )
        self._store_apply_receipt(
            connection,
            str(candidate["id"]),
            {
                "inverseType": "restore_memories",
                "resultVersionId": version_id,
                "snapshots": rollback_snapshots,
                "expectedPostStates": [
                    self._memory_state_in_connection(connection, memory_id)
                    for memory_id in memory_ids
                ],
            },
        )
        self._set_candidate_status(
            connection,
            str(candidate["id"]),
            status=(
                "applied_flagged"
                if str(candidate["disposition"]) == "apply_and_flag"
                else "applied"
            ),
            memory_id=survivor_id,
            version_id=version_id,
            applied=True,
        )

    @staticmethod
    def _rollback_snapshots(
        connection: Any,
        memory_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        snapshots: list[dict[str, Any]] = []
        for memory_id in memory_ids:
            row = connection.execute(
                """
                SELECT item.id, item.kind, item.subject, item.lifecycle,
                       item.importance, item.sensitivity,
                       item.current_version_id, item.soft_deleted_at,
                       version.content
                FROM memory_items AS item
                JOIN memory_versions AS version
                  ON version.id = item.current_version_id
                WHERE item.id = ?
                """,
                (memory_id,),
            ).fetchone()
            if row is None:
                raise KeyError(memory_id)
            scopes = connection.execute(
                """
                SELECT scope
                FROM memory_consent
                WHERE memory_id = ?
                ORDER BY scope
                """,
                (memory_id,),
            ).fetchall()
            snapshots.append(
                {
                    "id": str(row["id"]),
                    "kind": str(row["kind"]),
                    "subject": str(row["subject"]),
                    "lifecycle": str(row["lifecycle"]),
                    "importance": str(row["importance"]),
                    "sensitivity": str(row["sensitivity"]),
                    "currentVersionId": str(row["current_version_id"]),
                    "softDeletedAt": row["soft_deleted_at"],
                    "content": str(row["content"]),
                    "consentScopes": [str(scope["scope"]) for scope in scopes],
                }
            )
        return snapshots

    @staticmethod
    def _memory_state_in_connection(
        connection: Any,
        memory_id: str,
    ) -> dict[str, Any]:
        row = connection.execute(
            """
            SELECT id, kind, subject, lifecycle, importance, sensitivity,
                   current_version_id, updated_at, soft_deleted_at
            FROM memory_items
            WHERE id = ? AND lifecycle != 'purged'
            """,
            (memory_id,),
        ).fetchone()
        if row is None:
            raise KeyError(memory_id)
        scopes = connection.execute(
            """
            SELECT scope
            FROM memory_consent
            WHERE memory_id = ?
            ORDER BY scope
            """,
            (memory_id,),
        ).fetchall()
        return {
            "id": str(row["id"]),
            "kind": str(row["kind"]),
            "subject": str(row["subject"]),
            "lifecycle": str(row["lifecycle"]),
            "importance": str(row["importance"]),
            "sensitivity": str(row["sensitivity"]),
            "currentVersionId": str(row["current_version_id"]),
            "updatedAt": str(row["updated_at"]),
            "softDeletedAt": row["soft_deleted_at"],
            "consentScopes": [str(scope["scope"]) for scope in scopes],
        }

    @classmethod
    def _assert_candidate_post_states(
        cls,
        connection: Any,
        raw_states: Any,
    ) -> None:
        if not isinstance(raw_states, list) or not raw_states:
            raise ValueError("The intake rollback post-state receipt is unavailable.")
        for state in raw_states:
            if not isinstance(state, Mapping) or not state.get("id"):
                raise ValueError("The intake rollback post-state receipt is invalid.")
            current = cls._memory_state_in_connection(
                connection,
                str(state["id"]),
            )
            if canonical_json(current) != canonical_json(dict(state)):
                raise ValueError(
                    f"Memory {state['id']} changed and cannot be rolled back."
                )

    @staticmethod
    def _store_apply_receipt(
        connection: Any,
        candidate_id: str,
        receipt: Mapping[str, Any],
    ) -> None:
        row = connection.execute(
            """
            SELECT raw_candidate_json
            FROM memory_intake_candidates
            WHERE id = ?
            """,
            (candidate_id,),
        ).fetchone()
        raw = _json_object(str(row["raw_candidate_json"])) if row is not None else {}
        provider_candidate = (
            raw.get("providerCandidate")
            if isinstance(raw.get("providerCandidate"), Mapping)
            else raw
        )
        connection.execute(
            """
            UPDATE memory_intake_candidates
            SET raw_candidate_json = ?
            WHERE id = ?
            """,
            (
                canonical_json(
                    {
                        "providerCandidate": dict(provider_candidate),
                        "applyReceipt": dict(receipt),
                    }
                ),
                candidate_id,
            ),
        )

    def _rollback_candidate_in_transaction(
        self,
        connection: Any,
        candidate: Any,
    ) -> None:
        raw = _json_object(str(candidate["raw_candidate_json"]))
        receipt = raw.get("applyReceipt")
        if not isinstance(receipt, Mapping):
            raise ValueError("This intake candidate has no rollback receipt.")
        inverse_type = str(receipt.get("inverseType") or "")
        if inverse_type == "created_memory":
            memory_id = str(receipt.get("memoryId") or "")
            result_version_id = str(receipt.get("resultVersionId") or "")
            expected_post_state = receipt.get("expectedPostState")
            try:
                self._assert_candidate_post_states(
                    connection,
                    [expected_post_state],
                )
            except (KeyError, ValueError) as error:
                raise ValueError(
                    "The applied intake memory changed and cannot roll back."
                ) from error
            if str(expected_post_state.get("currentVersionId")) != result_version_id:
                raise ValueError("The intake rollback receipt is inconsistent.")
            self.memories._soft_delete_in_transaction(
                connection,
                memory_id,
                actor="lead_architect",
                metadata={"intakeCandidateRollback": str(candidate["id"])},
            )
        elif inverse_type == "restore_memories":
            result_version_id = str(receipt.get("resultVersionId") or "")
            survivor_id = str(candidate["result_memory_id"] or "")
            expected_post_states = receipt.get("expectedPostStates")
            self._assert_candidate_post_states(
                connection,
                expected_post_states,
            )
            survivor_state = next(
                (
                    state
                    for state in expected_post_states
                    if isinstance(state, Mapping)
                    and str(state.get("id")) == survivor_id
                ),
                None,
            )
            if (
                survivor_state is None
                or str(survivor_state.get("currentVersionId"))
                != result_version_id
            ):
                raise ValueError("The intake rollback receipt is inconsistent.")
            snapshots = receipt.get("snapshots")
            if not isinstance(snapshots, list) or not snapshots:
                raise ValueError("The intake rollback snapshots are unavailable.")
            for snapshot in snapshots:
                if not isinstance(snapshot, Mapping):
                    continue
                memory_id = str(snapshot["id"])
                version_id = str(snapshot["currentVersionId"])
                connection.execute(
                    """
                    UPDATE memory_items
                    SET kind = ?, subject = ?, lifecycle = ?, importance = ?,
                        sensitivity = ?, current_version_id = ?,
                        soft_deleted_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        str(snapshot["kind"]),
                        str(snapshot["subject"]),
                        str(snapshot["lifecycle"]),
                        str(snapshot["importance"]),
                        str(snapshot["sensitivity"]),
                        version_id,
                        snapshot.get("softDeletedAt"),
                        utc_now(),
                        memory_id,
                    ),
                )
                connection.execute(
                    "DELETE FROM memory_consent WHERE memory_id = ?",
                    (memory_id,),
                )
                connection.executemany(
                    "INSERT INTO memory_consent(memory_id, scope) VALUES (?, ?)",
                    [
                        (memory_id, str(scope))
                        for scope in snapshot.get("consentScopes") or []
                    ],
                )
                connection.execute(
                    "DELETE FROM memory_fts WHERE memory_id = ?",
                    (memory_id,),
                )
                if str(snapshot["lifecycle"]) == "active":
                    connection.execute(
                        "INSERT INTO memory_fts(memory_id, content) VALUES (?, ?)",
                        (memory_id, str(snapshot["content"])),
                    )
                self.memories._event(
                    connection,
                    memory_id,
                    "version_reactivated",
                    "lead_architect",
                    {
                        "memoryVersionId": version_id,
                        "intakeCandidateRollback": str(candidate["id"]),
                    },
                )
        else:
            raise ValueError("Unsupported intake rollback receipt.")
        connection.execute(
            """
            UPDATE memory_intake_candidates
            SET status = 'no_op', updated_at = ?,
                error = 'Rolled back by the Lead Architect.'
            WHERE id = ?
            """,
            (utc_now(), candidate["id"]),
        )

    @staticmethod
    def _record_intake_review(
        connection: Any,
        *,
        candidate: Any,
        memory_id: str,
        version_id: str,
    ) -> None:
        source_refs = _json_list(str(candidate["source_refs_json"]))
        connection.execute(
            """
            INSERT INTO memory_reviews(
                id, memory_id, memory_version_id, background_run_id,
                review_state, rationale, reviewed_by, reviewed_session_id,
                source_ref, created_at
            ) VALUES (?, ?, ?, NULL, 'accepted', ?, 'deepseek_memory_intake',
                      NULL, ?, ?)
            """,
            (
                new_id("mreview"),
                memory_id,
                version_id,
                str(candidate["rationale"]) or "DeepSeek hybrid memory checkpoint.",
                str(source_refs[0]),
                utc_now(),
            ),
        )

    @staticmethod
    def _set_candidate_status(
        connection: Any,
        candidate_id: str,
        *,
        status: str,
        memory_id: str | None = None,
        version_id: str | None = None,
        applied: bool = False,
    ) -> None:
        now = utc_now()
        connection.execute(
            """
            UPDATE memory_intake_candidates
            SET status = ?,
                result_memory_id = COALESCE(?, result_memory_id),
                result_memory_version_id =
                    COALESCE(?, result_memory_version_id),
                updated_at = ?,
                applied_at = CASE WHEN ? THEN ? ELSE applied_at END,
                error = NULL
            WHERE id = ?
            """,
            (
                status,
                memory_id,
                version_id,
                now,
                int(applied),
                now,
                candidate_id,
            ),
        )

    @staticmethod
    def _find_duplicate_in_connection(
        connection: Any,
        content: str,
        source_refs: Iterable[str],
    ) -> dict[str, str] | None:
        rows = connection.execute(
            """
            SELECT item.id AS memory_id, version.id AS version_id,
                   version.content
            FROM memory_items AS item
            JOIN memory_versions AS version ON version.id = item.current_version_id
            WHERE item.lifecycle = 'active'
            ORDER BY item.created_at, item.id
            """
        ).fetchall()
        for row in rows:
            existing_sources = connection.execute(
                """
                SELECT source_ref
                FROM memory_sources
                WHERE memory_version_id = ?
                """,
                (row["version_id"],),
            ).fetchall()
            if memory_contents_are_duplicate(
                content,
                str(row["content"]),
                candidate_source_refs=source_refs,
                existing_source_refs=[
                    str(source["source_ref"]) for source in existing_sources
                ],
            ):
                return {
                    "memory_id": str(row["memory_id"]),
                    "version_id": str(row["version_id"]),
                }
        return None

    @staticmethod
    def _candidate_counts_in_connection(
        connection: Any,
        job_id: str,
    ) -> dict[str, int]:
        rows = connection.execute(
            """
            SELECT status, COUNT(*) AS candidate_count
            FROM memory_intake_candidates
            WHERE job_id = ?
            GROUP BY status
            """,
            (job_id,),
        ).fetchall()
        return {
            str(row["status"]): int(row["candidate_count"])
            for row in rows
        }

    @staticmethod
    def _string_list(value: Any) -> list[str]:
        if not isinstance(value, (list, tuple)):
            return []
        return list(
            dict.fromkeys(
                str(item).strip()
                for item in value
                if str(item).strip()
            )
        )

    @staticmethod
    def _job_dict(row: Any) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "sessionId": str(row["session_id"]),
            "userTurnId": str(row["user_turn_id"]),
            "transcriptRevisionId": row["transcript_revision_id"],
            "finalizationId": row["finalization_id"],
            "jobKind": str(row["job_kind"]),
            "exchangeFingerprint": str(row["exchange_fingerprint"]),
            "status": str(row["status"]),
            "inputSnapshot": _json_object(str(row["input_snapshot_json"])),
            "pageCursor": (
                _json_object(str(row["page_cursor_json"]))
                if row["page_cursor_json"]
                else None
            ),
            "resultSummary": (
                _json_object(str(row["result_summary_json"]))
                if row["result_summary_json"]
                else None
            ),
            "attemptNo": int(row["attempt_no"]),
            "notBefore": str(row["not_before"]),
            "leaseExpiresAt": row["lease_expires_at"],
            "errorCode": row["error_code"],
            "error": row["error"],
            "createdAt": str(row["created_at"]),
            "startedAt": row["started_at"],
            "updatedAt": str(row["updated_at"]),
            "completedAt": row["completed_at"],
        }

    @staticmethod
    def _boundary_dict(row: Any) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "sessionId": str(row["session_id"]),
            "userTurnId": str(row["user_turn_id"]),
            "transcriptRevisionId": str(row["transcript_revision_id"]),
            "responseCycleId": row["response_cycle_id"],
            "exchangeKey": str(row["exchange_key"]),
            "status": str(row["status"]),
            "snapshot": _json_object(str(row["snapshot_json"])),
            "snapshotHash": str(row["snapshot_hash"]),
            "checkpointJobId": row["checkpoint_job_id"],
            "finalizationId": row["finalization_id"],
            "createdAt": str(row["created_at"]),
            "sealedAt": str(row["sealed_at"]),
            "checkpointedAt": row["checkpointed_at"],
            "staleAt": row["stale_at"],
        }

    @staticmethod
    def _candidate_dict(row: Any) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "jobId": str(row["job_id"]),
            "ordinal": int(row["ordinal"]),
            "candidateFingerprint": str(row["candidate_fingerprint"]),
            "candidateType": str(row["candidate_type"]),
            "subject": str(row["subject"]),
            "content": str(row["content"]),
            "importance": str(row["importance"]),
            "sensitivity": str(row["sensitivity"]),
            "confidence": float(row["confidence"]),
            "confidenceBasis": str(row["confidence_basis"]),
            "claimMetadata": _json_object(str(row["claim_metadata_json"])),
            "sourceRefs": _json_list(str(row["source_refs_json"])),
            "consentScopes": _json_list(str(row["consent_scopes_json"])),
            "explicitlyRequested": bool(row["explicitly_requested"]),
            "proposedAction": str(row["proposed_action"]),
            "disposition": str(row["disposition"]),
            "targetMemoryIds": _json_list(str(row["target_memory_ids_json"])),
            "targetVersionIds": _json_list(str(row["target_version_ids_json"])),
            "rationale": str(row["rationale"]),
            "status": str(row["status"]),
            "resultMemoryId": row["result_memory_id"],
            "resultMemoryVersionId": row["result_memory_version_id"],
            "error": row["error"],
            "createdAt": str(row["created_at"]),
            "updatedAt": str(row["updated_at"]),
            "appliedAt": row["applied_at"],
        }

    @staticmethod
    def _finalization_dict(row: Any) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "sessionId": str(row["session_id"]),
            "status": str(row["status"]),
            "frozenTurnOrdinal": int(row["frozen_turn_ordinal"]),
            "frozenRevisionIds": _json_list(
                str(row["frozen_revision_ids_json"])
            ),
            "boundaryHash": str(row["boundary_hash"]),
            "intakeStatus": str(row["intake_status"]),
            "handoffStatus": str(row["handoff_status"]),
            "receipt": _json_object(str(row["receipt_json"])),
            "error": row["error"],
            "requestedAt": str(row["requested_at"]),
            "updatedAt": str(row["updated_at"]),
            "completedAt": row["completed_at"],
        }
