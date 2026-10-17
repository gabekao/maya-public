from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from maya.db import Database
from maya.util import new_id, sha256_text, stable_id, utc_now

_SURFACE_ONLY = re.compile(r"[^\w]+", re.UNICODE)


class StaleTranscriptRevisionError(RuntimeError):
    pass


class SessionService:
    def __init__(self, database: Database, transcript_default_days: int = 90):
        self.database = database
        self.transcript_default_days = transcript_default_days
        self._intake_service: Any | None = None
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO app_meta(key, value)
                VALUES ('transcript_default_days', ?)
                """,
                (str(transcript_default_days),),
            )

    def set_intake_service(self, intake_service: Any | None) -> None:
        """Attach hybrid intake without creating a construction-time cycle."""

        self._intake_service = intake_service

    def reconcile_memory_intake(self, session_id: str) -> None:
        """Nudge the durable intake queue after a stable exchange changes."""

        if self._intake_service is None or not self._memory_intake_open(session_id):
            return

        try:
            self._intake_service.reconcile_session(session_id)
        except (KeyError, ValueError):
            # Provider-independent reconciliation is also retried by the
            # long-lived intake worker; it must not interrupt conversation.
            return

    def _memory_intake_open(self, session_id: str) -> bool:
        with self.database.connect() as connection:
            eligible = connection.execute(
                """
                SELECT 1
                FROM sessions AS session
                WHERE session.id = ?
                  AND session.status = 'active'
                  AND session.deleted_at IS NULL
                  AND NOT EXISTS (
                      SELECT 1
                      FROM session_finalizations AS finalization
                      WHERE finalization.session_id = session.id
                  )
                """,
                (session_id,),
            ).fetchone()
        return eligible is not None

    def retention_days(self) -> int:
        value = self.database.scalar(
            "SELECT value FROM app_meta WHERE key = 'transcript_default_days'"
        )
        return self.transcript_default_days if value is None else int(value)

    def set_retention_days(self, days: int) -> None:
        if days < -1:
            raise ValueError("Transcript retention must be -1 or a non-negative day count")
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO app_meta(key, value)
                VALUES ('transcript_default_days', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(days),),
            )

    def start(
        self,
        identity_hash: str,
        continued_from_session_id: str | None = None,
        conversation_brain: str = "deepseek",
    ) -> dict[str, Any]:
        if continued_from_session_id and self.get(continued_from_session_id) is None:
            raise KeyError(continued_from_session_id)
        if conversation_brain not in {"glm", "deepseek"}:
            raise ValueError("Conversation brain must be glm or deepseek")
        session_id = new_id("session")
        now = utc_now()
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO sessions(
                    id, status, identity_hash, continued_from_session_id,
                    conversation_brain,
                    started_at, ended_at, deleted_at
                )
                VALUES (?, 'active', ?, ?, ?, ?, NULL, NULL)
                """,
                (
                    session_id,
                    identity_hash,
                    continued_from_session_id,
                    conversation_brain,
                    now,
                ),
            )
        return {
            "id": session_id,
            "status": "active",
            "identityHash": identity_hash,
            "continuedFromSessionId": continued_from_session_id,
            "conversationBrain": conversation_brain,
            "startedAt": now,
        }

    def set_conversation_brain(
        self,
        session_id: str,
        conversation_brain: str,
    ) -> dict[str, Any]:
        if conversation_brain not in {"glm", "deepseek"}:
            raise ValueError("Conversation brain must be glm or deepseek")
        with self.database.transaction() as connection:
            changed = connection.execute(
                """
                UPDATE sessions
                SET conversation_brain = ?
                WHERE id = ? AND status = 'active' AND deleted_at IS NULL
                """,
                (conversation_brain, session_id),
            ).rowcount
        if not changed:
            raise KeyError(session_id)
        session = self.get(session_id)
        if session is None:
            raise KeyError(session_id)
        return session

    def close(self, session_id: str) -> None:
        with self.database.transaction() as connection:
            changed = connection.execute(
                """
                UPDATE sessions
                SET status = 'closed', ended_at = ?
                WHERE id = ? AND status = 'active'
                """,
                (utc_now(), session_id),
            ).rowcount
            if not changed:
                raise KeyError(session_id)

    def get(self, session_id: str) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "status": row["status"],
            "identityHash": row["identity_hash"],
            "continuedFromSessionId": row["continued_from_session_id"],
            "conversationBrain": row["conversation_brain"],
            "startedAt": row["started_at"],
            "endedAt": row["ended_at"],
            "deletedAt": row["deleted_at"],
        }

    def save_handoff(
        self,
        session_id: str,
        *,
        identity_hash: str,
        summary: str,
        current_position: str,
        open_loops: list[str],
        source_turn_ids: list[str],
        created_by: str = "maya_consolidation",
    ) -> dict[str, Any]:
        session = self.get(session_id)
        if (
            session is None
            or session["status"] != "closed"
            or session["deletedAt"] is not None
        ):
            raise KeyError(session_id)
        normalized_summary = " ".join(str(summary).split()).strip()
        if not normalized_summary:
            raise ValueError("Session handoff requires a non-empty summary")
        normalized_position = " ".join(str(current_position).split()).strip()
        normalized_loops = list(
            dict.fromkeys(
                " ".join(str(item).split()).strip()
                for item in open_loops
                if " ".join(str(item).split()).strip()
            )
        )
        normalized_turn_ids = list(
            dict.fromkeys(
                str(turn_id).strip()
                for turn_id in source_turn_ids
                if str(turn_id).strip()
            )
        )
        if not normalized_turn_ids:
            raise ValueError("Session handoff requires source turn IDs")
        handoff_id = stable_id("session-handoff", session_id)
        now = utc_now()
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO session_handoffs(
                    id, source_session_id, identity_hash, summary,
                    current_position, open_loops_json, source_turn_ids_json,
                    created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_session_id) DO UPDATE SET
                    id = excluded.id,
                    identity_hash = excluded.identity_hash,
                    summary = excluded.summary,
                    current_position = excluded.current_position,
                    open_loops_json = excluded.open_loops_json,
                    source_turn_ids_json = excluded.source_turn_ids_json,
                    created_by = excluded.created_by,
                    created_at = excluded.created_at
                """,
                (
                    handoff_id,
                    session_id,
                    identity_hash,
                    normalized_summary,
                    normalized_position,
                    json.dumps(normalized_loops, ensure_ascii=False),
                    json.dumps(normalized_turn_ids),
                    created_by,
                    now,
                ),
            )
        handoff = self.get_handoff(session_id)
        if handoff is None:
            raise RuntimeError("Session handoff was not persisted")
        return handoff

    def get_handoff(self, source_session_id: str) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT handoff.*
                FROM session_handoffs AS handoff
                JOIN sessions AS source ON source.id = handoff.source_session_id
                WHERE handoff.source_session_id = ?
                  AND source.deleted_at IS NULL
                """,
                (source_session_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            open_loops = json.loads(row["open_loops_json"])
            source_turn_ids = json.loads(row["source_turn_ids_json"])
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not isinstance(open_loops, list) or not isinstance(source_turn_ids, list):
            return None
        return {
            "id": row["id"],
            "sourceSessionId": row["source_session_id"],
            "identityHash": row["identity_hash"],
            "summary": row["summary"],
            "currentPosition": row["current_position"],
            "openLoops": [str(item) for item in open_loops],
            "sourceTurnIds": [str(item) for item in source_turn_ids],
            "createdBy": row["created_by"],
            "createdAt": row["created_at"],
        }

    def startup_frame(self, session_id: str) -> dict[str, Any] | None:
        current = self.get(session_id)
        if current is None:
            raise KeyError(session_id)
        if current["continuedFromSessionId"] is not None:
            return None
        started_at = str(current["startedAt"])
        with self.database.connect() as connection:
            previous_started = connection.execute(
                """
                SELECT s.*,
                       COALESCE(
                           (SELECT MAX(turn.created_at)
                            FROM transcript_turns AS turn
                            WHERE turn.session_id = s.id),
                           s.started_at
                       ) AS last_activity_at
                FROM sessions AS s
                WHERE s.id != ?
                  AND s.deleted_at IS NULL
                  AND s.started_at <= ?
                ORDER BY s.started_at DESC, s.rowid DESC
                LIMIT 1
                """,
                (session_id, started_at),
            ).fetchone()
            previous_closed = connection.execute(
                """
                SELECT s.*,
                       COALESCE(
                           (SELECT MAX(turn.created_at)
                            FROM transcript_turns AS turn
                            WHERE turn.session_id = s.id),
                           s.started_at
                       ) AS last_activity_at
                FROM sessions AS s
                WHERE s.id != ?
                  AND s.deleted_at IS NULL
                  AND s.status = 'closed'
                  AND s.ended_at IS NOT NULL
                  AND s.ended_at <= ?
                ORDER BY s.ended_at DESC, s.rowid DESC
                LIMIT 1
                """,
                (session_id, started_at),
            ).fetchone()
        previous_started_context = (
            None
            if previous_started is None
            else {
                "id": previous_started["id"],
                "status": previous_started["status"],
                "startedAt": previous_started["started_at"],
                "lastActivityAt": previous_started["last_activity_at"],
                "endedAt": previous_started["ended_at"],
                "elapsedSinceStartedSeconds": self._elapsed_seconds(
                    started_at,
                    previous_started["started_at"],
                ),
            }
        )
        previous_closed_context = (
            None
            if previous_closed is None
            else {
                "id": previous_closed["id"],
                "startedAt": previous_closed["started_at"],
                "lastActivityAt": previous_closed["last_activity_at"],
                "endedAt": previous_closed["ended_at"],
                "elapsedSinceClosedSeconds": self._elapsed_seconds(
                    started_at,
                    previous_closed["ended_at"],
                ),
            }
        )
        handoff = (
            self.get_handoff(str(previous_closed["id"]))
            if previous_closed is not None
            else None
        )
        return {
            "kind": "fresh_root_conversation",
            "asOfSessionStartedAt": started_at,
            "previousStartedSession": previous_started_context,
            "previousClosedSession": previous_closed_context,
            "handoff": handoff,
        }

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        bounded_limit = max(1, min(500, limit))
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM transcript_turns t
                        WHERE t.session_id = s.id) AS turn_count,
                       (SELECT content FROM transcript_turns t
                        WHERE t.session_id = s.id AND t.role = 'user'
                        ORDER BY t.ordinal LIMIT 1) AS first_user_content,
                       (SELECT content FROM transcript_turns t
                        WHERE t.session_id = s.id
                        ORDER BY t.ordinal DESC LIMIT 1) AS last_content,
                       COALESCE(
                           (SELECT created_at FROM transcript_turns t
                            WHERE t.session_id = s.id
                            ORDER BY t.ordinal DESC LIMIT 1),
                           s.started_at
                       ) AS last_activity_at,
                       (
                           EXISTS(
                               SELECT 1 FROM voice_sessions v
                               WHERE v.session_id = s.id
                           ) OR EXISTS(
                               SELECT 1 FROM evi_sessions e
                               WHERE e.session_id = s.id
                           )
                       ) AS has_voice
                FROM sessions s
                WHERE s.deleted_at IS NULL
                ORDER BY last_activity_at DESC
                LIMIT ?
                """,
                (bounded_limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "status": row["status"],
                "identityHash": row["identity_hash"],
                "continuedFromSessionId": row["continued_from_session_id"],
                "conversationBrain": row["conversation_brain"],
                "title": _conversation_title(row["first_user_content"]),
                "preview": str(row["last_content"] or "")[:180],
                "turnCount": int(row["turn_count"]),
                "transport": "voice" if row["has_voice"] else "text",
                "startedAt": row["started_at"],
                "lastActivityAt": row["last_activity_at"],
                "endedAt": row["ended_at"],
                "deletedAt": row["deleted_at"],
            }
            for row in rows
        ]

    def summary(self) -> dict[str, Any]:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS recorded_total,
                    SUM(CASE WHEN deleted_at IS NULL THEN 1 ELSE 0 END) AS visible,
                    SUM(CASE WHEN deleted_at IS NOT NULL THEN 1 ELSE 0 END) AS deleted,
                    SUM(CASE
                        WHEN deleted_at IS NULL AND status = 'active' THEN 1 ELSE 0
                    END) AS active,
                    SUM(CASE
                        WHEN deleted_at IS NULL AND status = 'closed' THEN 1 ELSE 0
                    END) AS closed,
                    SUM(CASE
                        WHEN EXISTS(
                            SELECT 1 FROM transcript_turns t
                            WHERE t.session_id = sessions.id
                        ) OR EXISTS(
                            SELECT 1 FROM transcript_turn_tombstones x
                            WHERE x.session_id = sessions.id
                        ) THEN 1 ELSE 0
                    END) AS with_content,
                    SUM(CASE
                        WHEN deleted_at IS NULL AND (
                            EXISTS(
                                SELECT 1 FROM voice_sessions v
                                WHERE v.session_id = sessions.id
                            ) OR EXISTS(
                                SELECT 1 FROM evi_sessions e
                                WHERE e.session_id = sessions.id
                            )
                        ) THEN 1 ELSE 0
                    END) AS visible_voice,
                    SUM(CASE
                        WHEN continued_from_session_id IS NOT NULL THEN 1 ELSE 0
                    END) AS continuations,
                    MIN(started_at) AS first_started_at,
                    MAX(started_at) AS last_started_at
                FROM sessions
                """
            ).fetchone()
            retained_turns = int(
                connection.execute(
                    "SELECT COUNT(*) FROM transcript_turns"
                ).fetchone()[0]
            )
        recorded_total = int(row["recorded_total"] or 0)
        visible = int(row["visible"] or 0)
        with_content = int(row["with_content"] or 0)
        visible_voice = int(row["visible_voice"] or 0)
        return {
            "recordedTotal": recorded_total,
            "withConversationContent": with_content,
            "empty": max(0, recorded_total - with_content),
            "visible": visible,
            "deleted": int(row["deleted"] or 0),
            "active": int(row["active"] or 0),
            "closed": int(row["closed"] or 0),
            "byVisibleTransport": {
                "voice": visible_voice,
                "text": max(0, visible - visible_voice),
            },
            "continuations": int(row["continuations"] or 0),
            "retainedTurns": retained_turns,
            "firstStartedAt": row["first_started_at"],
            "lastStartedAt": row["last_started_at"],
            "countingNote": (
                "recordedTotal includes deleted and empty session rows; "
                "withConversationContent counts retained turns or deletion tombstones"
            ),
        }

    def context_turns(self, session_id: str, max_ancestors: int = 4) -> list[dict[str, Any]]:
        lineage: list[str] = []
        current_id: str | None = session_id
        seen: set[str] = set()
        while current_id and current_id not in seen and len(lineage) <= max_ancestors:
            seen.add(current_id)
            session = self.get(current_id)
            if session is None:
                break
            lineage.append(current_id)
            current_id = session["continuedFromSessionId"]
        turns: list[dict[str, Any]] = []
        for lineage_session_id in reversed(lineage):
            for turn in self.turns(lineage_session_id):
                turns.append({**turn, "sessionId": lineage_session_id})
        return turns

    def delete_transcript(self, session_id: str) -> int:
        session = self.get(session_id)
        if session is None or session["deletedAt"] is not None:
            raise KeyError(session_id)
        now = utc_now()
        with self.database.transaction() as connection:
            turns = connection.execute(
                """
                SELECT id, ordinal, role, content, created_at
                FROM transcript_turns
                WHERE session_id = ?
                ORDER BY ordinal
                """,
                (session_id,),
            ).fetchall()
            connection.executemany(
                """
                INSERT INTO transcript_turn_tombstones(
                    id, session_id, ordinal, role, content_hash, created_at, purged_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        turn["id"],
                        session_id,
                        turn["ordinal"],
                        turn["role"],
                        sha256_text(str(turn["content"])),
                        turn["created_at"],
                        now,
                    )
                    for turn in turns
                ],
            )
            connection.execute(
                "DELETE FROM evi_clm_calls WHERE session_id = ?",
                (session_id,),
            )
            connection.execute(
                "DELETE FROM evi_events WHERE session_id = ?",
                (session_id,),
            )
            connection.execute(
                "DELETE FROM evi_sessions WHERE session_id = ?",
                (session_id,),
            )
            connection.execute(
                "DELETE FROM voice_sessions WHERE session_id = ?",
                (session_id,),
            )
            connection.execute(
                "DELETE FROM tool_invocations WHERE session_id = ?",
                (session_id,),
            )
            connection.execute(
                "DELETE FROM session_handoffs WHERE source_session_id = ?",
                (session_id,),
            )
            connection.execute(
                "DELETE FROM transcript_turns WHERE session_id = ?",
                (session_id,),
            )
            connection.execute(
                "UPDATE sessions SET deleted_at = ? WHERE id = ?",
                (now, session_id),
            )
        return len(turns)

    def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        delivery_state: str = "complete",
        heard_through: int | None = None,
        delivery_plan: dict[str, Any] | None = None,
        delivery_plan_authored: bool | None = None,
        delivery_plan_source: str | None = None,
        author_provider: str | None = None,
        author_model: str | None = None,
        authority_role: str | None = None,
        reasoning_content: str | None = None,
        authorship_cycle_id: str | None = None,
        voice_segment_kind: str | None = None,
        triggering_revision_id: str | None = None,
        trigger_kind: str | None = None,
        trigger_ref: str | None = None,
        initiated_at: str | None = None,
        retention_days: int | None = None,
        transcript_source_kind: str | None = None,
    ) -> dict[str, Any]:
        if voice_segment_kind not in {
            None,
            "bridge",
            "continuation",
            "repair",
            "clarification",
        }:
            raise ValueError("Unsupported voice segment kind")
        if delivery_plan_source not in {
            None,
            "deepseek",
            "gemma_rescue",
            "neutral_deadline",
            "mixed",
        }:
            raise ValueError("Unsupported delivery plan source")
        if authority_role not in {
            None,
            "non_authoritative_preamble",
            "authoritative_answer",
        }:
            raise ValueError("Unsupported authority role")
        session = self.get(session_id)
        if session is None or session["status"] != "active":
            raise KeyError(session_id)
        days = self.retention_days() if retention_days is None else retention_days
        source_kind: str | None = None
        with self.database.transaction() as connection:
            if triggering_revision_id is not None:
                revision = connection.execute(
                    """
                    SELECT revision.id
                    FROM transcript_turn_revisions AS revision
                    JOIN transcript_turns AS turn ON turn.id = revision.turn_id
                    WHERE revision.id = ? AND turn.session_id = ?
                    """,
                    (triggering_revision_id, session_id),
                ).fetchone()
                if revision is None:
                    raise ValueError(
                        "Triggering transcript revision does not belong to the session"
                    )
            ordinal = connection.execute(
                """
                SELECT COALESCE(MAX(ordinal), -1) + 1
                FROM transcript_turns
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()[0]
            turn_id = new_id("turn")
            expires_at = None
            retention_mode = "indefinite" if days < 0 else "fixed"
            if days >= 0:
                expires_at = (
                    datetime.now(UTC) + timedelta(days=days)
                ).isoformat().replace("+00:00", "Z")
            now = utc_now()
            connection.execute(
                """
                INSERT INTO transcript_turns(
                    id, session_id, ordinal, role, content, delivery_state,
                    heard_through, delivery_plan_json, delivery_plan_authored,
                    delivery_plan_source, author_provider, author_model,
                    authority_role, reasoning_content,
                    authorship_cycle_id, voice_segment_kind, triggering_revision_id,
                    trigger_kind, trigger_ref, initiated_at, retention_mode,
                    expires_at, created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?
                )
                """,
                (
                    turn_id,
                    session_id,
                    ordinal,
                    role,
                    content,
                    delivery_state,
                    heard_through,
                    (
                        json.dumps(delivery_plan, ensure_ascii=False)
                        if delivery_plan is not None
                        else None
                    ),
                    (
                        int(delivery_plan_authored)
                        if delivery_plan_authored is not None
                        else None
                    ),
                    delivery_plan_source,
                    author_provider,
                    author_model,
                    authority_role,
                    reasoning_content,
                    authorship_cycle_id,
                    voice_segment_kind,
                    triggering_revision_id,
                    trigger_kind,
                    trigger_ref,
                    initiated_at or now,
                    retention_mode,
                    expires_at,
                    now,
                ),
            )
            active_revision_id: str | None = None
            if role == "user":
                active_revision_id = new_id("transcript-revision")
                source_kind = str(
                    transcript_source_kind
                    or ("typed" if trigger_kind == "user_input" else "legacy")
                )
                if source_kind not in {
                    "legacy",
                    "typed",
                    "moonshine_fast",
                    "whisper_candidate",
                    "gemma_e4",
                    "supervisor",
                    "user_edit",
                }:
                    source_kind = "typed"
                connection.execute(
                    """
                    INSERT INTO transcript_turn_revisions(
                        id, turn_id, revision_no, content, source_kind,
                        lifecycle, change_class, metadata_json,
                        created_at, activated_at
                    ) VALUES (
                        ?, ?, 1, ?, ?, 'active', 'initial', '{}', ?, ?
                    )
                    """,
                    (
                        active_revision_id,
                        turn_id,
                        content,
                        source_kind,
                        now,
                        now,
                    ),
                )
        result = {
            "id": turn_id,
            "ordinal": ordinal,
            "role": role,
            "content": content,
            "deliveryState": delivery_state,
            "heardThrough": heard_through,
            "deliveryPlan": delivery_plan,
            "deliveryPlanAuthored": delivery_plan_authored,
            "deliveryPlanSource": delivery_plan_source,
            "authorProvider": author_provider,
            "authorModel": author_model,
            "authorityRole": authority_role,
            "reasoningContent": reasoning_content,
            "authorshipCycleId": authorship_cycle_id,
            "voiceSegmentKind": voice_segment_kind,
            "triggeringRevisionId": triggering_revision_id,
            "triggerKind": trigger_kind,
            "triggerRef": trigger_ref,
            "initiatedAt": initiated_at or now,
            "createdAt": now,
            "transcription": (
                {
                    "state": (
                        "committed_fast"
                        if source_kind == "moonshine_fast"
                        else "user_corrected"
                        if source_kind == "user_edit"
                        else "refined"
                    ),
                    "activeRevisionId": active_revision_id,
                    "activeRevisionNo": 1,
                    "source": source_kind,
                    "changed": False,
                    "editable": source_kind in {
                        "moonshine_fast",
                        "whisper_candidate",
                        "gemma_e4",
                    },
                }
                if role == "user"
                else None
            ),
        }
        if (
            role == "assistant"
            and delivery_state in {"complete", "interrupted"}
        ):
            self.reconcile_memory_intake(session_id)
        return result

    def insert_user_turn_in_transaction(
        self,
        connection: Any,
        session_id: str,
        content: str,
        *,
        source_kind: str,
        trigger_kind: str = "user_input",
        provider: str | None = None,
        model: str | None = None,
        model_revision: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert a user turn and active revision inside a caller-owned transaction."""

        if source_kind not in {
            "typed",
            "moonshine_fast",
            "whisper_candidate",
            "gemma_e4",
        }:
            raise ValueError(
                "Initial user transcript source must be typed, moonshine_fast, "
                "whisper_candidate, or gemma_e4"
            )
        session = connection.execute(
            "SELECT status FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if session is None or str(session["status"]) != "active":
            raise KeyError(session_id)
        ordinal = int(
            connection.execute(
                """
                SELECT COALESCE(MAX(ordinal), -1) + 1
                FROM transcript_turns
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()[0]
        )
        retention_row = connection.execute(
            "SELECT value FROM app_meta WHERE key = 'transcript_default_days'"
        ).fetchone()
        days = (
            self.transcript_default_days
            if retention_row is None
            else int(retention_row["value"])
        )
        expires_at = None
        retention_mode = "indefinite" if days < 0 else "fixed"
        if days >= 0:
            expires_at = (
                datetime.now(UTC) + timedelta(days=days)
            ).isoformat().replace("+00:00", "Z")
        turn_id = new_id("turn")
        revision_id = new_id("transcript-revision")
        now = utc_now()
        connection.execute(
            """
            INSERT INTO transcript_turns(
                id, session_id, ordinal, role, content, delivery_state,
                heard_through, delivery_plan_json, delivery_plan_authored,
                author_provider, author_model, reasoning_content,
                authorship_cycle_id, voice_segment_kind, triggering_revision_id,
                trigger_kind, trigger_ref, initiated_at, retention_mode,
                expires_at, created_at
            ) VALUES (
                ?, ?, ?, 'user', ?, 'complete', NULL, NULL, NULL,
                NULL, NULL, NULL, NULL, NULL, NULL, ?, NULL, ?,
                ?, ?, ?
            )
            """,
            (
                turn_id,
                session_id,
                ordinal,
                content,
                trigger_kind,
                now,
                retention_mode,
                expires_at,
                now,
            ),
        )
        connection.execute(
            """
            INSERT INTO transcript_turn_revisions(
                id, turn_id, revision_no, content, source_kind,
                lifecycle, provider, model, model_revision, change_class,
                metadata_json, created_at, activated_at
            ) VALUES (
                ?, ?, 1, ?, ?, 'active', ?, ?, ?, 'initial', ?, ?, ?
            )
            """,
            (
                revision_id,
                turn_id,
                content,
                source_kind,
                provider,
                model,
                model_revision,
                json.dumps(
                    metadata if isinstance(metadata, dict) else {},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                now,
                now,
            ),
        )
        return {
            "id": turn_id,
            "ordinal": ordinal,
            "role": "user",
            "content": content,
            "activeRevisionId": revision_id,
            "createdAt": now,
        }

    def add_assistant_bundle(
        self,
        session_id: str,
        messages: list[str],
        *,
        author_provider: str,
        author_model: str,
        authorship_cycle_id: str,
        trigger_kind: str,
        trigger_ref: str | None,
        initiated_at: str,
        temporal_activation_id: str | None = None,
        temporal_causal_generation: int | None = None,
        delivery_state: str = "complete",
        delivery_plans: list[dict[str, Any] | None] | None = None,
        retention_days: int | None = None,
    ) -> list[dict[str, Any]]:
        """Atomically persist one Maya activation as separate transcript acts."""

        session = self.get(session_id)
        if session is None or session["status"] != "active":
            raise KeyError(session_id)
        normalized = [str(message).strip() for message in messages]
        normalized = [message for message in normalized if message]
        if not normalized:
            return []
        if delivery_state not in {"complete", "pending"}:
            raise ValueError("Assistant bundle delivery state must be complete or pending")
        days = self.retention_days() if retention_days is None else retention_days
        retention_mode = "indefinite" if days < 0 else "fixed"
        expires_at = None
        if days >= 0:
            expires_at = (
                datetime.now(UTC) + timedelta(days=days)
            ).isoformat().replace("+00:00", "Z")
        turns: list[dict[str, Any]] = []
        normalized_delivery_plans = list(delivery_plans or [])
        with self.database.transaction() as connection:
            if temporal_activation_id is not None:
                guard = connection.execute(
                    """
                    SELECT 1
                    FROM temporal_activations AS activation
                    JOIN temporal_session_presence AS presence
                      ON presence.session_id = activation.session_id
                    JOIN sessions AS guarded_session
                      ON guarded_session.id = activation.session_id
                    WHERE activation.id = ?
                      AND activation.session_id = ?
                      AND activation.status = 'running'
                      AND activation.causal_generation = ?
                      AND presence.state = 'active'
                      AND presence.lease_expires_at > ?
                      AND presence.causal_generation = ?
                      AND guarded_session.status = 'active'
                    """,
                    (
                        temporal_activation_id,
                        session_id,
                        temporal_causal_generation,
                        utc_now(),
                        temporal_causal_generation,
                    ),
                ).fetchone()
                if guard is None:
                    return []
            first_ordinal = int(
                connection.execute(
                    """
                    SELECT COALESCE(MAX(ordinal), -1) + 1
                    FROM transcript_turns
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()[0]
            )
            for offset, content in enumerate(normalized):
                turn_id = new_id("turn")
                ordinal = first_ordinal + offset
                now = utc_now()
                connection.execute(
                    """
                    INSERT INTO transcript_turns(
                        id, session_id, ordinal, role, content, delivery_state,
                        heard_through, delivery_plan_json, author_provider, author_model,
                        reasoning_content, authorship_cycle_id, trigger_kind,
                        trigger_ref, initiated_at, retention_mode, expires_at,
                        created_at
                    ) VALUES (
                        ?, ?, ?, 'assistant', ?, ?, ?, ?, ?, ?, NULL,
                        ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        turn_id,
                        session_id,
                        ordinal,
                        content,
                        delivery_state,
                        len(content) if delivery_state == "complete" else 0,
                        (
                            json.dumps(
                                normalized_delivery_plans[offset],
                                ensure_ascii=False,
                            )
                            if offset < len(normalized_delivery_plans)
                            and normalized_delivery_plans[offset] is not None
                            else None
                        ),
                        author_provider,
                        author_model,
                        authorship_cycle_id,
                        trigger_kind,
                        trigger_ref,
                        initiated_at,
                        retention_mode,
                        expires_at,
                        now,
                    ),
                )
                turns.append(
                    {
                        "id": turn_id,
                        "ordinal": ordinal,
                        "role": "assistant",
                        "content": content,
                        "deliveryState": delivery_state,
                        "heardThrough": (
                            len(content) if delivery_state == "complete" else 0
                        ),
                        "deliveryPlan": (
                            normalized_delivery_plans[offset]
                            if offset < len(normalized_delivery_plans)
                            else None
                        ),
                        "authorProvider": author_provider,
                        "authorModel": author_model,
                        "reasoningContent": None,
                        "authorshipCycleId": authorship_cycle_id,
                        "triggerKind": trigger_kind,
                        "triggerRef": trigger_ref,
                        "initiatedAt": initiated_at,
                        "createdAt": now,
                        "sources": [],
                        "actionReceipts": [],
                    }
                )
        if turns:
            self.reconcile_memory_intake(session_id)
        return turns

    def turns(self, session_id: str) -> list[dict[str, Any]]:
        session = self.get(session_id)
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM transcript_turns
                WHERE session_id = ?
                ORDER BY ordinal
                """,
                (session_id,),
            ).fetchall()
            source_rows = connection.execute(
                """
                SELECT sources.*, jobs.assistant_turn_id
                FROM web_retrieval_sources AS sources
                JOIN text_generation_jobs AS jobs
                  ON jobs.id = sources.generation_job_id
                WHERE jobs.session_id = ?
                  AND jobs.assistant_turn_id IS NOT NULL
                ORDER BY sources.ordinal, sources.source_ref
                """,
                (session_id,),
            ).fetchall()
            receipt_rows = connection.execute(
                """
                SELECT * FROM action_receipts
                WHERE session_id = ? AND assistant_turn_id IS NOT NULL
                ORDER BY created_at, id
                """,
                (session_id,),
            ).fetchall()
            revision_rows = connection.execute(
                """
                SELECT revision.*
                FROM transcript_turn_revisions AS revision
                JOIN transcript_turns AS turn ON turn.id = revision.turn_id
                WHERE turn.session_id = ? AND revision.lifecycle = 'active'
                """,
                (session_id,),
            ).fetchall()
            refinement_rows = connection.execute(
                """
                SELECT job.*
                FROM transcript_refinement_jobs AS job
                WHERE job.session_id = ?
                ORDER BY job.created_at DESC
                """,
                (session_id,),
            ).fetchall()
            voice_user_rows = connection.execute(
                """
                SELECT DISTINCT user_turn_id
                FROM voice_calls
                WHERE session_id = ? AND user_turn_id IS NOT NULL
                """,
                (session_id,),
            ).fetchall()
        sources_by_turn: dict[str, list[dict[str, Any]]] = {}
        for source in source_rows:
            sources_by_turn.setdefault(str(source["assistant_turn_id"]), []).append(
                {
                    "id": source["id"],
                    "reference": source["source_ref"],
                    "title": source["title"],
                    "url": source["url"],
                    "media": source["media"],
                    "publishDate": source["publish_date"],
                    "content": source["content"],
                    "retrievedAt": source["created_at"],
                }
            )
        receipts_by_turn: dict[str, list[dict[str, Any]]] = {}
        for receipt in receipt_rows:
            receipts_by_turn.setdefault(
                str(receipt["assistant_turn_id"]),
                [],
            ).append(
                {
                    "id": receipt["id"],
                    "actionKind": receipt["action_kind"],
                    "status": receipt["status"],
                    "summary": receipt["summary"],
                    "objectRefs": json.loads(
                        receipt["object_refs_json"] or "[]"
                    ),
                    "details": json.loads(receipt["details_json"] or "{}"),
                    "createdAt": receipt["created_at"],
                }
            )
        active_revisions = {
            str(row["turn_id"]): row for row in revision_rows
        }
        latest_refinement: dict[str, Any] = {}
        for row in refinement_rows:
            latest_refinement.setdefault(str(row["user_turn_id"]), row)
        voice_user_ids = {
            str(row["user_turn_id"]) for row in voice_user_rows
        }

        def transcription_for(row: Any) -> dict[str, Any] | None:
            turn_id = str(row["id"])
            if str(row["role"]) != "user" or turn_id not in voice_user_ids:
                return None
            revision = active_revisions.get(turn_id)
            job = latest_refinement.get(turn_id)
            source = str(revision["source_kind"]) if revision is not None else "legacy"
            status = str(job["status"]) if job is not None else ""
            if source == "user_edit":
                state = "user_corrected"
            elif status in {"queued", "running"}:
                state = "refining"
            elif status == "needs_confirmation":
                state = "needs_confirmation"
            elif status == "error":
                state = "failed"
            elif status == "complete" or source in {
                "whisper_candidate",
                "gemma_e4",
                "supervisor",
            }:
                state = "refined"
            else:
                state = "committed_fast"
            return {
                "state": state,
                "activeRevisionId": (
                    str(revision["id"]) if revision is not None else None
                ),
                "activeRevisionNo": (
                    int(revision["revision_no"]) if revision is not None else None
                ),
                "source": source,
                "changed": bool(
                    revision is not None and int(revision["revision_no"]) > 1
                ),
                "editable": bool(
                    session is not None and session["status"] == "active"
                ),
            }
        return [
            {
                "id": row["id"],
                "ordinal": row["ordinal"],
                "role": row["role"],
                "content": row["content"],
                "deliveryState": row["delivery_state"],
                "heardThrough": row["heard_through"],
                "deliveryPlan": (
                    json.loads(row["delivery_plan_json"])
                    if row["delivery_plan_json"]
                    else None
                ),
                "deliveryPlanAuthored": (
                    bool(row["delivery_plan_authored"])
                    if row["delivery_plan_authored"] is not None
                    else None
                ),
                "deliveryPlanSource": row["delivery_plan_source"],
                "authorProvider": row["author_provider"],
                "authorModel": row["author_model"],
                "authorityRole": row["authority_role"],
                "reasoningContent": row["reasoning_content"],
                "authorshipCycleId": row["authorship_cycle_id"],
                "voiceSegmentKind": row["voice_segment_kind"],
                "triggeringRevisionId": row["triggering_revision_id"],
                "triggerKind": row["trigger_kind"],
                "triggerRef": row["trigger_ref"],
                "initiatedAt": row["initiated_at"],
                "retentionMode": row["retention_mode"],
                "expiresAt": row["expires_at"],
                "createdAt": row["created_at"],
                "sources": sources_by_turn.get(str(row["id"]), []),
                "actionReceipts": receipts_by_turn.get(str(row["id"]), []),
                "transcription": transcription_for(row),
            }
            for row in rows
        ]

    def update_delivery(
        self,
        turn_id: str,
        *,
        delivery_state: str,
        heard_through: int,
    ) -> None:
        with self.database.transaction() as connection:
            row = connection.execute(
                """
                SELECT turn.session_id, turn.delivery_state,
                       turn.heard_through, session.status,
                       turn.authority_role,
                       EXISTS (
                           SELECT 1
                           FROM session_finalizations AS finalization
                           WHERE finalization.session_id = turn.session_id
                       ) AS finalization_frozen
                FROM transcript_turns AS turn
                JOIN sessions AS session ON session.id = turn.session_id
                WHERE turn.id = ? AND turn.role = 'assistant'
                """,
                (turn_id,),
            ).fetchone()
            if row is None:
                raise KeyError(turn_id)
            if (
                str(row["status"]) != "active"
                or bool(row["finalization_frozen"])
            ):
                # Delivery acknowledgements arriving after close are stale
                # transport events. The finalization boundary owns the exact
                # audible prefix used for memory intake and handoff.
                return
            if (
                str(row["delivery_state"]) in {"complete", "interrupted"}
                and str(row["authority_role"]) != "non_authoritative_preamble"
            ):
                # A terminal delivery acknowledgement is an immutable transport
                # fact. Duplicate or out-of-order callbacks cannot reopen it
                # and thereby produce a second intake boundary.
                return
            changed = connection.execute(
                """
                UPDATE transcript_turns
                SET delivery_state = ?, heard_through = ?
                WHERE id = ? AND role = 'assistant'
                """,
                (
                    delivery_state,
                    max(int(row["heard_through"] or 0), heard_through, 0),
                    turn_id,
                ),
            ).rowcount
            if not changed:
                raise KeyError(turn_id)
        # Playback acknowledgements update ``heard_through`` continuously.
        # Memory intake owns stable exchanges, not transport-progress snapshots,
        # so only a terminal delivery outcome may enqueue provider work.
        if delivery_state in {"complete", "interrupted"}:
            self.reconcile_memory_intake(str(row["session_id"]))

    def active_transcript_revision(self, turn_id: str) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM transcript_turn_revisions
                WHERE turn_id = ? AND lifecycle = 'active'
                """,
                (turn_id,),
            ).fetchone()
        return self._revision_row(row) if row is not None else None

    def add_transcript_revision(
        self,
        turn_id: str,
        content: str,
        *,
        source_kind: str,
        lifecycle: str = "candidate",
        change_class: str = "lexical",
        confidence: float | None = None,
        provider: str | None = None,
        model: str | None = None,
        model_revision: str | None = None,
        metadata: dict[str, Any] | None = None,
        activate: bool = False,
    ) -> dict[str, Any]:
        normalized = str(content).strip()
        if not normalized:
            raise ValueError("Transcript revision cannot be empty")
        if source_kind not in {
            "legacy",
            "typed",
            "moonshine_fast",
            "whisper_candidate",
            "gemma_e4",
            "supervisor",
            "user_edit",
        }:
            raise ValueError("Unsupported transcript revision source")
        if change_class not in {"initial", "surface", "lexical", "material"}:
            raise ValueError("Unsupported transcript change class")
        superseded_revision_id: str | None = None
        session_id: str | None = None
        with self.database.transaction() as connection:
            turn = connection.execute(
                """
                SELECT turn.*, session.status AS session_status
                FROM transcript_turns AS turn
                JOIN sessions AS session ON session.id = turn.session_id
                WHERE turn.id = ? AND turn.role = 'user'
                """,
                (turn_id,),
            ).fetchone()
            if turn is None:
                raise KeyError(turn_id)
            if activate and str(turn["session_status"]) != "active":
                raise KeyError(turn_id)
            session_id = str(turn["session_id"])
            active = connection.execute(
                """
                SELECT * FROM transcript_turn_revisions
                WHERE turn_id = ? AND lifecycle = 'active'
                """,
                (turn_id,),
            ).fetchone()
            revision_no = int(
                connection.execute(
                    """
                    SELECT COALESCE(MAX(revision_no), 0) + 1
                    FROM transcript_turn_revisions WHERE turn_id = ?
                    """,
                    (turn_id,),
                ).fetchone()[0]
            )
            revision_id = new_id("transcript-revision")
            now = utc_now()
            target_lifecycle = "active" if activate else lifecycle
            if activate and active is not None:
                superseded_revision_id = str(active["id"])
                connection.execute(
                    """
                    UPDATE transcript_turn_revisions
                    SET lifecycle = 'superseded'
                    WHERE id = ?
                    """,
                    (active["id"],),
                )
            connection.execute(
                """
                INSERT INTO transcript_turn_revisions(
                    id, turn_id, revision_no, content, source_kind,
                    lifecycle, parent_revision_id, provider, model,
                    model_revision, change_class, confidence, metadata_json,
                    created_at, activated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    revision_id,
                    turn_id,
                    revision_no,
                    normalized,
                    source_kind,
                    target_lifecycle,
                    active["id"] if active is not None else None,
                    provider,
                    model,
                    model_revision,
                    change_class,
                    (
                        max(0.0, min(1.0, float(confidence)))
                        if confidence is not None
                        else None
                    ),
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now,
                    now if activate else None,
                ),
            )
            if activate:
                connection.execute(
                    "UPDATE transcript_turns SET content = ? WHERE id = ?",
                    (normalized, turn_id),
                )
            row = connection.execute(
                "SELECT * FROM transcript_turn_revisions WHERE id = ?",
                (revision_id,),
            ).fetchone()
        assert row is not None
        if (
            superseded_revision_id is not None
            and session_id is not None
            and change_class != "surface"
        ):
            self._notify_revision_superseded(
                session_id=session_id,
                revision_id=superseded_revision_id,
                replacement_revision_id=revision_id,
            )
        return self._revision_row(row)

    def activate_transcript_revision(
        self,
        turn_id: str,
        revision_id: str,
    ) -> dict[str, Any]:
        superseded_revision_id: str | None = None
        session_id: str | None = None
        change_class: str | None = None
        with self.database.transaction() as connection:
            candidate = connection.execute(
                """
                SELECT revision.*, turn.session_id,
                       session.status AS session_status
                FROM transcript_turn_revisions AS revision
                JOIN transcript_turns AS turn ON turn.id = revision.turn_id
                JOIN sessions AS session ON session.id = turn.session_id
                WHERE revision.id = ? AND revision.turn_id = ?
                """,
                (revision_id, turn_id),
            ).fetchone()
            if (
                candidate is None
                or str(candidate["session_status"]) != "active"
            ):
                raise KeyError(revision_id)
            session_id = str(candidate["session_id"])
            change_class = str(candidate["change_class"])
            active = connection.execute(
                """
                SELECT id
                FROM transcript_turn_revisions
                WHERE turn_id = ? AND lifecycle = 'active'
                """,
                (turn_id,),
            ).fetchone()
            if active is not None and str(active["id"]) != revision_id:
                superseded_revision_id = str(active["id"])
            connection.execute(
                """
                UPDATE transcript_turn_revisions
                SET lifecycle = 'superseded'
                WHERE turn_id = ? AND lifecycle = 'active' AND id <> ?
                """,
                (turn_id, revision_id),
            )
            now = utc_now()
            connection.execute(
                """
                UPDATE transcript_turn_revisions
                SET lifecycle = 'active', activated_at = ?
                WHERE id = ?
                """,
                (now, revision_id),
            )
            connection.execute(
                "UPDATE transcript_turns SET content = ? WHERE id = ?",
                (candidate["content"], turn_id),
            )
            row = connection.execute(
                "SELECT * FROM transcript_turn_revisions WHERE id = ?",
                (revision_id,),
            ).fetchone()
        assert row is not None
        if (
            superseded_revision_id is not None
            and session_id is not None
            and change_class != "surface"
        ):
            self._notify_revision_superseded(
                session_id=session_id,
                revision_id=superseded_revision_id,
                replacement_revision_id=revision_id,
            )
        return self._revision_row(row)

    def edit_voice_transcript(
        self,
        session_id: str,
        turn_id: str,
        *,
        content: str,
        base_revision_id: str,
    ) -> dict[str, Any]:
        normalized = str(content).strip()
        if not normalized:
            raise ValueError("Transcript cannot be empty")
        with self.database.transaction() as connection:
            row = connection.execute(
                """
                SELECT turn.*, session.status AS session_status,
                       revision.id AS active_revision_id
                FROM transcript_turns AS turn
                JOIN sessions AS session ON session.id = turn.session_id
                JOIN transcript_turn_revisions AS revision
                  ON revision.turn_id = turn.id
                 AND revision.lifecycle = 'active'
                WHERE turn.id = ? AND turn.session_id = ? AND turn.role = 'user'
                  AND EXISTS(
                      SELECT 1 FROM voice_calls
                      WHERE voice_calls.user_turn_id = turn.id
                  )
                """,
                (turn_id, session_id),
            ).fetchone()
            if row is None or str(row["session_status"]) != "active":
                raise KeyError(turn_id)
            if str(row["active_revision_id"]) != str(base_revision_id):
                raise StaleTranscriptRevisionError(turn_id)
            revision_no = int(
                connection.execute(
                    """
                    SELECT COALESCE(MAX(revision_no), 0) + 1
                    FROM transcript_turn_revisions
                    WHERE turn_id = ?
                    """,
                    (turn_id,),
                ).fetchone()[0]
            )
            revision_id = new_id("transcript-revision")
            now = utc_now()
            change_class = (
                "surface"
                if _surface_equivalent(str(row["content"]), normalized)
                else "material"
            )
            connection.execute(
                """
                UPDATE transcript_turn_revisions
                SET lifecycle = 'superseded'
                WHERE id = ? AND lifecycle = 'active'
                """,
                (base_revision_id,),
            )
            connection.execute(
                """
                INSERT INTO transcript_turn_revisions(
                    id, turn_id, revision_no, content, source_kind,
                    lifecycle, parent_revision_id, change_class, confidence,
                    metadata_json, created_at, activated_at
                ) VALUES (
                    ?, ?, ?, ?, 'user_edit', 'active', ?, ?, 1.0, ?, ?, ?
                )
                """,
                (
                    revision_id,
                    turn_id,
                    revision_no,
                    normalized,
                    base_revision_id,
                    change_class,
                    json.dumps(
                        {"editedBy": "lead_architect"},
                        ensure_ascii=False,
                    ),
                    now,
                    now,
                ),
            )
            connection.execute(
                "UPDATE transcript_turns SET content = ? WHERE id = ?",
                (normalized, turn_id),
            )
        if change_class == "material":
            self._notify_revision_superseded(
                session_id=session_id,
                revision_id=base_revision_id,
                replacement_revision_id=revision_id,
            )
        return next(
            turn for turn in self.turns(session_id) if str(turn["id"]) == turn_id
        )

    def _notify_revision_superseded(
        self,
        *,
        session_id: str,
        revision_id: str,
        replacement_revision_id: str,
    ) -> None:
        intake = self._intake_service
        if intake is None or not self._memory_intake_open(session_id):
            return
        intake.stale_revision(
            revision_id,
            replacement_revision_id=replacement_revision_id,
        )
        self.reconcile_memory_intake(session_id)

    def create_refinement_job(
        self,
        session_id: str,
        user_turn_id: str,
        *,
        capture_id: str | None,
    ) -> dict[str, Any]:
        job_id = new_id("transcript-refinement")
        now = utc_now()
        with self.database.transaction() as connection:
            active = connection.execute(
                """
                SELECT revision.id
                FROM transcript_turn_revisions AS revision
                JOIN transcript_turns AS turn ON turn.id = revision.turn_id
                WHERE revision.turn_id = ?
                  AND revision.lifecycle = 'active'
                  AND turn.session_id = ?
                  AND turn.role = 'user'
                  AND EXISTS(
                      SELECT 1 FROM voice_calls
                      WHERE voice_calls.user_turn_id = turn.id
                        AND voice_calls.session_id = turn.session_id
                  )
                """,
                (user_turn_id, session_id),
            ).fetchone()
            if active is None:
                raise KeyError(user_turn_id)
            connection.execute(
                """
                INSERT INTO transcript_refinement_jobs(
                    id, session_id, user_turn_id, capture_id,
                    fast_revision_id, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'queued', ?)
                """,
                (
                    job_id,
                    session_id,
                    user_turn_id,
                    capture_id,
                    str(active["id"]),
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM transcript_refinement_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        assert row is not None
        return dict(row)

    def update_refinement_job(
        self,
        job_id: str,
        *,
        status: str,
        whisper_revision_id: str | None = None,
        supervisor_revision_id: str | None = None,
        selected_revision_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        model_revision: str | None = None,
        metrics: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        if status not in {
            "queued",
            "running",
            "complete",
            "needs_confirmation",
            "error",
            "cancelled",
            "expired",
        }:
            raise ValueError("Unsupported refinement status")
        now = utc_now()
        with self.database.transaction() as connection:
            changed = connection.execute(
                """
                UPDATE transcript_refinement_jobs
                SET status = ?,
                    whisper_revision_id = COALESCE(?, whisper_revision_id),
                    supervisor_revision_id = COALESCE(?, supervisor_revision_id),
                    selected_revision_id = COALESCE(?, selected_revision_id),
                    provider = COALESCE(?, provider),
                    model = COALESCE(?, model),
                    model_revision = COALESCE(?, model_revision),
                    metrics_json = COALESCE(?, metrics_json),
                    error = ?,
                    started_at = CASE
                        WHEN ? = 'running' THEN COALESCE(started_at, ?)
                        ELSE started_at
                    END,
                    completed_at = CASE
                        WHEN ? IN (
                            'complete', 'needs_confirmation', 'error',
                            'cancelled', 'expired'
                        ) THEN ?
                        ELSE completed_at
                    END
                WHERE id = ?
                """,
                (
                    status,
                    whisper_revision_id,
                    supervisor_revision_id,
                    selected_revision_id,
                    provider,
                    model,
                    model_revision,
                    (
                        json.dumps(metrics, ensure_ascii=False)
                        if metrics is not None
                        else None
                    ),
                    error,
                    status,
                    now,
                    status,
                    now,
                    job_id,
                ),
            ).rowcount
            if not changed:
                raise KeyError(job_id)
            row = connection.execute(
                "SELECT * FROM transcript_refinement_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        assert row is not None
        return dict(row)

    def latest_user_turn_id(self, session_id: str) -> str | None:
        with self.database.connect() as connection:
            value = connection.execute(
                """
                SELECT id FROM transcript_turns
                WHERE session_id = ? AND role = 'user'
                ORDER BY ordinal DESC LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return str(value["id"]) if value is not None else None

    @staticmethod
    def _revision_row(row: Any) -> dict[str, Any]:
        return {
            "id": row["id"],
            "turnId": row["turn_id"],
            "revisionNo": row["revision_no"],
            "content": row["content"],
            "source": row["source_kind"],
            "lifecycle": row["lifecycle"],
            "parentRevisionId": row["parent_revision_id"],
            "provider": row["provider"],
            "model": row["model"],
            "modelRevision": row["model_revision"],
            "changeClass": row["change_class"],
            "confidence": row["confidence"],
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "createdAt": row["created_at"],
            "activatedAt": row["activated_at"],
        }

    def expire_transcripts(self) -> int:
        with self.database.transaction() as connection:
            rows = connection.execute(
                """
                SELECT id, session_id FROM transcript_turns
                WHERE expires_at IS NOT NULL AND expires_at <= ?
                """,
                (utc_now(),),
            ).fetchall()
            expired_turn_ids = {str(row["id"]) for row in rows}
            expired_handoff_session_ids: set[str] = set()
            if expired_turn_ids:
                handoff_rows = connection.execute(
                    """
                    SELECT source_session_id, source_turn_ids_json
                    FROM session_handoffs
                    """
                ).fetchall()
                for handoff in handoff_rows:
                    try:
                        source_turn_ids = json.loads(
                            handoff["source_turn_ids_json"]
                        )
                    except (TypeError, ValueError, json.JSONDecodeError):
                        source_turn_ids = []
                    if isinstance(source_turn_ids, list) and expired_turn_ids.intersection(
                        str(turn_id) for turn_id in source_turn_ids
                    ):
                        expired_handoff_session_ids.add(
                            str(handoff["source_session_id"])
                        )
                connection.executemany(
                    "DELETE FROM session_handoffs WHERE source_session_id = ?",
                    [(item,) for item in sorted(expired_handoff_session_ids)],
                )
            connection.executemany(
                "DELETE FROM transcript_turns WHERE id = ?",
                [(row["id"],) for row in rows],
            )
        return len(rows)

    @staticmethod
    def _elapsed_seconds(later: Any, earlier: Any) -> int | None:
        try:
            later_at = datetime.fromisoformat(
                str(later).replace("Z", "+00:00")
            )
            earlier_at = datetime.fromisoformat(
                str(earlier).replace("Z", "+00:00")
            )
        except (TypeError, ValueError):
            return None
        if later_at.tzinfo is None:
            later_at = later_at.replace(tzinfo=UTC)
        if earlier_at.tzinfo is None:
            earlier_at = earlier_at.replace(tzinfo=UTC)
        return max(
            0,
            int(
                (
                    later_at.astimezone(UTC) - earlier_at.astimezone(UTC)
                ).total_seconds()
            ),
        )


def _conversation_title(content: Any) -> str:
    normalized = " ".join(str(content or "").split())
    if not normalized:
        return "New conversation"
    return normalized if len(normalized) <= 72 else normalized[:69].rstrip() + "…"


def _surface_equivalent(left: str, right: str) -> bool:
    return _SURFACE_ONLY.sub("", left).casefold() == _SURFACE_ONLY.sub(
        "",
        right,
    ).casefold()
