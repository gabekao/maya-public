from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from maya.db import Database
from maya.util import new_id, utc_now


class MemoryGraphMappingRunStore:
    """Durable progress ledger for manual and Background graph-mapping runs."""

    ACTIVE_STATUSES = ("queued", "running")

    def __init__(self, database: Database):
        self.database = database

    def create(
        self,
        *,
        trigger: str,
        background_run_id: str | None,
        provider: str,
        model: str,
        timeout_seconds: int,
        reuse_active_manual: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        if trigger not in {"manual", "background"}:
            raise ValueError("Mapping-run trigger must be manual or background.")
        now = utc_now()
        run_id = new_id("memory-graph-map-run")
        with self.database.transaction() as connection:
            if trigger == "manual" and reuse_active_manual:
                existing = connection.execute(
                    """
                    SELECT id
                    FROM memory_graph_mapping_runs
                    WHERE trigger = 'manual'
                      AND status IN ('queued', 'running')
                    ORDER BY created_at DESC
                    LIMIT 1
                    """
                ).fetchone()
                if existing is not None:
                    existing_id = str(existing["id"])
                    return self._get_with_connection(connection, existing_id), False
            detail = (
                "Queued behind any mapping pass already using the provider and graph ledger."
            )
            connection.execute(
                """
                INSERT INTO memory_graph_mapping_runs(
                    id, trigger, background_run_id, status, phase, phase_detail,
                    provider, model, timeout_seconds, created_at, updated_at
                ) VALUES (?, ?, ?, 'queued', 'queued', ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    trigger,
                    background_run_id,
                    detail,
                    provider,
                    model,
                    timeout_seconds,
                    now,
                    now,
                ),
            )
            self._insert_event(
                connection,
                run_id,
                phase="queued",
                detail=detail,
                data={"trigger": trigger},
                created_at=now,
            )
            return self._get_with_connection(connection, run_id), True

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM memory_graph_mapping_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            return self._serialize(connection, row)

    def list(self, *, limit: int = 12) -> list[dict[str, Any]]:
        bounded_limit = max(1, min(int(limit), 100))
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM memory_graph_mapping_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (bounded_limit,),
            ).fetchall()
            return [self._serialize(connection, row) for row in rows]

    def begin(self, run_id: str, *, detail: str) -> bool:
        now = utc_now()
        with self.database.transaction() as connection:
            claimed = connection.execute(
                """
                UPDATE memory_graph_mapping_runs
                SET status = 'running',
                    phase = 'snapshotting',
                    phase_detail = ?,
                    started_at = COALESCE(started_at, ?),
                    updated_at = ?
                WHERE id = ?
                  AND status = 'queued'
                """,
                (detail, now, now, run_id),
            ).rowcount
            if not claimed:
                return False
            self._insert_event(
                connection,
                run_id,
                phase="snapshotting",
                detail=detail,
                data={},
                created_at=now,
            )
            return True

    def transition(
        self,
        run_id: str,
        *,
        phase: str,
        detail: str,
        status: str | None = None,
        data: dict[str, Any] | None = None,
        fields: dict[str, Any] | None = None,
        mark_started: bool = False,
    ) -> dict[str, Any]:
        now = utc_now()
        assignments = ["phase = ?", "phase_detail = ?", "updated_at = ?"]
        values: list[Any] = [phase, detail, now]
        if status is not None:
            assignments.append("status = ?")
            values.append(status)
        if mark_started:
            assignments.append("started_at = COALESCE(started_at, ?)")
            values.append(now)
        allowed_fields = {
            "eligible_memory_count",
            "selected_memory_count",
            "evidence_version_count",
            "prompt_input_chars",
            "existing_entity_count",
            "existing_alias_count",
            "provider_proposal_count",
            "created_candidate_count",
            "skipped_count",
            "proposal_counts_json",
            "created_counts_json",
        }
        for name, value in (fields or {}).items():
            if name not in allowed_fields:
                raise ValueError(f"Unsupported mapping-run field: {name}")
            assignments.append(f"{name} = ?")
            values.append(
                json.dumps(value, ensure_ascii=False, sort_keys=True)
                if name.endswith("_json")
                else value
            )
        values.append(run_id)
        with self.database.transaction() as connection:
            changed = connection.execute(
                f"""
                UPDATE memory_graph_mapping_runs
                SET {", ".join(assignments)}
                WHERE id = ?
                  AND status NOT IN ('completed', 'failed')
                """,
                tuple(values),
            ).rowcount
            if not changed:
                existing = connection.execute(
                    "SELECT id FROM memory_graph_mapping_runs WHERE id = ?",
                    (run_id,),
                ).fetchone()
                if existing is None:
                    raise KeyError(run_id)
                return self._get_with_connection(connection, run_id)
            self._insert_event(
                connection,
                run_id,
                phase=phase,
                detail=detail,
                data=data or {},
                created_at=now,
            )
            return self._get_with_connection(connection, run_id)

    def record_evidence(
        self,
        run_id: str,
        memories: list[dict[str, Any]],
    ) -> None:
        now = utc_now()
        with self.database.transaction() as connection:
            for ordinal, memory in enumerate(memories):
                memory_id = str(memory["id"])
                version_id = str(memory["currentVersionId"])
                connection.execute(
                    """
                    INSERT OR IGNORE INTO memory_graph_mapping_run_evidence(
                        run_id, ordinal, memory_id, memory_version_id
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (run_id, ordinal, memory_id, version_id),
                )
                connection.execute(
                    """
                    INSERT INTO memory_graph_mapping_coverage(
                        memory_version_id, memory_id, selected_count,
                        first_selected_at, last_selected_at, last_run_id
                    ) VALUES (?, ?, 1, ?, ?, ?)
                    ON CONFLICT(memory_version_id) DO UPDATE SET
                        selected_count =
                            memory_graph_mapping_coverage.selected_count + 1,
                        last_selected_at = excluded.last_selected_at,
                        last_run_id = excluded.last_run_id
                    """,
                    (version_id, memory_id, now, now, run_id),
                )

    def coverage(
        self,
        memory_version_ids: list[str],
    ) -> dict[str, tuple[int, str]]:
        if not memory_version_ids:
            return {}
        placeholders = ",".join("?" for _ in memory_version_ids)
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT memory_version_id, selected_count, last_selected_at
                FROM memory_graph_mapping_coverage
                WHERE memory_version_id IN ({placeholders})
                """,
                tuple(memory_version_ids),
            ).fetchall()
        return {
            str(row["memory_version_id"]): (
                int(row["selected_count"]),
                str(row["last_selected_at"]),
            )
            for row in rows
        }

    def complete(
        self,
        run_id: str,
        *,
        result: dict[str, Any],
        detail: str,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.database.transaction() as connection:
            changed = connection.execute(
                """
                UPDATE memory_graph_mapping_runs
                SET status = 'completed',
                    phase = 'completed',
                    phase_detail = ?,
                    result_json = ?,
                    error = NULL,
                    error_code = NULL,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?
                  AND status NOT IN ('completed', 'failed')
                """,
                (
                    detail,
                    json.dumps(result, ensure_ascii=False, sort_keys=True),
                    now,
                    now,
                    run_id,
                ),
            ).rowcount
            if changed:
                self._insert_event(
                    connection,
                    run_id,
                    phase="completed",
                    detail=detail,
                    data={
                        "outcome": result.get("outcome"),
                        "createdCandidateCount": result.get(
                            "totalCreatedCandidateCount",
                            0,
                        ),
                    },
                    created_at=now,
                )
            return self._get_with_connection(connection, run_id)

    def fail(
        self,
        run_id: str,
        *,
        error: str,
        error_code: str,
        detail: str,
    ) -> dict[str, Any]:
        now = utc_now()
        safe_error = str(error)[:4_000]
        with self.database.transaction() as connection:
            changed = connection.execute(
                """
                UPDATE memory_graph_mapping_runs
                SET status = 'failed',
                    phase = 'failed',
                    phase_detail = ?,
                    error = ?,
                    error_code = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?
                  AND status NOT IN ('completed', 'failed')
                """,
                (detail, safe_error, error_code, now, now, run_id),
            ).rowcount
            if changed:
                self._insert_event(
                    connection,
                    run_id,
                    phase="failed",
                    detail=detail,
                    data={"error": safe_error, "errorCode": error_code},
                    created_at=now,
                )
            return self._get_with_connection(connection, run_id)

    def reconcile_interrupted(
        self,
        *,
        started_before: str,
    ) -> dict[str, Any]:
        now = utc_now()
        reconciled: list[str] = []
        with self.database.transaction() as connection:
            rows = connection.execute(
                """
                SELECT id, phase
                FROM memory_graph_mapping_runs
                WHERE status IN ('queued', 'running')
                  AND created_at < ?
                ORDER BY created_at
                """,
                (started_before,),
            ).fetchall()
            for row in rows:
                run_id = str(row["id"])
                prior_phase = str(row["phase"])
                detail = (
                    "This mapping pass was interrupted by a service restart. "
                    "No further candidates will be written by this run."
                )
                connection.execute(
                    """
                    UPDATE memory_graph_mapping_runs
                    SET status = 'failed',
                        phase = 'failed',
                        phase_detail = ?,
                        error = 'Mapping pass interrupted by service restart.',
                        error_code = 'service_restart',
                        updated_at = ?,
                        completed_at = ?
                    WHERE id = ?
                    """,
                    (detail, now, now, run_id),
                )
                self._insert_event(
                    connection,
                    run_id,
                    phase="failed",
                    detail=detail,
                    data={
                        "errorCode": "service_restart",
                        "interruptedPhase": prior_phase,
                    },
                    created_at=now,
                )
                reconciled.append(run_id)
        return {"count": len(reconciled), "runIds": reconciled}

    def _get_with_connection(
        self,
        connection: Any,
        run_id: str,
    ) -> dict[str, Any]:
        row = connection.execute(
            "SELECT * FROM memory_graph_mapping_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(run_id)
        return self._serialize(connection, row)

    def _serialize(self, connection: Any, row: Any) -> dict[str, Any]:
        events = connection.execute(
            """
            SELECT id, ordinal, phase, detail, data_json, created_at
            FROM memory_graph_mapping_events
            WHERE run_id = ?
            ORDER BY ordinal
            """,
            (row["id"],),
        ).fetchall()
        proposal_counts = self._json(row["proposal_counts_json"], {})
        created_counts = self._json(row["created_counts_json"], {})
        return {
            "id": str(row["id"]),
            "trigger": str(row["trigger"]),
            "backgroundRunId": row["background_run_id"],
            "status": str(row["status"]),
            "phase": str(row["phase"]),
            "phaseDetail": str(row["phase_detail"]),
            "provider": str(row["provider"]),
            "model": str(row["model"]),
            "eligibleMemoryCount": int(row["eligible_memory_count"]),
            "selectedMemoryCount": int(row["selected_memory_count"]),
            "evidenceVersionCount": int(row["evidence_version_count"]),
            "inputCharacters": int(row["prompt_input_chars"]),
            "promptInputChars": int(row["prompt_input_chars"]),
            "existingEntityCount": int(row["existing_entity_count"]),
            "existingAliasCount": int(row["existing_alias_count"]),
            "providerProposalCount": int(row["provider_proposal_count"]),
            "createdEntityCandidateCount": int(created_counts.get("entities") or 0),
            "createdAliasCandidateCount": int(created_counts.get("aliases") or 0),
            "createdAboutCandidateCount": int(created_counts.get("about") or 0),
            "createdCandidateCount": int(created_counts.get("edges") or 0),
            "totalCreatedCandidateCount": int(row["created_candidate_count"]),
            "skippedCount": int(row["skipped_count"]),
            "proposalCounts": proposal_counts,
            "createdCandidateCounts": created_counts,
            "timeoutSeconds": int(row["timeout_seconds"]),
            "result": self._json(row["result_json"]),
            "error": row["error"],
            "errorCode": row["error_code"],
            "createdAt": row["created_at"],
            "startedAt": row["started_at"],
            "updatedAt": row["updated_at"],
            "completedAt": row["completed_at"],
            "elapsedMs": self._elapsed_ms(row),
            "events": [
                {
                    "id": str(event["id"]),
                    "ordinal": int(event["ordinal"]),
                    "phase": str(event["phase"]),
                    "detail": str(event["detail"]),
                    "metrics": self._json(event["data_json"], {}),
                    "data": self._json(event["data_json"], {}),
                    "createdAt": str(event["created_at"]),
                }
                for event in events
            ],
        }

    @staticmethod
    def _insert_event(
        connection: Any,
        run_id: str,
        *,
        phase: str,
        detail: str,
        data: dict[str, Any],
        created_at: str,
    ) -> None:
        ordinal = int(
            connection.execute(
                """
                SELECT COALESCE(MAX(ordinal), -1) + 1
                FROM memory_graph_mapping_events
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()[0]
        )
        connection.execute(
            """
            INSERT INTO memory_graph_mapping_events(
                id, run_id, ordinal, phase, detail, data_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id("memory-graph-map-event"),
                run_id,
                ordinal,
                phase,
                detail,
                json.dumps(data, ensure_ascii=False, sort_keys=True),
                created_at,
            ),
        )

    @staticmethod
    def _json(value: str | None, default: Any = None) -> Any:
        if value is None:
            return default
        try:
            return json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return default

    @staticmethod
    def _elapsed_ms(row: Any) -> int:
        start = MemoryGraphMappingRunStore._timestamp(
            row["started_at"] or row["created_at"]
        )
        end = MemoryGraphMappingRunStore._timestamp(
            row["completed_at"] or utc_now()
        )
        return max(0, int((end - start).total_seconds() * 1_000))

    @staticmethod
    def _timestamp(value: str) -> datetime:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(UTC)
