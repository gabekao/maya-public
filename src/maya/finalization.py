from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from typing import Any

from maya.db import Database
from maya.sessions import SessionService
from maya.util import canonical_json

HANDOFF_SCHEMA = {
    "summary": "concise account of where the conversation left off",
    "currentPosition": "latest settled or tentative position, or empty string",
    "openLoops": ["bounded unresolved thread or intended next step"],
    "sourceTurnIds": ["exact supplied turn id"],
}


class SessionFinalizationService:
    """One close boundary shared by API and tool callers.

    Transcript closure is authoritative even when hosted maintenance is
    unavailable. Intake and handoff failures are retained in the finalization
    receipt so a later worker or explicit retry can finish them.
    """

    def __init__(
        self,
        database: Database,
        sessions: SessionService,
        intake: Any,
        intake_processor: Any,
        maintenance_provider: Any,
        temporal: Any | None = None,
    ) -> None:
        self.database = database
        self.sessions = sessions
        self.intake = intake
        self.intake_processor = intake_processor
        self.maintenance_provider = maintenance_provider
        self.temporal = temporal
        self._inflight: dict[str, asyncio.Task[dict[str, Any]]] = {}

    async def finalize(
        self,
        session_id: str,
        *,
        run_intake: bool = True,
        create_handoff: bool = True,
    ) -> dict[str, Any]:
        active = self._inflight.get(session_id)
        if active is None:
            active = asyncio.create_task(
                self._finalize_once(
                    session_id,
                    run_intake=run_intake,
                    create_handoff=create_handoff,
                ),
                name=f"maya-session-finalization:{session_id}",
            )
            self._inflight[session_id] = active

            def clear_inflight(completed: asyncio.Task[dict[str, Any]]) -> None:
                if self._inflight.get(session_id) is completed:
                    self._inflight.pop(session_id, None)

            active.add_done_callback(clear_inflight)
        return await asyncio.shield(active)

    async def _finalize_once(
        self,
        session_id: str,
        *,
        run_intake: bool,
        create_handoff: bool,
    ) -> dict[str, Any]:
        session = self.sessions.get(session_id)
        if session is None or session["deletedAt"] is not None:
            raise KeyError(session_id)
        self._ensure_no_live_work(session_id)
        existing = self._existing(session_id)
        if (
            session["status"] == "closed"
            and existing is not None
            and existing["status"] == "complete"
        ):
            return {
                **existing["receipt"],
                "alreadyClosed": True,
            }

        boundary = self.intake.freeze_finalization(session_id)
        turns = [
            turn
            for turn in self.sessions.turns(session_id)
            if int(turn["ordinal"]) <= int(boundary["frozenTurnOrdinal"])
        ]
        finalization_id = str(boundary["id"])
        self.intake.update_finalization(
            finalization_id,
            status="draining",
            intake_status="draining",
            handoff_status="draining",
            receipt=existing["receipt"] if existing is not None else None,
        )
        already_closed = session["status"] == "closed"
        self._deactivate_presence(session_id)
        if session["status"] == "active":
            self.sessions.close(session_id)

        prior_intake = (
            existing["receipt"].get("memoryIntake")
            if existing is not None and isinstance(existing["receipt"], dict)
            else None
        )
        if (
            isinstance(prior_intake, dict)
            and str(prior_intake.get("status")) in {"complete", "skipped"}
        ):
            intake_receipt = dict(prior_intake)
        else:
            intake_receipt = await self._finish_intake(
                session_id,
                finalization_id,
                enabled=run_intake,
            )
        prior_handoff = (
            existing["receipt"].get("handoff")
            if existing is not None and isinstance(existing["receipt"], dict)
            else None
        )
        if (
            isinstance(prior_handoff, dict)
            and str(prior_handoff.get("status")) in {"complete", "skipped"}
        ):
            handoff_receipt = dict(prior_handoff)
        else:
            handoff_receipt = await self._finish_handoff(
                session_id,
                turns,
                enabled=create_handoff,
            )
        retry_pending = (
            intake_receipt["status"] in {"retry_pending", "unconfigured"}
            or handoff_receipt["status"] in {"retry_pending", "unconfigured"}
        )
        terminal_error = (
            intake_receipt["status"] == "error"
            or handoff_receipt["status"] == "error"
        )
        receipt = {
            "closed": True,
            "sessionId": session_id,
            "alreadyClosed": already_closed,
            # Compatibility alias for existing tool callers. The structured
            # transcript receipt below is the canonical close-time record.
            "turnsPreserved": len(turns),
            "transcript": {
                "status": "stored",
                "turnsPreserved": len(turns),
                "storageTiming": "persisted_continuously",
            },
            "memoryIntake": {
                "boundaryId": finalization_id,
                "status": intake_receipt["status"],
                "frozen": True,
                "frozenTurnOrdinal": boundary["frozenTurnOrdinal"],
                "frozenRevisionCount": len(boundary["frozenRevisionIds"]),
                **{
                    key: intake_receipt.get(key, 0)
                    for key in (
                        "completed",
                        "retryPending",
                        "applied",
                        "held",
                        "queued",
                        "running",
                        "errors",
                        "failedCandidates",
                    )
                },
                **(
                    {"error": intake_receipt["error"]}
                    if intake_receipt.get("error")
                    else {}
                ),
            },
            "handoff": handoff_receipt,
            "pendingActivation": self._legacy_pending(session_id),
            "activatesOn": "next_session_start",
        }
        terminal_status = (
            "retry_pending"
            if retry_pending
            else "error"
            if terminal_error
            else "complete"
        )
        self.intake.update_finalization(
            finalization_id,
            status=terminal_status,
            intake_status=intake_receipt["status"],
            handoff_status=handoff_receipt["status"],
            receipt=receipt,
            error=(
                str(
                    intake_receipt.get("error")
                    or handoff_receipt.get("error")
                    or ""
                )[:4000]
                or None
            ),
        )
        return receipt

    def close_without_maintenance(self, session_id: str) -> dict[str, Any]:
        session = self.sessions.get(session_id)
        if session is None or session["deletedAt"] is not None:
            raise KeyError(session_id)
        self._ensure_no_live_work(session_id)
        turns = self.sessions.turns(session_id)
        self._deactivate_presence(session_id)
        if session["status"] == "active":
            self.sessions.close(session_id)
        return {
            "closed": True,
            "sessionId": session_id,
            "alreadyClosed": session["status"] == "closed",
            "turnsPreserved": len(turns),
            "memoryIntake": {
                "status": "skipped",
                "reason": "Closure is immediately followed by transcript deletion.",
            },
            "handoff": {"status": "skipped"},
        }

    async def retry_pending(self, limit: int = 8) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT session_id
                FROM session_finalizations
                WHERE status IN ('requested', 'draining', 'retry_pending')
                ORDER BY updated_at, id
                LIMIT ?
                """,
                (max(1, min(50, int(limit))),),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            try:
                results.append(await self.finalize(str(row["session_id"])))
            except Exception as error:
                results.append(
                    {
                        "sessionId": str(row["session_id"]),
                        "status": "error",
                        "error": str(error),
                    }
                )
        return results

    async def scheduler(
        self,
        stop_event: asyncio.Event,
        *,
        interval_seconds: float = 60.0,
        limit: int = 8,
    ) -> None:
        """Resume interrupted closes and periodically retry transient failures."""

        interval = max(0.25, float(interval_seconds))
        while not stop_event.is_set():
            try:
                await self.retry_pending(limit=limit)
            except asyncio.CancelledError:
                raise
            except Exception:
                # Individual retries return their own error receipts. A query or
                # malformed legacy row must not permanently stop recovery.
                pass
            with suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=interval)

    async def _finish_intake(
        self,
        session_id: str,
        finalization_id: str,
        *,
        enabled: bool,
    ) -> dict[str, Any]:
        if not enabled:
            return {"status": "skipped"}
        try:
            self.intake.reconcile_session(
                session_id,
                finalization_id=finalization_id,
            )
            if not bool(getattr(self.maintenance_provider, "configured", False)):
                status = self.intake.status(
                    session_id=session_id,
                    checkpoint_only=True,
                )
                return {
                    "status": "unconfigured",
                    "error": "DeepSeek maintenance is not configured.",
                    **self._intake_counts(status),
                }
            drain = getattr(self.intake_processor, "drain_session", None)
            if drain is not None:
                value = drain(session_id)
                if hasattr(value, "__await__"):
                    await value
            status = self.intake.status(
                session_id=session_id,
                checkpoint_only=True,
            )
            counts = self._intake_counts(status)
            retry_count = counts["retryPending"] + counts["queued"] + counts["running"]
            terminal_failures = counts["errors"] + counts["failedCandidates"]
            return {
                "status": (
                    "retry_pending"
                    if retry_count
                    else "error"
                    if terminal_failures
                    else "complete"
                ),
                **counts,
                **(
                    {
                        "error": (
                            f"{terminal_failures} terminal memory intake "
                            "failure(s) require review."
                        )
                    }
                    if terminal_failures
                    else {}
                ),
            }
        except Exception as error:
            status = self.intake.status(
                session_id=session_id,
                checkpoint_only=True,
            )
            return {
                "status": "retry_pending",
                "error": str(error)[:4000],
                **self._intake_counts(status),
            }

    async def _finish_handoff(
        self,
        session_id: str,
        turns: list[dict[str, Any]],
        *,
        enabled: bool,
    ) -> dict[str, Any]:
        if not enabled or not turns:
            return {"status": "skipped"}
        if not bool(getattr(self.maintenance_provider, "configured", False)):
            return {
                "status": "unconfigured",
                "error": "DeepSeek maintenance is not configured.",
            }
        evidence = self._handoff_turns(turns)
        if not evidence:
            return {"status": "skipped"}
        valid_turn_ids = {str(turn["id"]) for turn in evidence}
        identity_hash = str(self.sessions.get(session_id)["identityHash"])
        messages = [
            {
                "role": "system",
                "content": (
                    "MAYA_SESSION_HANDOFF\n"
                    "Write bounded continuity metadata for a future fresh conversation. "
                    "Use only supplied canonical user wording and authoritative audible "
                    "assistant wording. Cite exact source turn IDs. This is runtime "
                    "continuity, not retained memory or canonical identity."
                ),
            },
            {"role": "user", "content": canonical_json({"turns": evidence})},
        ]
        try:
            envelope = await self.maintenance_provider.complete(
                messages,
                mode="handoff",
                schema_hint=HANDOFF_SCHEMA,
                usage_context={
                    "session_id": session_id,
                    "purpose": "memory_handoff",
                    "operation_id": f"{session_id}:handoff",
                },
            )
            data = envelope.get("data", envelope)
            summary = self._bounded(data.get("summary"), 2400)
            position = self._bounded(data.get("currentPosition"), 1200)
            open_loops = [
                value
                for item in (data.get("openLoops") or [])[:5]
                if (value := self._bounded(item, 600))
            ]
            source_ids = list(
                dict.fromkeys(
                    str(value)
                    for value in (data.get("sourceTurnIds") or [])
                    if str(value) in valid_turn_ids
                )
            )
            if not summary or not source_ids:
                raise ValueError("DeepSeek handoff omitted valid summary evidence.")
            saved = self.sessions.save_handoff(
                session_id,
                identity_hash=identity_hash,
                summary=summary,
                current_position=position,
                open_loops=open_loops,
                source_turn_ids=source_ids,
                created_by="maya_deepseek_handoff",
            )
            return {
                "status": "complete",
                "id": saved["id"],
                "provider": envelope.get("provider", "deepseek"),
                "model": envelope.get("model"),
            }
        except Exception as error:
            return {"status": "retry_pending", "error": str(error)[:4000]}

    @staticmethod
    def _handoff_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for turn in turns:
            role = str(turn.get("role") or "")
            if role not in {"user", "assistant"}:
                continue
            if str(turn.get("authorityRole") or "") == "non_authoritative_preamble":
                continue
            content = str(turn.get("content") or "")
            if role == "assistant":
                heard_through = turn.get("heardThrough")
                if heard_through is not None:
                    content = content[: max(0, int(heard_through))]
                elif str(turn.get("deliveryState") or "") != "complete":
                    continue
            content = content.strip()
            if not content:
                continue
            result.append(
                {
                    "id": str(turn["id"]),
                    "ordinal": int(turn["ordinal"]),
                    "role": role,
                    "content": content,
                    "createdAt": turn.get("createdAt"),
                }
            )
        return result

    def _legacy_pending(self, session_id: str) -> dict[str, Any]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT kind, COUNT(*) AS count
                FROM revisions
                WHERE activate_after_session_id = ? AND state = 'staged'
                GROUP BY kind
                """,
                (session_id,),
            ).fetchall()
        by_kind = {str(row["kind"]): int(row["count"]) for row in rows}
        return {
            "total": sum(by_kind.values()),
            "byKind": by_kind,
            "legacy": True,
        }

    def _existing(self, session_id: str) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM session_finalizations WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            receipt = json.loads(row["receipt_json"] or "{}")
        except json.JSONDecodeError:
            receipt = {}
        return {"id": str(row["id"]), "status": str(row["status"]), "receipt": receipt}

    def _ensure_no_live_work(self, session_id: str) -> None:
        with self.database.connect() as connection:
            active_generation = connection.execute(
                """
                SELECT COUNT(*)
                FROM text_generation_jobs
                WHERE session_id = ?
                  AND status IN ('queued', 'running', 'cancel_requested')
                """,
                (session_id,),
            ).fetchone()[0]
            active_voice = connection.execute(
                """
                SELECT (
                    EXISTS (
                        SELECT 1 FROM evi_sessions
                        WHERE session_id = ?
                          AND status IN ('connecting', 'active')
                    )
                    OR EXISTS (
                        SELECT 1 FROM voice_sessions
                        WHERE session_id = ?
                          AND status IN ('connecting', 'active')
                    )
                    OR EXISTS (
                        SELECT 1 FROM voice_calls
                        WHERE session_id = ?
                          AND status IN (
                              'queued', 'running', 'synthesizing', 'playing'
                          )
                    )
                )
                """,
                (session_id, session_id, session_id),
            ).fetchone()[0]
        if int(active_generation):
            raise ValueError("Wait for or stop the active response before closing.")
        if int(active_voice):
            raise ValueError("Stop the active voice conversation before closing.")

    def _deactivate_presence(self, session_id: str) -> None:
        if self.temporal is None:
            return
        try:
            self.temporal.set_presence(session_id, active=False)
        except KeyError:
            return

    @staticmethod
    def _intake_counts(status: dict[str, Any]) -> dict[str, int]:
        counts = status.get("counts") if isinstance(status.get("counts"), dict) else status
        return {
            "completed": int(counts.get("complete", counts.get("completed", 0)) or 0),
            "retryPending": int(
                counts.get("retry_pending", counts.get("retryPending", 0)) or 0
            ),
            "applied": int(counts.get("applied", 0) or 0),
            "held": int(counts.get("held", 0) or 0),
            "queued": int(counts.get("queued", 0) or 0),
            "running": int(counts.get("running", 0) or 0),
            "errors": int(counts.get("error", counts.get("errors", 0)) or 0),
            "failedCandidates": int(
                counts.get(
                    "candidateFailed",
                    counts.get("failedCandidates", 0),
                )
                or 0
            ),
        }

    @staticmethod
    def _bounded(value: Any, limit: int) -> str:
        if not isinstance(value, str):
            return ""
        return " ".join(value.split()).strip()[:limit].rstrip()
