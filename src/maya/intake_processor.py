from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

from maya.config import Settings
from maya.memory import MemoryService
from maya.util import canonical_json

INTAKE_SCHEMA = {
    "candidates": [
        {
            "candidateType": (
                "direct_fact | attributed_belief | episodic_event | "
                "time_bounded_state | commitment | self_relational_observation | "
                "inference | synthesis"
            ),
            "subject": "short stable subject",
            "content": "one atomic retained claim",
            "importance": "normal | high-impact",
            "sensitivity": "normal | sensitive",
            "confidence": "number from 0 through 1",
            "confidenceBasis": "brief evidence classification",
            "claimMetadata": {
                "temporalStatus": "persistent | time_bounded | historical | unknown",
                "validFrom": "ISO timestamp or null",
                "validThrough": "ISO timestamp or null",
                "epistemicStatus": "stated | attributed | inferred",
            },
            "sourceRefs": ["exact supplied evidence ref"],
            "consentScopes": [
                "store",
                "retrieve",
                "external_prompt",
                "self_revision_evidence",
            ],
            "explicitlyRequested": False,
            "proposedAction": "create | update | merge | no_op",
            "disposition": "apply | apply_and_flag | hold | no_op",
            "targetMemoryIds": ["exact supplied memory id"],
            "targetVersionIds": ["exact supplied current version id"],
            "rationale": "why this atomic claim and disposition are warranted",
        }
    ],
    "hasMore": False,
    "nextCursor": None,
}

NON_RETRYABLE_CODES = {
    "provider_unconfigured",
    "provider_invalid_response",
    "provider_invalid_json",
    "provider_empty_output",
}


class MemoryIntakeProcessor:
    """Durable hybrid checkpoint extraction, owned exclusively by DeepSeek."""

    def __init__(
        self,
        settings: Settings,
        intake: Any,
        memories: MemoryService,
        provider: Any,
    ) -> None:
        self.settings = settings
        self.intake = intake
        self.memories = memories
        self.provider = provider
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    @property
    def configured(self) -> bool:
        return bool(getattr(self.provider, "configured", False))

    def start(self) -> asyncio.Task[None] | None:
        if not bool(getattr(self.settings, "memory_intake_enabled", True)):
            return None
        if self._task is not None and not self._task.done():
            return self._task
        self._stop = asyncio.Event()
        self.intake.recover_stale_jobs()
        self.intake.reconcile_all()
        self._task = asyncio.create_task(
            self.run_forever(),
            name="maya-memory-intake",
        )
        return self._task

    async def stop(self) -> None:
        self._stop.set()
        task = self._task
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        self._task = None

    async def run_forever(self) -> None:
        poll_seconds = max(
            0.25,
            float(getattr(self.settings, "memory_intake_poll_seconds", 2.0)),
        )
        reconcile_seconds = max(
            poll_seconds,
            float(
                getattr(
                    self.settings,
                    "memory_intake_reconcile_seconds",
                    60.0,
                )
            ),
        )
        loop = asyncio.get_running_loop()
        next_reconcile = loop.time() + reconcile_seconds
        while not self._stop.is_set():
            try:
                now = loop.time()
                if now >= next_reconcile:
                    self.intake.recover_stale_jobs()
                    self.intake.reconcile_all()
                    next_reconcile = now + reconcile_seconds
                if self.configured:
                    processed = await self.process_next()
                    if processed:
                        continue
            except asyncio.CancelledError:
                raise
            except Exception:
                # Jobs carry their own error receipts. The long-lived scheduler
                # remains available even if reconciliation itself encounters one
                # malformed legacy row.
                pass
            with suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=poll_seconds)

    async def process_next(self) -> bool:
        job = self.intake.claim_next()
        if job is None:
            return False
        await self._process_job(job)
        return True

    async def drain_session(self, session_id: str, *, max_jobs: int = 100) -> dict[str, Any]:
        """Best-effort close-time drain without taking work from other sessions."""

        self.intake.reconcile_session(session_id)
        processed = 0
        while processed < max(1, min(500, int(max_jobs))):
            job = self.intake.claim_next(session_id=session_id)
            if job is None:
                break
            await self._process_job(job)
            processed += 1
        return {"sessionId": session_id, "processed": processed}

    async def _process_job(self, job: dict[str, Any]) -> None:
        job_id = str(job["id"])
        snapshot = (
            dict(job["inputSnapshot"])
            if isinstance(job.get("inputSnapshot"), dict)
            else {}
        )
        try:
            candidates = await self._extract(job, snapshot)
            applied = 0
            held = 0
            no_op = 0
            failed = 0
            for candidate in candidates:
                status = str(candidate.get("status") or "")
                if status == "proposed":
                    try:
                        result = self.intake.apply_candidate(str(candidate["id"]))
                        result_status = str(result.get("status") or "")
                        if result_status in {"applied", "applied_flagged"}:
                            applied += 1
                        elif result_status == "held":
                            held += 1
                        elif result_status == "no_op":
                            no_op += 1
                        elif result_status in {"failed", "stale"}:
                            failed += 1
                    except Exception:
                        failed += 1
                elif status == "held":
                    held += 1
                elif status == "no_op":
                    no_op += 1
                elif status in {"applied", "applied_flagged"}:
                    applied += 1
                elif status in {"failed", "stale"}:
                    failed += 1
            self.intake.complete(
                job_id,
                result_summary={
                    "candidates": len(candidates),
                    "applied": applied,
                    "held": held,
                    "noOp": no_op,
                    "failed": failed,
                },
            )
        except Exception as error:
            code = str(getattr(error, "code", "provider_error"))
            self.intake.fail(
                job_id,
                str(error)[:4000],
                code=code,
                retryable=code not in NON_RETRYABLE_CODES,
            )

    async def _extract(
        self,
        job: dict[str, Any],
        snapshot: dict[str, Any],
    ) -> list[dict[str, Any]]:
        evidence_refs = self._evidence_refs(snapshot)
        exchanges = (
            [
                dict(exchange)
                for exchange in snapshot.get("exchanges") or []
                if isinstance(exchange, dict)
            ]
            if int(snapshot.get("checkpointVersion") or 0) == 1
            else [snapshot]
        )
        search_parts: list[str] = []
        for exchange in exchanges:
            user_evidence = exchange.get("userEvidence")
            if isinstance(user_evidence, dict):
                search_parts.append(str(user_evidence.get("content") or ""))
            for assistant_act in exchange.get("assistantActs") or []:
                if isinstance(assistant_act, dict):
                    search_parts.append(str(assistant_act.get("content") or ""))
        checkpoint_content = "\n".join(search_parts)[:12_000]
        nearby = [
            {
                "id": memory["id"],
                "currentVersionId": memory["currentVersionId"],
                "kind": memory["kind"],
                "subject": memory["subject"],
                "content": memory["content"],
                "confidence": memory["confidence"],
                "confidenceBasis": memory["confidenceBasis"],
                "reviewState": memory["reviewState"],
                "claimMetadata": memory.get("claimMetadata") or {},
                "sourceRefs": memory["sourceRefs"],
            }
            for memory in self.memories.search(checkpoint_content, limit=24)
        ]
        all_persisted: list[dict[str, Any]] = []
        cursor = job.get("pageCursor")
        for page_no in range(8):
            payload = {
                "jobId": str(job["id"]),
                "jobKind": str(job.get("jobKind") or "exchange"),
                "page": page_no + 1,
                "cursor": cursor,
                "evidenceRefs": evidence_refs,
                "checkpoint": snapshot,
                "exchanges": exchanges,
                "nearbyCurrentMemories": nearby,
            }
            envelope = await self.provider.complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "MAYA_HYBRID_MEMORY_CHECKPOINT\n"
                            "Examine the supplied ordered stable exchanges as one "
                            "coherent memory checkpoint. Rolling capture already fixed "
                            "the evidence boundaries; this pass decides canonical memory "
                            "changes. This is extraction, not a conversation summary. "
                            "Notice small passing facts (for example "
                            "location, profession, relationships, preferences, ongoing "
                            "states, commitments, and dated events) even when they are "
                            "not the checkpoint's main subject. Compare claims across "
                            "the full checkpoint so repeated, refined, corrected, or "
                            "contradictory statements are handled together. Emit one "
                            "atomic claim per "
                            "candidate; never pack independently useful facts into a "
                            "compound paragraph. Preserve who believes or reported a "
                            "claim, uncertainty, and time bounds. Do not turn advice Maya "
                            "gave into a fact about the user. Do not infer consent, "
                            "identity, emotion, or permanence from silence or acoustic "
                            "observations. Only the supplied canonical transcript "
                            "revision, authoritative audible assistant acts, and action "
                            "receipts are evidence. Prefer create for a new claim, update "
                            "for a newer version of the same claim, merge only for true "
                            "duplicates, and no_op for non-durable or already represented "
                            "material. Routine reversible claims may apply. Use "
                            "apply_and_flag for material but reversible uncertainty and "
                            "hold for sensitive, contradictory, identity-changing, "
                            "destructive, or source-correction work requiring review. "
                            "The checkpoint createBudget is a hard maximum for genuinely "
                            "new canonical memories; updates, merges, no-ops, and holds "
                            "do not consume it. If more new durable claims exist than fit "
                            "that budget, return the remainder as hold candidates so "
                            "their evidence is retained rather than dropped. "
                            "Use exact supplied IDs and refs only. If more atomic claims "
                            "remain, set hasMore and return a deterministic nextCursor."
                        ),
                    },
                    {"role": "user", "content": canonical_json(payload)},
                ],
                mode="intake",
                schema_hint=INTAKE_SCHEMA,
                usage_context={
                    "session_id": job.get("sessionId"),
                    "turn_id": job.get("userTurnId"),
                    "intake_job_id": str(job["id"]),
                    "operation_id": f"intake:{job['id']}:page:{page_no + 1}",
                    "purpose": "memory_intake",
                },
            )
            data = envelope.get("data", envelope)
            raw_candidates = data.get("candidates")
            if not isinstance(raw_candidates, list):
                raise ValueError("DeepSeek intake omitted candidates[].")
            normalized = [
                candidate
                for candidate in raw_candidates
                if isinstance(candidate, dict)
            ]
            has_more = bool(data.get("hasMore"))
            raw_cursor = data.get("nextCursor") if has_more else None
            next_cursor = (
                dict(raw_cursor)
                if isinstance(raw_cursor, dict)
                else {"cursor": raw_cursor}
                if raw_cursor is not None
                else None
            )
            persisted = self.intake.persist_candidates(
                str(job["id"]),
                normalized,
                has_more=has_more,
                next_cursor=next_cursor,
            )
            if isinstance(persisted, list):
                all_persisted.extend(
                    item for item in persisted if isinstance(item, dict)
                )
            if not has_more:
                break
            if next_cursor is None or next_cursor == cursor:
                raise ValueError("DeepSeek intake pagination did not advance.")
            cursor = next_cursor
        else:
            raise ValueError("DeepSeek intake exceeded eight bounded pages.")
        return list(
            {
                str(candidate["id"]): candidate
                for candidate in all_persisted
                if candidate.get("id")
            }.values()
        )

    @staticmethod
    def _evidence_refs(snapshot: dict[str, Any]) -> list[str]:
        refs: list[str] = []
        exchanges = snapshot.get("exchanges")
        if isinstance(exchanges, list):
            for exchange in exchanges:
                if isinstance(exchange, dict):
                    refs.extend(MemoryIntakeProcessor._evidence_refs(exchange))
        user = snapshot.get("userEvidence")
        if isinstance(user, dict) and user.get("ref"):
            refs.append(str(user["ref"]))
        for key in ("assistantActs", "actionReceipts"):
            values = snapshot.get(key)
            if not isinstance(values, list):
                continue
            refs.extend(
                str(value["ref"])
                for value in values
                if isinstance(value, dict) and value.get("ref")
            )
        return list(dict.fromkeys(refs))
