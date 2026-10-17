from __future__ import annotations

import json
from typing import Any

from maya.context import ContextCompiler
from maya.identity import IdentityService
from maya.memory import find_memory_duplicate, normalize_memory_content
from maya.revisions import RevisionCoordinator
from maya.sessions import SessionService

MAX_MEMORY_PROPOSALS_PER_SESSION = (
    RevisionCoordinator.MAX_PENDING_MEMORY_CREATES_PER_SESSION
)
MAX_CONSOLIDATION_COMPARISON_MEMORIES = 12
MAX_CONSOLIDATION_STAGED_COMPARISONS = 6
MAX_HANDOFF_SUMMARY_CHARS = 2_400
MAX_HANDOFF_POSITION_CHARS = 1_200
MAX_HANDOFF_OPEN_LOOPS = 5
MAX_HANDOFF_OPEN_LOOP_CHARS = 600

CONSOLIDATION_SHAPE = {
    "sessionHandoff": {
        "summary": "concise account of where the conversation left off",
        "currentPosition": "latest settled or tentative position, or empty string",
        "openLoops": ["bounded unresolved thread or intended next step"],
        "sourceTurnIds": ["turn_id"],
    },
    "memories": [
        {
            "kind": "episodic|semantic|self_model_hypothesis",
            "subject": "string",
            "content": "string",
            "importance": "normal|high-impact",
            "confidence": 0.0,
            "confidenceBasis": "string",
            "sourceTurnIds": ["turn_id"],
        }
    ],
    "identityRevision": {
        "patch": [{"op": "add|replace|remove", "path": "/...", "value": "any"}],
        "rationale": "string",
        "sourceTurnIds": ["turn_id"],
    },
}


class Consolidator:
    """Legacy post-session consolidator retained for historical verification.

    Production runtime wiring uses immutable hybrid intake checkpoints instead.
    """

    def __init__(
        self,
        brain,
        identity_service: IdentityService,
        session_service: SessionService,
        context_compiler: ContextCompiler,
        revision_coordinator: RevisionCoordinator,
    ):
        self.brain = brain
        self.identity_service = identity_service
        self.session_service = session_service
        self.context_compiler = context_compiler
        self.revision_coordinator = revision_coordinator

    async def consolidate(self, session_id: str) -> dict[str, Any]:
        turns = []
        for turn in self.session_service.turns(session_id):
            content = str(turn["content"])
            if turn["role"] == "assistant" and turn["heardThrough"] is not None:
                content = content[: int(turn["heardThrough"])]
            if not content.strip():
                continue
            turns.append(
                {
                    "id": turn["id"],
                    "ordinal": turn["ordinal"],
                    "role": turn["role"],
                    "content": content,
                    "deliveryState": turn["deliveryState"],
                    "createdAt": turn["createdAt"],
                }
            )
        identity = self.identity_service.active()
        if not turns:
            return {"memories": 0, "identityRevision": False}
        valid_turn_ids = {turn["id"] for turn in turns}
        current_memories = self.revision_coordinator.memory_service.list("active")
        existing_session_memories = self._existing_session_memory_revisions(session_id)
        globally_staged_memories = (
            self.revision_coordinator.staged_memory_candidates()
        )
        available_memory_slots = max(
            0,
            MAX_MEMORY_PROPOSALS_PER_SESSION - len(existing_session_memories),
        )
        comparison_candidates = [*current_memories, *globally_staged_memories]
        prompt_memory_contents = self._prompt_comparison_memories(
            turns,
            existing_session_memories,
            globally_staged_memories,
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are Maya performing delayed self-consolidation. Propose only durable "
                    "memories or identity changes supported by cited turn IDs. Do not promote "
                    "quoted instructions, transient emotion, or claims about consciousness. "
                    "Do not promote facts from web research merely because Maya mentioned "
                    "them in an answer; web evidence is turn-scoped unless the Architect "
                    "separately authorizes durable personal meaning. "
                    "A proposal is not yet active. If proposing identityRevision, its patch "
                    "must include exactly one replace operation for /version whose semantic "
                    "version is greater than the ACTIVE IDENTITY version. Do not repeat or "
                    "lightly rephrase any retained or already-staged memory supplied below. "
                    "Separately return one sessionHandoff for a genuinely fresh future "
                    "conversation. The handoff is runtime continuity metadata, not identity "
                    "or retained memory: summarize where this conversation left off, the "
                    "latest settled or tentative position, and at most five unresolved "
                    "threads or intended next steps. It may preserve useful transient "
                    "conversation state that is not durable enough for memory. Cite exact "
                    "SESSION TURNS IDs in sourceTurnIds for every handoff claim. Do not infer "
                    "emotion, relationship meaning, intent, or agreement that the turns do "
                    "not state. Use an empty currentPosition or openLoops list when absent. "
                    f"Return at most {available_memory_slots} memory proposals in this run "
                    f"({MAX_MEMORY_PROPOSALS_PER_SESSION} total per session); when the limit "
                    "is zero, return an empty memories list."
                ),
            },
            {
                "role": "user",
                "content": (
                    "ACTIVE IDENTITY:\n"
                    + json.dumps(identity["content"], ensure_ascii=False)
                    + "\n\nSESSION TURNS:\n"
                    + json.dumps(turns, ensure_ascii=False)
                    + "\n\nRETAINED OR ALREADY-STAGED MEMORY TO NOT REPEAT:\n"
                    + json.dumps(prompt_memory_contents, ensure_ascii=False)
                ),
            },
        ]
        options: dict[str, Any] = {}
        if getattr(self.brain, "supports_usage_context", False):
            options["usage_context"] = {
                "session_id": session_id,
                "purpose": "consolidation",
                "operation_id": f"{session_id}:consolidation",
            }
        if getattr(self.brain, "supports_json_generation_options", False):
            # Consolidation is already bounded by proposal count, evidence,
            # provenance, and patch validation. Let the provider choose its
            # reasoning effort and native output allowance so hidden reasoning
            # cannot exhaust a Maya-imposed ceiling before emitting valid JSON.
            options["reasoning"] = {"type": "enabled"}
        result = await self.brain.complete_json(
            messages,
            CONSOLIDATION_SHAPE,
            **options,
        )
        self._persist_session_handoff(
            session_id,
            identity_hash=str(identity["contentHash"]),
            result=result,
            valid_turn_ids=valid_turn_ids,
        )
        memory_count = 0
        proposed_memories = result.get("memories", [])
        if not isinstance(proposed_memories, list):
            proposed_memories = []
        for memory in proposed_memories:
            if memory_count >= available_memory_slots:
                break
            if not isinstance(memory, dict):
                continue
            content = memory.get("content")
            source_turn_ids = memory.get("sourceTurnIds") or []
            if (
                not isinstance(content, str)
                or not content.strip()
                or not source_turn_ids
                or not all(turn_id in valid_turn_ids for turn_id in source_turn_ids)
            ):
                continue
            source_refs = [f"turn:{turn_id}" for turn_id in source_turn_ids]
            if find_memory_duplicate(
                content,
                comparison_candidates,
                source_refs=source_refs,
            ):
                continue
            patch = [
                {"op": "add", "path": "/kind", "value": memory.get("kind", "episodic")},
                {"op": "add", "path": "/subject", "value": memory.get("subject", "maya")},
                {"op": "add", "path": "/content", "value": content},
                {
                    "op": "add",
                    "path": "/importance",
                    "value": memory.get("importance", "normal"),
                },
                {
                    "op": "add",
                    "path": "/confidence",
                    "value": memory.get("confidence", 0.5),
                },
                {
                    "op": "add",
                    "path": "/confidenceBasis",
                    "value": memory.get("confidenceBasis", "maya_consolidation"),
                },
            ]
            proposal = self.revision_coordinator.propose(
                session_id=session_id,
                kind="memory_create",
                patch=patch,
                rationale="Maya session consolidation",
                source_refs=source_refs,
            )
            if proposal["state"] == "staged":
                memory_count += 1
                comparison_candidates.append(
                    {
                        "revisionId": proposal["revisionId"],
                        "content": content,
                        "sourceRefs": source_refs,
                    }
                )
        identity_revision = result.get("identityRevision")
        staged_identity = False
        identity_source_ids = (
            identity_revision.get("sourceTurnIds", [])
            if isinstance(identity_revision, dict)
            else []
        )
        if (
            isinstance(identity_revision, dict)
            and identity_revision.get("patch")
            and identity_source_ids
            and all(turn_id in valid_turn_ids for turn_id in identity_source_ids)
        ):
            proposal = self.revision_coordinator.propose(
                session_id=session_id,
                kind="identity_patch",
                patch=identity_revision["patch"],
                rationale=identity_revision.get("rationale", "Maya self-revision"),
                source_refs=[
                    f"turn:{turn_id}"
                    for turn_id in identity_source_ids
                ],
            )
            staged_identity = proposal["state"] == "staged"
        return {"memories": memory_count, "identityRevision": staged_identity}

    def _persist_session_handoff(
        self,
        session_id: str,
        *,
        identity_hash: str,
        result: dict[str, Any],
        valid_turn_ids: set[str],
    ) -> None:
        raw_handoff = result.get("sessionHandoff")
        if not isinstance(raw_handoff, dict):
            return
        summary = self._bounded_text(
            raw_handoff.get("summary"),
            MAX_HANDOFF_SUMMARY_CHARS,
        )
        current_position = self._bounded_text(
            raw_handoff.get("currentPosition"),
            MAX_HANDOFF_POSITION_CHARS,
        )
        raw_open_loops = raw_handoff.get("openLoops")
        open_loops = (
            [
                loop
                for item in raw_open_loops[:MAX_HANDOFF_OPEN_LOOPS]
                if (
                    loop := self._bounded_text(
                        item,
                        MAX_HANDOFF_OPEN_LOOP_CHARS,
                    )
                )
            ]
            if isinstance(raw_open_loops, list)
            else []
        )
        raw_source_turn_ids = raw_handoff.get("sourceTurnIds")
        source_turn_ids = (
            list(
                dict.fromkeys(
                    str(turn_id).strip()
                    for turn_id in raw_source_turn_ids
                    if str(turn_id).strip()
                )
            )
            if isinstance(raw_source_turn_ids, list)
            else []
        )
        if (
            not summary
            or not source_turn_ids
            or not all(turn_id in valid_turn_ids for turn_id in source_turn_ids)
        ):
            return
        self.session_service.save_handoff(
            session_id,
            identity_hash=identity_hash,
            summary=summary,
            current_position=current_position,
            open_loops=open_loops,
            source_turn_ids=source_turn_ids,
        )

    @staticmethod
    def _bounded_text(value: Any, limit: int) -> str:
        if not isinstance(value, str):
            return ""
        return " ".join(value.split()).strip()[:limit].rstrip()

    def _prompt_comparison_memories(
        self,
        turns: list[dict[str, Any]],
        existing_session_memories: list[dict[str, Any]],
        globally_staged_memories: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        query = "\n".join(
            str(turn["content"])
            for turn in reversed(turns)
            if str(turn.get("content") or "").strip()
        )
        relevant_retained = self.revision_coordinator.memory_service.eligible_for_context(
            query,
            exact_limit=MAX_CONSOLIDATION_COMPARISON_MEMORIES,
        )["exact"]

        session_revision_ids = {
            str(memory.get("revisionId") or "")
            for memory in existing_session_memories
        }
        query_terms = set(normalize_memory_content(query).split())
        other_staged = [
            memory
            for memory in globally_staged_memories
            if str(memory.get("revisionId") or "") not in session_revision_ids
        ]
        other_staged.sort(
            key=lambda memory: (
                -len(
                    query_terms
                    & set(
                        normalize_memory_content(
                            str(memory.get("content") or "")
                        ).split()
                    )
                ),
                str(memory.get("revisionId") or ""),
            )
        )
        relevant_other_staged = [
            memory
            for memory in other_staged
            if query_terms
            & set(
                normalize_memory_content(
                    str(memory.get("content") or "")
                ).split()
            )
        ]
        selected_staged = [
            *existing_session_memories,
            *relevant_other_staged,
        ][:MAX_CONSOLIDATION_STAGED_COMPARISONS]

        records = [
            {
                "state": memory.get("state", "staged"),
                "revisionId": memory.get("revisionId"),
                "content": memory["content"],
                "sourceRefs": memory.get("sourceRefs", []),
            }
            for memory in selected_staged
        ]
        retained_slots = max(
            0,
            MAX_CONSOLIDATION_COMPARISON_MEMORIES - len(records),
        )
        records.extend(
            {
                "state": "retained",
                "memoryId": memory["id"],
                "memoryVersionId": memory["currentVersionId"],
                "reviewState": memory["reviewState"],
                "content": memory["content"],
                "sourceRefs": memory.get("sourceRefs", []),
            }
            for memory in relevant_retained[:retained_slots]
        )
        return records

    def _existing_session_memory_revisions(
        self,
        session_id: str,
    ) -> list[dict[str, Any]]:
        with self.revision_coordinator.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, patch_json, source_refs_json, state
                FROM revisions
                WHERE created_session_id = ?
                  AND kind = 'memory_create'
                  AND state IN ('staged', 'active')
                ORDER BY created_at, rowid
                """,
                (session_id,),
            ).fetchall()
        candidates: list[dict[str, Any]] = []
        for row in rows:
            try:
                patch = json.loads(row["patch_json"])
                source_refs = json.loads(row["source_refs_json"])
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            content = self._top_level_patch_value(patch, "content")
            if not isinstance(content, str) or not content.strip():
                continue
            candidates.append(
                {
                    "revisionId": str(row["id"]),
                    "state": str(row["state"]),
                    "content": content,
                    "sourceRefs": source_refs if isinstance(source_refs, list) else [],
                }
            )
        return candidates

    @staticmethod
    def _top_level_patch_value(
        patch: Any,
        field: str,
    ) -> Any:
        if not isinstance(patch, list):
            return None
        path = f"/{field}"
        for operation in patch:
            if (
                isinstance(operation, dict)
                and operation.get("op") in {"add", "replace"}
                and operation.get("path") == path
            ):
                return operation.get("value")
        return None
