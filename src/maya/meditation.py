from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from maya.app_settings import AppSettingsService
from maya.db import Database
from maya.graph import MemoryGraphService
from maya.identity import IdentityService
from maya.intake import MemoryIntakeService
from maya.main_prompt import MainPromptService
from maya.memory import DEFAULT_MEMORY_SCOPES, MEMORY_MUTABLE_FIELDS, MemoryService
from maya.util import canonical_json, new_id, utc_now

MEDITATION_SCHEMA = {
    "reflection": "first-person maintenance reflection; no hidden chain-of-thought",
    "summary": "short change digest",
    "focalDispositions": [
        {
            "memoryVersionId": "exact supplied version id",
            "disposition": (
                "kept | deferred | revised | split | merged | flagged | "
                "soft_deleted"
            ),
            "rationale": "brief outcome",
        }
    ],
    "claimCoverage": [
        {
            "claimId": "exact supplied claim id",
            "representation": (
                "retained_atomic | retained_in_replacement | projected_atomic | "
                "split_atomic | existing_atomic"
            ),
            "targetMemoryId": "exact existing/source memory id or empty for a new memory",
            "operationKey": (
                "stable key matching payload.operationKey or an empty string"
            ),
            "rationale": "why this is the claim's complete active representation",
        }
    ],
    "changes": [
        {
            "disposition": "apply | apply_and_flag | hold",
            "urgency": "routine | important | urgent",
            "rationale": "why this change is warranted",
            "dependencyGroup": "stable group label",
            "operations": [
                {
                    "type": (
                        "memory_create | memory_update | memory_split | "
                        "memory_merge | memory_review | memory_soft_delete | "
                        "memory_restore | identity_patch | "
                        "main_prompt_update | setting_update | source_correction | "
                        "graph_entity_review | graph_alias_review | "
                        "graph_edge_review"
                    ),
                    "targetType": "memory | graph | identity | main_prompt | setting | transcript",
                    "targetId": "exact supplied id or null for create",
                    "expectedVersionId": "exact supplied version id or null",
                    "payload": {
                        "sourceRefs": [
                            "exact focal evidence refs for every memory mutation"
                        ],
                        "operationKey": "stable key used by claimCoverage",
                        "claimIds": ["exact supplied claim id"],
                        "sourceMemoryId": "source memory for a projected atomic memory",
                        "parts": [
                            {
                                "operationKey": "stable key used by claimCoverage",
                                "claimIds": ["exactly one supplied claim id"],
                                "kind": "semantic",
                                "subject": "atomic subject",
                                "content": "one independently changing claim",
                            }
                        ],
                    },
                    "dependencies": [],
                    "summary": "short user-facing action",
                }
            ],
        }
    ],
    "followup": {
        "question": "at most one useful next-session question, or empty string",
        "rationale": "why asking would help",
        "sourceRefs": ["exact supplied source ref"],
    },
}

MEDITATION_EXTRACTION_SCHEMA = {
    "summary": "short batch extraction digest",
    "memoryAnalyses": [
        {
            "memoryId": "exact supplied memory id",
            "memoryVersionId": "exact supplied currentVersionId",
            "atomicity": "atomic | compound",
            "rationale": "why the memory is atomic or compound",
            "claims": [
                {
                    "statement": "one independently useful retained claim",
                    "claimType": (
                        "fact | event | state | preference | belief | advice | "
                        "commitment | relationship | self_observation | other"
                    ),
                    "subject": "who or what the claim is about",
                    "temporalScope": "exact or approximate time bounds, or timeless",
                    "entities": ["names, places, roles, organizations, or objects"],
                    "sourceRefs": ["exact supplied source refs supporting this claim"],
                }
            ],
        }
    ],
}

MEDITATION_LINKAGE_SCHEMA = {
    "reflection": "concise global corpus-maintenance reflection",
    "summary": "short global linkage digest",
    "memoryDispositions": MEDITATION_SCHEMA["focalDispositions"],
    "clusters": [
        {
            "clusterId": "stable descriptive label",
            "purpose": (
                "split | merge | deduplicate | contradiction | temporal_update | "
                "graph_link | identity_alignment | other"
            ),
            "memoryVersionIds": ["exact supplied memory version ids"],
            "claimIds": ["exact supplied claim ids"],
            "requiresChange": True,
            "rationale": "why these claims require joint evidence adjudication",
        }
    ],
    "followup": MEDITATION_SCHEMA["followup"],
}

MEDITATION_REPAIR_SCHEMA = {
    "repairs": [
        {
            "group": "exact supplied evidence group number",
            "correctionRationale": "brief explanation of how the validation error was fixed",
            "proposal": MEDITATION_SCHEMA,
        }
    ]
}

SUPPORTED_OPERATIONS = {
    "memory_create",
    "memory_update",
    "memory_split",
    "memory_merge",
    "memory_review",
    "memory_soft_delete",
    "memory_restore",
    "identity_patch",
    "main_prompt_update",
    "setting_update",
    "source_correction",
    "graph_entity_review",
    "graph_alias_review",
    "graph_edge_review",
}
ARCHITECT_REVIEW_OPERATIONS = {
    "identity_patch",
    "main_prompt_update",
    "setting_update",
    "source_correction",
}
FLAGGED_OPERATIONS = {
    "memory_split",
    "memory_merge",
    "memory_soft_delete",
    "memory_restore",
}


class MeditationService:
    """DeepSeek-owned reflection plus governed, reversible state maintenance."""

    MAX_MEMORIES_PER_BATCH = 12
    MAX_COMPOUND_ACTIONS_PER_RUN = 12

    def __init__(
        self,
        database: Database,
        memories: MemoryService,
        identity: IdentityService,
        main_prompt: MainPromptService,
        app_settings: AppSettingsService,
        graph: MemoryGraphService,
        intake: MemoryIntakeService,
        provider: Any,
    ) -> None:
        self.database = database
        self.memories = memories
        self.identity = identity
        self.main_prompt = main_prompt
        self.app_settings = app_settings
        self.graph = graph
        self.intake = intake
        self.provider = provider

    @property
    def configured(self) -> bool:
        return bool(getattr(self.provider, "configured", False))

    async def run(
        self,
        *,
        background_run_id: str | None = None,
        focus: str | None = None,
    ) -> dict[str, Any]:
        if background_run_id:
            existing = self._report_for_background(background_run_id)
            if existing is not None:
                return {"outcome": "already_complete", "report": existing}
        report_id = new_id("meditation-report")
        snapshot = self._focal_snapshot(background_run_id, focus)
        now = utc_now()
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO meditation_reports(
                    id, background_run_id, status, focal_snapshot_json,
                    reflection, change_digest_json, provider, model, error,
                    created_at, completed_at
                ) VALUES (?, ?, 'draft', ?, '', '{}', 'deepseek', ?, NULL, ?, NULL)
                """,
                (
                    report_id,
                    background_run_id,
                    canonical_json(snapshot),
                    str(getattr(self.provider, "model", "")),
                    now,
                ),
            )
            self._event(
                connection,
                "report_started",
                report_id=report_id,
                metadata={"backgroundRunId": background_run_id},
            )
        if not self.configured:
            self._fail_report(report_id, "DeepSeek maintenance is not configured.")
            return {
                "outcome": "failed",
                "reason": "provider_unconfigured",
                "reportId": report_id,
            }

        extraction_snapshots = self._extraction_snapshots(snapshot)
        phase_receipts: list[dict[str, Any]] = []
        analyses: list[dict[str, Any]] = []
        change_set_ids: list[str] = []
        outcomes: list[dict[str, Any]] = []
        reflections: list[str] = []
        summaries: list[str] = []
        followup: dict[str, Any] | None = None
        provider_name = "deepseek"
        provider_model = str(getattr(self.provider, "model", ""))

        for batch_index, batch_snapshot in enumerate(
            extraction_snapshots,
            start=1,
        ):
            memory_ids = [
                str(memory["id"])
                for memory in batch_snapshot.get("memories") or []
                if isinstance(memory, Mapping) and memory.get("id")
            ]
            try:
                envelope = await self.provider.complete(
                    [
                        {
                            "role": "system",
                            "content": self._extraction_prompt(
                                batch_index,
                                len(extraction_snapshots),
                            ),
                        },
                        {
                            "role": "user",
                            "content": canonical_json(batch_snapshot),
                        },
                    ],
                    mode="meditation",
                    schema_hint=MEDITATION_EXTRACTION_SCHEMA,
                    usage_context={
                        "background_run_id": background_run_id,
                        "operation_id": (
                            f"meditation:{report_id}:extract:{batch_index}"
                        ),
                        "purpose": "maya_meditation_claim_extraction",
                    },
                )
                data = envelope.get("data", envelope)
                if not isinstance(data, dict):
                    raise ValueError(
                        "DeepSeek claim extraction returned no JSON object."
                    )
                batch_analyses = self._validated_memory_analyses(
                    batch_snapshot,
                    data.get("memoryAnalyses"),
                )
                batch_summary = self._bounded(data.get("summary"), 2_000)
                provider_name = str(envelope.get("provider") or provider_name)
                provider_model = str(envelope.get("model") or provider_model)
                if batch_summary:
                    summaries.append(batch_summary)
                analyses.extend(batch_analyses)
                phase_receipts.append(
                    {
                        "phase": "claim_extraction",
                        "batch": batch_index,
                        "batchCount": len(extraction_snapshots),
                        "status": "complete",
                        "memoryCount": len(memory_ids),
                        "memoryIds": memory_ids,
                        "requestId": envelope.get("requestId"),
                        "provider": provider_name,
                        "model": provider_model,
                        "summary": batch_summary,
                        "analysisCount": len(batch_analyses),
                    }
                )
            except Exception as error:
                phase_receipts.append(
                    {
                        "phase": "claim_extraction",
                        "batch": batch_index,
                        "batchCount": len(extraction_snapshots),
                        "status": "failed",
                        "memoryCount": len(memory_ids),
                        "memoryIds": memory_ids,
                        "errorCode": str(
                            getattr(error, "code", None)
                            or "claim_extraction_failed"
                        ),
                        "error": str(error)[:4_000]
                        or error.__class__.__name__,
                    }
                )
            self._checkpoint_batched_report(
                report_id,
                batch_receipts=phase_receipts,
                change_set_ids=change_set_ids,
                outcomes=outcomes,
                reflections=reflections,
                summaries=summaries,
                followup=followup,
                provider=provider_name,
                model=provider_model,
            )

        successful_version_ids = {
            str(analysis["memoryVersionId"]) for analysis in analyses
        }
        linkage_snapshot = self._linkage_snapshot(
            snapshot,
            analyses,
        )
        linkage_dispositions: list[dict[str, Any]] = []
        action_groups: list[dict[str, Any]] = []
        linkage_failed = False
        if analyses:
            try:
                linkage_envelope = await self.provider.complete(
                    [
                        {
                            "role": "system",
                            "content": self._linkage_prompt(),
                        },
                        {
                            "role": "user",
                            "content": canonical_json(linkage_snapshot),
                        },
                    ],
                    mode="meditation",
                    schema_hint=MEDITATION_LINKAGE_SCHEMA,
                    usage_context={
                        "background_run_id": background_run_id,
                        "operation_id": f"meditation:{report_id}:global-linkage",
                        "purpose": "maya_meditation_global_linkage",
                    },
                )
                linkage_data = linkage_envelope.get("data", linkage_envelope)
                if not isinstance(linkage_data, dict):
                    raise ValueError(
                        "DeepSeek global linkage returned no JSON object."
                    )
                linkage_dispositions = self._validated_global_dispositions(
                    successful_version_ids,
                    linkage_data.get("memoryDispositions"),
                    analyses=analyses,
                )
                clusters = self._validated_linkage_clusters(
                    linkage_data.get("clusters"),
                    analyses,
                    linkage_dispositions,
                )
                action_groups = self._merge_overlapping_clusters(clusters)
                linkage_reflection = self._bounded(
                    linkage_data.get("reflection"),
                    20_000,
                )
                linkage_summary = self._bounded(
                    linkage_data.get("summary"),
                    2_000,
                )
                if linkage_reflection:
                    reflections.append(linkage_reflection)
                if linkage_summary:
                    summaries.append(linkage_summary)
                if followup is None:
                    followup = self._queue_followup(
                        report_id,
                        linkage_data.get("followup"),
                        snapshot,
                    )
                provider_name = str(
                    linkage_envelope.get("provider") or provider_name
                )
                provider_model = str(
                    linkage_envelope.get("model") or provider_model
                )
                phase_receipts.append(
                    {
                        "phase": "global_linkage",
                        "status": "complete",
                        "memoryCount": len(successful_version_ids),
                        "memoryVersionIds": sorted(successful_version_ids),
                        "requestId": linkage_envelope.get("requestId"),
                        "provider": provider_name,
                        "model": provider_model,
                        "summary": linkage_summary,
                        "clusterCount": len(clusters),
                        "actionGroupCount": len(action_groups),
                    }
                )
            except Exception as error:
                linkage_failed = True
                phase_receipts.append(
                    {
                        "phase": "global_linkage",
                        "status": "failed",
                        "memoryCount": len(successful_version_ids),
                        "errorCode": str(
                            getattr(error, "code", None)
                            or "global_linkage_failed"
                        ),
                        "error": str(error)[:4_000]
                        or error.__class__.__name__,
                    }
                )
        else:
            linkage_failed = True
            phase_receipts.append(
                {
                    "phase": "global_linkage",
                    "status": "failed",
                    "memoryCount": 0,
                    "errorCode": "no_successful_claim_extraction",
                    "error": "No claim-extraction batch completed.",
                }
            )

        self._checkpoint_batched_report(
            report_id,
            batch_receipts=phase_receipts,
            change_set_ids=change_set_ids,
            outcomes=outcomes,
            reflections=reflections,
            summaries=summaries,
            followup=followup,
            provider=provider_name,
            model=provider_model,
        )

        action_version_ids = {
            version_id
            for group in action_groups
            for version_id in group["memoryVersionIds"]
        }
        if not linkage_failed:
            non_action_dispositions = [
                disposition
                for disposition in linkage_dispositions
                if disposition["memoryVersionId"] not in action_version_ids
                and disposition["disposition"] != "deferred"
            ]
            self._record_version_treads(
                report_id,
                non_action_dispositions,
                operation_id=f"{report_id}:global-linkage",
            )

        memories_by_version = {
            str(memory["currentVersionId"]): memory
            for memory in snapshot.get("memories") or []
            if isinstance(memory, Mapping) and memory.get("currentVersionId")
        }
        analyses_by_version = {
            str(analysis["memoryVersionId"]): analysis
            for analysis in analyses
        }
        repair_queue: list[dict[str, Any]] = []
        for group_index, group in enumerate(action_groups, start=1):
            group_versions = [
                version_id
                for version_id in group["memoryVersionIds"]
                if version_id in memories_by_version
            ]
            group_memories = [
                memories_by_version[version_id]
                for version_id in group_versions
            ]
            evidence_snapshot = {
                **snapshot,
                "phase": "evidence_adjudication",
                "selection": {
                    **dict(snapshot.get("selection") or {}),
                    "group": group_index,
                    "groupCount": len(action_groups),
                    "memoryCount": len(group_memories),
                    "completeDispositionCoverageRequired": True,
                },
                "memories": group_memories,
                "claimAnalyses": [
                    analyses_by_version[version_id]
                    for version_id in group_versions
                ],
                "linkageClusters": group["clusters"],
                "corpusIndex": linkage_snapshot["corpusIndex"],
            }
            envelope: dict[str, Any] | None = None
            data: dict[str, Any] | None = None
            try:
                envelope = await self.provider.complete(
                    [
                        {
                            "role": "system",
                            "content": self._evidence_prompt(
                                group_index,
                                len(action_groups),
                            ),
                        },
                        {
                            "role": "user",
                            "content": canonical_json(evidence_snapshot),
                        },
                    ],
                    mode="meditation",
                    schema_hint=MEDITATION_SCHEMA,
                    usage_context={
                        "background_run_id": background_run_id,
                        "operation_id": (
                            f"meditation:{report_id}:evidence:{group_index}"
                        ),
                        "purpose": "maya_meditation_evidence_adjudication",
                    },
                )
                data = envelope.get("data", envelope)
                if not isinstance(data, dict):
                    raise ValueError(
                        "DeepSeek evidence adjudication returned no JSON object."
                    )
                proposal = self._execute_evidence_proposal(
                    report_id=report_id,
                    background_run_id=background_run_id,
                    group_index=group_index,
                    evidence_snapshot=evidence_snapshot,
                    group_memories=group_memories,
                    data=data,
                    ordinal_offset=len(change_set_ids),
                )
                if proposal["reflection"]:
                    reflections.append(str(proposal["reflection"]))
                if proposal["summary"]:
                    summaries.append(str(proposal["summary"]))
                change_set_ids.extend(proposal["changeSetIds"])
                outcomes.extend(proposal["outcomes"])
                provider_name = str(envelope.get("provider") or provider_name)
                provider_model = str(envelope.get("model") or provider_model)
                phase_receipts.append(
                    {
                        "phase": "evidence_adjudication",
                        "group": group_index,
                        "groupCount": len(action_groups),
                        "status": proposal["status"],
                        "classification": proposal["classification"],
                        "memoryCount": len(group_memories),
                        "memoryIds": [
                            str(memory["id"]) for memory in group_memories
                        ],
                        "requestId": envelope.get("requestId"),
                        "provider": provider_name,
                        "model": provider_model,
                        "summary": proposal["summary"],
                        "claimCoverageCount": len(proposal["claimCoverage"]),
                        "claimCoverage": proposal["claimCoverage"],
                        "changeSetIds": proposal["changeSetIds"],
                        "outcomes": proposal["outcomes"],
                    }
                )
            except Exception as error:
                classification = (
                    "proposal_invalid" if data is not None else "provider_failed"
                )
                receipt = {
                    "phase": "evidence_adjudication",
                    "group": group_index,
                    "groupCount": len(action_groups),
                    "status": "repair_pending",
                    "classification": classification,
                    "memoryCount": len(group_memories),
                    "memoryIds": [
                        str(memory["id"]) for memory in group_memories
                    ],
                    "requestId": envelope.get("requestId") if envelope else None,
                    "provider": (
                        str(envelope.get("provider") or provider_name)
                        if envelope
                        else provider_name
                    ),
                    "model": (
                        str(envelope.get("model") or provider_model)
                        if envelope
                        else provider_model
                    ),
                    "errorCode": str(
                        getattr(error, "code", None)
                        or (
                            "evidence_proposal_invalid"
                            if data is not None
                            else "evidence_provider_failed"
                        )
                    ),
                    "error": str(error)[:4_000] or error.__class__.__name__,
                }
                phase_receipts.append(receipt)
                repair_queue.append(
                    {
                        "group": group_index,
                        "receipt": receipt,
                        "evidenceSnapshot": evidence_snapshot,
                        "groupMemories": group_memories,
                        "invalidProposal": data,
                    }
                )
            self._checkpoint_batched_report(
                report_id,
                batch_receipts=phase_receipts,
                change_set_ids=change_set_ids,
                outcomes=outcomes,
                reflections=reflections,
                summaries=summaries,
                followup=followup,
                provider=provider_name,
                model=provider_model,
            )

        if repair_queue:
            repair_payload = {
                "phase": "evidence_repair",
                "reportId": report_id,
                "groupCount": len(action_groups),
                "corpusIndex": linkage_snapshot["corpusIndex"],
                "repairGroups": [
                    {
                        "group": int(item["group"]),
                        "failureClassification": item["receipt"]["classification"],
                        "errorCode": item["receipt"]["errorCode"],
                        "error": item["receipt"]["error"],
                        "initialRequestId": item["receipt"].get("requestId"),
                        "invalidProposal": item["invalidProposal"],
                        "evidence": {
                            "selection": item["evidenceSnapshot"]["selection"],
                            "memories": item["evidenceSnapshot"]["memories"],
                            "claimAnalyses": item["evidenceSnapshot"][
                                "claimAnalyses"
                            ],
                            "linkageClusters": item["evidenceSnapshot"][
                                "linkageClusters"
                            ],
                        },
                    }
                    for item in repair_queue
                ],
            }
            repair_receipt: dict[str, Any] = {
                "phase": "evidence_repair",
                "status": "running",
                "memoryCount": sum(
                    len(item["groupMemories"]) for item in repair_queue
                ),
                "groupCount": len(repair_queue),
                "groups": [int(item["group"]) for item in repair_queue],
            }
            phase_receipts.append(repair_receipt)
            self._checkpoint_batched_report(
                report_id,
                batch_receipts=phase_receipts,
                change_set_ids=change_set_ids,
                outcomes=outcomes,
                reflections=reflections,
                summaries=summaries,
                followup=followup,
                provider=provider_name,
                model=provider_model,
            )
            try:
                repair_envelope = await self.provider.complete(
                    [
                        {
                            "role": "system",
                            "content": self._repair_prompt(len(repair_queue)),
                        },
                        {
                            "role": "user",
                            "content": canonical_json(repair_payload),
                        },
                    ],
                    mode="meditation",
                    schema_hint=MEDITATION_REPAIR_SCHEMA,
                    usage_context={
                        "background_run_id": background_run_id,
                        "operation_id": f"meditation:{report_id}:evidence-repair",
                        "purpose": "maya_meditation_evidence_repair",
                    },
                )
                repair_data = repair_envelope.get("data", repair_envelope)
                if not isinstance(repair_data, dict):
                    raise ValueError(
                        "DeepSeek evidence repair returned no JSON object."
                    )
                raw_repairs = repair_data.get("repairs")
                if not isinstance(raw_repairs, list):
                    raise ValueError(
                        "DeepSeek evidence repair requires repairs[]."
                    )
                expected_groups = {int(item["group"]) for item in repair_queue}
                repairs_by_group: dict[int, dict[str, Any]] = {}
                for raw_repair in raw_repairs:
                    if not isinstance(raw_repair, Mapping):
                        continue
                    try:
                        repair_group = int(raw_repair.get("group"))
                    except (TypeError, ValueError):
                        continue
                    if (
                        repair_group not in expected_groups
                        or repair_group in repairs_by_group
                        or not isinstance(raw_repair.get("proposal"), Mapping)
                    ):
                        continue
                    repairs_by_group[repair_group] = dict(raw_repair)

                repaired_count = 0
                unresolved_count = 0
                application_failed_count = 0
                for queued in repair_queue:
                    group_index = int(queued["group"])
                    receipt = queued["receipt"]
                    raw_repair = repairs_by_group.get(group_index)
                    repair_audit = {
                        "attempted": True,
                        "requestId": repair_envelope.get("requestId"),
                        "initialClassification": receipt["classification"],
                        "initialErrorCode": receipt["errorCode"],
                        "initialError": receipt["error"],
                    }
                    if raw_repair is None:
                        receipt.update(
                            {
                                "status": "unresolved",
                                "classification": "proposal_unresolved",
                                "errorCode": "evidence_repair_missing_group",
                                "error": (
                                    "Aggregate evidence repair omitted a valid "
                                    f"proposal for group {group_index}."
                                ),
                                "repair": {
                                    **repair_audit,
                                    "outcome": "missing",
                                },
                            }
                        )
                        unresolved_count += 1
                        continue
                    proposal_data = dict(raw_repair["proposal"])
                    try:
                        proposal = self._execute_evidence_proposal(
                            report_id=report_id,
                            background_run_id=background_run_id,
                            group_index=group_index,
                            evidence_snapshot=queued["evidenceSnapshot"],
                            group_memories=queued["groupMemories"],
                            data=proposal_data,
                            ordinal_offset=len(change_set_ids),
                        )
                    except Exception as error:
                        receipt.update(
                            {
                                "status": "unresolved",
                                "classification": "proposal_unresolved",
                                "errorCode": str(
                                    getattr(error, "code", None)
                                    or "evidence_repair_invalid"
                                ),
                                "error": str(error)[:4_000]
                                or error.__class__.__name__,
                                "repair": {
                                    **repair_audit,
                                    "outcome": "invalid",
                                    "correctionRationale": self._bounded(
                                        raw_repair.get("correctionRationale"),
                                        2_000,
                                    ),
                                },
                            }
                        )
                        unresolved_count += 1
                        continue

                    change_set_ids.extend(proposal["changeSetIds"])
                    outcomes.extend(proposal["outcomes"])
                    if proposal["reflection"]:
                        reflections.append(str(proposal["reflection"]))
                    if proposal["summary"]:
                        summaries.append(str(proposal["summary"]))
                    receipt.update(
                        {
                            "status": proposal["status"],
                            "classification": (
                                "repaired"
                                if proposal["status"] == "complete"
                                else proposal["classification"]
                            ),
                            "repairRequestId": repair_envelope.get("requestId"),
                            "summary": proposal["summary"],
                            "claimCoverageCount": len(
                                proposal["claimCoverage"]
                            ),
                            "claimCoverage": proposal["claimCoverage"],
                            "changeSetIds": proposal["changeSetIds"],
                            "outcomes": proposal["outcomes"],
                            "repair": {
                                **repair_audit,
                                "outcome": (
                                    "repaired"
                                    if proposal["status"] == "complete"
                                    else proposal["classification"]
                                ),
                                "correctionRationale": self._bounded(
                                    raw_repair.get("correctionRationale"),
                                    2_000,
                                ),
                            },
                        }
                    )
                    receipt.pop("errorCode", None)
                    receipt.pop("error", None)
                    if proposal["status"] == "complete":
                        repaired_count += 1
                    elif proposal["status"] == "failed":
                        application_failed_count += 1

                provider_name = str(
                    repair_envelope.get("provider") or provider_name
                )
                provider_model = str(
                    repair_envelope.get("model") or provider_model
                )
                repair_receipt.update(
                    {
                        "status": (
                            "complete"
                            if not unresolved_count
                            and not application_failed_count
                            else (
                                "failed"
                                if not repaired_count
                                else "partial"
                            )
                        ),
                        "requestId": repair_envelope.get("requestId"),
                        "provider": provider_name,
                        "model": provider_model,
                        "repairedGroupCount": repaired_count,
                        "unresolvedGroupCount": unresolved_count,
                        "applicationFailedGroupCount": application_failed_count,
                    }
                )
            except Exception as error:
                for queued in repair_queue:
                    receipt = queued["receipt"]
                    receipt.update(
                        {
                            "status": "unresolved",
                            "classification": "repair_provider_failed",
                            "repair": {
                                "attempted": True,
                                "outcome": "provider_failed",
                                "initialClassification": receipt[
                                    "classification"
                                ],
                                "initialErrorCode": receipt["errorCode"],
                                "initialError": receipt["error"],
                            },
                        }
                    )
                repair_receipt.update(
                    {
                        "status": "failed",
                        "errorCode": str(
                            getattr(error, "code", None)
                            or "evidence_repair_provider_failed"
                        ),
                        "error": str(error)[:4_000]
                        or error.__class__.__name__,
                        "repairedGroupCount": 0,
                        "unresolvedGroupCount": len(repair_queue),
                        "applicationFailedGroupCount": 0,
                    }
                )
            self._checkpoint_batched_report(
                report_id,
                batch_receipts=phase_receipts,
                change_set_ids=change_set_ids,
                outcomes=outcomes,
                reflections=reflections,
                summaries=summaries,
                followup=followup,
                provider=provider_name,
                model=provider_model,
            )

        failed_batches = [
            receipt
            for receipt in phase_receipts
            if receipt["status"] == "failed"
        ]
        unresolved_batches = [
            receipt
            for receipt in phase_receipts
            if receipt["status"] == "unresolved"
        ]
        partial_batches = [
            receipt
            for receipt in phase_receipts
            if receipt["status"] == "partial"
        ]
        if linkage_failed:
            status = "error"
        elif failed_batches or unresolved_batches or partial_batches:
            status = "partial"
        else:
            status = "complete"
        reflection = self._bounded("\n\n".join(reflections), 20_000)
        summary = self._bounded("; ".join(summaries), 2_000)
        error_parts = []
        if unresolved_batches:
            error_parts.append(
                f"{len(unresolved_batches)} evidence group(s) remained unresolved"
            )
        if failed_batches:
            error_parts.append(
                f"{len(failed_batches)} provider/application phase(s) failed"
            )
        if partial_batches:
            error_parts.append(
                f"{len(partial_batches)} phase(s) had mixed outcomes"
            )
        error_summary = "; ".join(error_parts) + "." if error_parts else None
        digest = self._batched_digest(
            summary=summary,
            batch_receipts=phase_receipts,
            change_set_ids=change_set_ids,
            outcomes=outcomes,
            followup=followup,
        )
        completed_at = utc_now()
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE meditation_reports
                SET status = ?, reflection = ?, change_digest_json = ?,
                    provider = ?, model = ?, error = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    reflection,
                    canonical_json(digest),
                    provider_name,
                    provider_model,
                    error_summary,
                    completed_at,
                    report_id,
                ),
            )
            self._event(
                connection,
                "report_completed" if status != "error" else "report_failed",
                report_id=report_id,
                metadata={
                    "status": status,
                    "changeSetIds": change_set_ids,
                    "batchCount": len(phase_receipts),
                    "failedBatchCount": len(failed_batches),
                },
            )
        return {
            "outcome": "failed" if status == "error" else status,
            "reason": (
                "all_meditation_batches_failed"
                if status == "error"
                else (
                    "meditation_groups_incomplete"
                    if status == "partial"
                    else None
                )
            ),
            "reportId": report_id,
            "reflection": reflection,
            "summary": summary,
            "changeSetIds": change_set_ids,
            "changes": outcomes,
            "followup": followup,
            "batches": phase_receipts,
            "batchCount": len(phase_receipts),
            "completedBatchCount": (
                len(phase_receipts)
                - len(failed_batches)
                - len(unresolved_batches)
            ),
            "failedBatchCount": len(failed_batches),
            "unresolvedBatchCount": len(unresolved_batches),
            "partialBatchCount": len(partial_batches),
            "error": error_summary,
        }

    def _extraction_snapshots(
        self,
        snapshot: dict[str, Any],
    ) -> list[dict[str, Any]]:
        memories = [
            dict(memory)
            for memory in snapshot.get("memories") or []
            if isinstance(memory, Mapping)
        ]
        batches = [
            memories[offset : offset + self.MAX_MEMORIES_PER_BATCH]
            for offset in range(0, len(memories), self.MAX_MEMORIES_PER_BATCH)
        ] or [[]]
        batch_count = len(batches)
        snapshots: list[dict[str, Any]] = []
        for batch_index, batch_memories in enumerate(batches, start=1):
            selection = dict(snapshot.get("selection") or {})
            selection.update(
                {
                    "batch": batch_index,
                    "batchCount": batch_count,
                    "batchMemoryCount": len(batch_memories),
                    "completeAnalysisCoverageRequired": True,
                }
            )
            snapshots.append(
                {
                    **snapshot,
                    "phase": "claim_extraction",
                    "selection": selection,
                    "memories": batch_memories,
                    "graphCandidates": [],
                    "reflectionNotes": [],
                }
            )
        return snapshots

    @staticmethod
    def _extraction_prompt(batch_index: int, batch_count: int) -> str:
        return (
            "MAYA_MEDITATION_CLAIM_EXTRACTION\n"
            f"This is extraction batch {batch_index} of {batch_count}. This "
            "phase is deliberately independent of known graph links. Analyze "
            "every supplied memory and return exactly one memoryAnalyses entry "
            "for every supplied currentVersionId. Do not propose changes, link "
            "memories, decide dispositions, or assume that another memory is "
            "unrelated merely because it is absent from this batch. Decompose "
            "compound prose into independently useful retained claims: facts "
            "such as home location and occupation, roles, events, current "
            "states, preferences, beliefs, advice, commitments, relationships, "
            "and time bounds should be separate when they could be retrieved, "
            "updated, contradicted, or expire independently. An atomic memory "
            "still needs at least one claim. Supporting explanation, qualifiers, "
            "and details of one coherent event do not by themselves make a memory "
            "compound; use compound only when at least two retained claims have "
            "independent retrieval or lifecycle value. Copy supporting sourceRefs exactly "
            "from the supplied memory; never invent a source or claim. Keep "
            "statements concise but preserve qualifying context and uncertainty. "
            "This is structured maintenance analysis, not ordinary conversation "
            "and not a request for hidden chain-of-thought."
        )

    @staticmethod
    def _validated_memory_analyses(
        snapshot: dict[str, Any],
        raw_analyses: Any,
    ) -> list[dict[str, Any]]:
        expected = {
            str(memory["currentVersionId"]): memory
            for memory in snapshot.get("memories") or []
            if isinstance(memory, Mapping) and memory.get("currentVersionId")
        }
        if not isinstance(raw_analyses, list):
            raise ValueError(
                "Meditation extraction must return memoryAnalyses[]."
            )
        allowed_claim_types = {
            "fact",
            "event",
            "state",
            "preference",
            "belief",
            "advice",
            "commitment",
            "relationship",
            "self_observation",
            "other",
        }
        normalized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in raw_analyses:
            if not isinstance(raw, Mapping):
                raise ValueError(
                    "Meditation memory analyses must be JSON objects."
                )
            version_id = str(raw.get("memoryVersionId") or "").strip()
            memory_id = str(raw.get("memoryId") or "").strip()
            atomicity = str(raw.get("atomicity") or "").strip().lower()
            rationale = str(raw.get("rationale") or "").strip()
            if version_id not in expected:
                raise ValueError(
                    "Meditation extraction returned an unknown memoryVersionId."
                )
            expected_memory = expected[version_id]
            if memory_id != str(expected_memory.get("id") or ""):
                raise ValueError(
                    "Meditation extraction mismatched memoryId and version."
                )
            if version_id in seen:
                raise ValueError(
                    "Meditation extraction returned duplicate memory analyses."
                )
            if atomicity not in {"atomic", "compound"}:
                raise ValueError(
                    "Meditation extraction returned invalid atomicity."
                )
            if len(rationale) < 3:
                raise ValueError(
                    "Meditation extraction rationale is required."
                )
            raw_claims = raw.get("claims")
            if not isinstance(raw_claims, list) or not raw_claims:
                raise ValueError(
                    "Meditation extraction must return at least one claim."
                )
            allowed_refs = {
                str(ref)
                for ref in expected_memory.get("sourceRefs") or []
                if str(ref).strip()
            }
            allowed_refs.add(f"memory-version:{version_id}")
            claims: list[dict[str, Any]] = []
            for claim_ordinal, raw_claim in enumerate(raw_claims[:20], start=1):
                if not isinstance(raw_claim, Mapping):
                    raise ValueError(
                        "Meditation extraction claims must be JSON objects."
                    )
                statement = str(raw_claim.get("statement") or "").strip()
                claim_type = str(
                    raw_claim.get("claimType") or "other"
                ).strip().lower()
                source_refs = [
                    str(ref).strip()
                    for ref in raw_claim.get("sourceRefs") or []
                    if str(ref).strip()
                ]
                if not statement:
                    raise ValueError(
                        "Meditation extraction claim statement is required."
                    )
                if claim_type not in allowed_claim_types:
                    raise ValueError(
                        "Meditation extraction returned invalid claimType."
                    )
                if not source_refs or not set(source_refs).issubset(allowed_refs):
                    raise ValueError(
                        "Meditation extraction claim sourceRefs must be exact "
                        "supplied evidence refs."
                    )
                claims.append(
                    {
                        "claimId": f"{version_id}:claim:{claim_ordinal}",
                        "memoryId": memory_id,
                        "memoryVersionId": version_id,
                        "statement": statement[:4_000],
                        "claimType": claim_type,
                        "subject": str(
                            raw_claim.get("subject") or expected_memory.get("subject")
                            or ""
                        )[:500],
                        "temporalScope": str(
                            raw_claim.get("temporalScope") or "unspecified"
                        )[:1_000],
                        "entities": [
                            str(entity)[:500]
                            for entity in raw_claim.get("entities") or []
                            if str(entity).strip()
                        ][:20],
                        "sourceRefs": list(dict.fromkeys(source_refs)),
                    }
                )
            # Claim count is the authoritative structural signal. Normalizing
            # here prevents a prose label from bypassing atomization or failing
            # an otherwise complete extraction batch.
            atomicity = "atomic" if len(claims) == 1 else "compound"
            seen.add(version_id)
            normalized.append(
                {
                    "memoryId": memory_id,
                    "memoryVersionId": version_id,
                    "kind": str(expected_memory.get("kind") or ""),
                    "atomicity": atomicity,
                    "rationale": rationale[:4_000],
                    "claims": claims,
                }
            )
        missing = sorted(set(expected).difference(seen))
        if missing:
            raise ValueError(
                "Meditation extraction omitted analyses for "
                f"{len(missing)} supplied memories."
            )
        return normalized

    @staticmethod
    def _linkage_snapshot(
        snapshot: dict[str, Any],
        analyses: list[dict[str, Any]],
    ) -> dict[str, Any]:
        analyzed_versions = {
            str(analysis["memoryVersionId"]) for analysis in analyses
        }
        analyses_by_version = {
            str(analysis["memoryVersionId"]): analysis for analysis in analyses
        }
        corpus_index = []
        for memory in snapshot.get("memories") or []:
            if (
                not isinstance(memory, Mapping)
                or str(memory.get("currentVersionId") or "")
                not in analyzed_versions
            ):
                continue
            corpus_index.append(
                {
                    "memoryId": str(memory.get("id") or ""),
                    "memoryVersionId": str(memory.get("currentVersionId") or ""),
                    "kind": str(memory.get("kind") or ""),
                    "atomicity": str(
                        analyses_by_version[
                            str(memory.get("currentVersionId") or "")
                        ].get("atomicity")
                        or ""
                    ),
                    "subject": str(memory.get("subject") or ""),
                    "importance": str(memory.get("importance") or ""),
                    "reviewState": str(memory.get("reviewState") or ""),
                    "hygieneTread": int(
                        (memory.get("treads") or {}).get("hygiene") or 0
                    ),
                    "contentPreview": str(memory.get("content") or "")[:1_200],
                    "sourceRefs": [
                        str(ref) for ref in memory.get("sourceRefs") or []
                    ],
                }
            )
        return {
            "phase": "global_linkage",
            "selection": {
                **dict(snapshot.get("selection") or {}),
                "analyzedMemoryCount": len(corpus_index),
                "completeDispositionCoverageRequired": True,
            },
            "corpusIndex": corpus_index,
            "claimAnalyses": analyses,
            "graphCandidates": snapshot.get("graphCandidates") or [],
            "identity": snapshot.get("identity") or {},
            "mainPrompt": snapshot.get("mainPrompt") or {},
            "settings": snapshot.get("settings") or {},
            "reflectionNotes": snapshot.get("reflectionNotes") or [],
        }

    @staticmethod
    def _linkage_prompt() -> str:
        return (
            "MAYA_MEDITATION_GLOBAL_LINKAGE\n"
            "You receive the compact corpus index and extracted claims for every "
            "memory whose extraction succeeded. Treat this inventory—not the "
            "existing graph—as the discovery surface. Find relationships even "
            "when no prior entity, edge, alias, or mapping exists. Compare "
            "claims globally for compound memories, overlap, duplication, "
            "contradiction, temporal succession, shared people/places/roles, "
            "graph opportunities, and identity alignment. Return exactly one "
            "memoryDispositions entry for every supplied memoryVersionId. A "
            "non-kept disposition must appear in at least one requiresChange "
            "cluster. Clusters should contain every memory/claim needed for "
            "joint evidence adjudication; overlapping clusters will be combined. "
            "A compound memory may never be marked kept. Select the first "
            f"{MeditationService.MAX_COMPOUND_ACTIONS_PER_RUN} compound memories "
            "in corpus order (or all of them when fewer) for a non-deferred "
            "maintenance disposition, and mark later compound memories deferred. "
            "Deferred means not processed in this run and must not be placed in a "
            "requiresChange cluster. Atomic memories may be kept. "
            "Do not create operations or edit anything in this phase. A kept "
            "disposition means this global pass explicitly found no required "
            "maintenance—not merely that the memory lacked known links. This is "
            "a concise auditable maintenance judgment, not hidden chain-of-thought."
        )

    @staticmethod
    def _validated_global_dispositions(
        expected_version_ids: set[str],
        raw_dispositions: Any,
        *,
        analyses: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(raw_dispositions, list):
            raise ValueError(
                "Global linkage must return memoryDispositions[]."
            )
        allowed = {
            "kept",
            "deferred",
            "revised",
            "split",
            "merged",
            "flagged",
            "soft_deleted",
        }
        normalized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in raw_dispositions:
            if not isinstance(raw, Mapping):
                raise ValueError(
                    "Global memory dispositions must be JSON objects."
                )
            version_id = str(raw.get("memoryVersionId") or "").strip()
            disposition = str(raw.get("disposition") or "").strip().lower()
            rationale = str(raw.get("rationale") or "").strip()
            if version_id not in expected_version_ids:
                raise ValueError(
                    "Global linkage returned an unknown memoryVersionId."
                )
            if version_id in seen:
                raise ValueError(
                    "Global linkage returned duplicate memory dispositions."
                )
            if disposition not in allowed or len(rationale) < 3:
                raise ValueError(
                    "Global linkage returned an invalid disposition."
                )
            seen.add(version_id)
            normalized.append(
                {
                    "memoryVersionId": version_id,
                    "disposition": disposition,
                    "rationale": rationale[:4_000],
                }
            )
        missing = sorted(expected_version_ids.difference(seen))
        if missing:
            raise ValueError(
                "Global linkage omitted dispositions for "
                f"{len(missing)} analyzed memories."
            )
        if analyses is not None:
            dispositions_by_version = {
                str(item["memoryVersionId"]): str(item["disposition"])
                for item in normalized
            }
            compound_versions = [
                str(analysis["memoryVersionId"])
                for analysis in analyses
                if str(analysis.get("atomicity") or "") == "compound"
            ]
            required_now = set(
                compound_versions[
                    : MeditationService.MAX_COMPOUND_ACTIONS_PER_RUN
                ]
            )
            deferred_until_later = set(compound_versions).difference(required_now)
            incorrectly_kept = [
                version_id
                for version_id in compound_versions
                if dispositions_by_version.get(version_id) == "kept"
            ]
            incorrectly_deferred = [
                version_id
                for version_id in required_now
                if dispositions_by_version.get(version_id) == "deferred"
            ]
            prematurely_actioned = [
                version_id
                for version_id in deferred_until_later
                if dispositions_by_version.get(version_id) != "deferred"
            ]
            if incorrectly_kept:
                raise ValueError(
                    "Global linkage marked compound memories kept instead of "
                    "atomizing or deferring them."
                )
            if incorrectly_deferred or prematurely_actioned:
                raise ValueError(
                    "Global linkage did not follow the deterministic compound "
                    "memory action window."
                )
        return normalized

    @staticmethod
    def _validated_linkage_clusters(
        raw_clusters: Any,
        analyses: list[dict[str, Any]],
        dispositions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw_clusters, list):
            raise ValueError("Global linkage must return clusters[].")
        allowed_versions = {
            str(analysis["memoryVersionId"]) for analysis in analyses
        }
        allowed_claims = {
            str(claim["claimId"])
            for analysis in analyses
            for claim in analysis.get("claims") or []
            if isinstance(claim, Mapping) and claim.get("claimId")
        }
        allowed_purposes = {
            "split",
            "merge",
            "deduplicate",
            "contradiction",
            "temporal_update",
            "graph_link",
            "identity_alignment",
            "other",
        }
        normalized: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        covered_action_versions: set[str] = set()
        for ordinal, raw in enumerate(raw_clusters[:160], start=1):
            if not isinstance(raw, Mapping):
                raise ValueError("Global linkage clusters must be objects.")
            version_ids = list(
                dict.fromkeys(
                    str(value).strip()
                    for value in raw.get("memoryVersionIds") or []
                    if str(value).strip()
                )
            )
            claim_ids = list(
                dict.fromkeys(
                    str(value).strip()
                    for value in raw.get("claimIds") or []
                    if str(value).strip()
                )
            )
            if (
                not version_ids
                or not set(version_ids).issubset(allowed_versions)
                or not set(claim_ids).issubset(allowed_claims)
            ):
                raise ValueError(
                    "Global linkage cluster cited unknown or no memories/claims."
                )
            cluster_id = str(
                raw.get("clusterId") or f"cluster-{ordinal}"
            ).strip()
            if cluster_id in seen_ids:
                cluster_id = f"{cluster_id}-{ordinal}"
            seen_ids.add(cluster_id)
            purpose = str(raw.get("purpose") or "other").strip().lower()
            if purpose not in allowed_purposes:
                purpose = "other"
            rationale = str(raw.get("rationale") or "").strip()
            if len(rationale) < 3:
                raise ValueError("Global linkage cluster rationale is required.")
            requires_change = bool(raw.get("requiresChange"))
            if requires_change:
                covered_action_versions.update(version_ids)
            normalized.append(
                {
                    "clusterId": cluster_id,
                    "purpose": purpose,
                    "memoryVersionIds": version_ids,
                    "claimIds": claim_ids,
                    "requiresChange": requires_change,
                    "rationale": rationale[:4_000],
                }
            )
        required_versions = {
            str(item["memoryVersionId"])
            for item in dispositions
            if item.get("disposition") not in {"kept", "deferred"}
        }
        missing = required_versions.difference(covered_action_versions)
        if missing:
            raise ValueError(
                "Global linkage left non-kept dispositions outside a "
                "requiresChange cluster."
            )
        return normalized

    @staticmethod
    def _merge_overlapping_clusters(
        clusters: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for cluster in clusters:
            if not cluster.get("requiresChange"):
                continue
            version_ids = set(cluster.get("memoryVersionIds") or [])
            claim_ids = set(cluster.get("claimIds") or [])
            touching = [
                group
                for group in groups
                if version_ids.intersection(group["memoryVersionIds"])
            ]
            if not touching:
                groups.append(
                    {
                        "memoryVersionIds": version_ids,
                        "claimIds": claim_ids,
                        "clusters": [cluster],
                    }
                )
                continue
            primary = touching[0]
            primary["memoryVersionIds"].update(version_ids)
            primary["claimIds"].update(claim_ids)
            primary["clusters"].append(cluster)
            for other in touching[1:]:
                primary["memoryVersionIds"].update(other["memoryVersionIds"])
                primary["claimIds"].update(other["claimIds"])
                primary["clusters"].extend(other["clusters"])
                groups.remove(other)
        return [
            {
                "memoryVersionIds": sorted(group["memoryVersionIds"]),
                "claimIds": sorted(group["claimIds"]),
                "clusters": group["clusters"],
            }
            for group in groups
        ]

    @staticmethod
    def _evidence_prompt(group_index: int, group_count: int) -> str:
        return (
            "MAYA_MEDITATION_EVIDENCE_ADJUDICATION\n"
            f"This is discovered evidence group {group_index} of {group_count}. "
            "The global linkage pass grouped these memories after comparing the "
            "complete extracted corpus, including memories without prior graph "
            "links. Now inspect the supplied full memory evidence and return "
            "exactly one focalDispositions entry per currentVersionId plus any "
            "governed changes and exactly one claimCoverage entry for every "
            "supplied claimId. Only mutate memories supplied in this evidence "
            "group. Claim coverage is a binding materialization receipt, not a "
            "summary. Every projected memory or split part must carry exactly one "
            "claimId and a unique operationKey matching its claimCoverage entry. "
            "For a compound episodic memory, never use memory_split: use one "
            "memory_update to replace the active episode with a concise coherent "
            "event (covering at most two tightly coupled event claims), then use "
            "one semantic memory_create per independently retrievable remaining "
            "claim. Set sourceMemoryId on each projection. For compound "
            "non-episodic memories, use atomic split parts or retain one claim in "
            "a concise update and project the rest. Put the replacement and all "
            "projections for one source memory in one reversible change set so "
            "human review remains grouped. Use existing_atomic only when the "
            "corpus index identifies the exact active memory already representing "
            "that claim. Preserve "
            "qualifiers, uncertainty, consent, provenance, and complete exact "
            "sourceRefs. Routine reversible edits may use apply; material "
            "reversible edits use apply_and_flag. Identity, main prompt, settings, "
            "source correction, destructive, or ambiguous changes use hold. "
            "Never permanently purge or rewrite a transcript, invent identity "
            "content, grant consent, or turn implementation convenience into "
            "speech policy. This is auditable maintenance, not hidden chain-of-thought."
        )

    @staticmethod
    def _repair_prompt(group_count: int) -> str:
        return (
            "MAYA_MEDITATION_EVIDENCE_REPAIR\n"
            f"The initial evidence-adjudication pass produced {group_count} "
            "proposal(s) that could not pass Maya's local contract. This is one "
            "final aggregate correction sweep, not a new corpus analysis. Return "
            "exactly one repairs entry for every supplied repairGroups[].group. "
            "Each entry must repeat the exact group number and contain a complete "
            "replacement proposal under proposal: focalDispositions, claimCoverage, "
            "changes, reflection, summary, and followup. Correct the supplied "
            "validation error; do not merely explain it. Keep every proposal "
            "strictly inside its own evidence.memories IDs and exact versions. "
            "Use only the operation fields and shapes in the supplied schema. "
            "memory_update puts mutable content fields inside payload.changes and "
            "never puts reviewState or consent/governance fields there. "
            "memory_split requires payload.parts with at least two complete atomic "
            "memory objects; outputs, labels, and fragment are not substitutes. "
            "memory_merge requires payload.sourceMemories[] with exact memoryId and "
            "expectedVersionId plus payload.changes.content for the survivor. "
            "Compound episodic memories must use one concise memory_update plus "
            "semantic memory_create projections, never memory_split. Preserve exact "
            "sourceRefs, qualifiers, uncertainty, consent, and provenance. Do not "
            "combine groups or target a memory from another group. Return auditable "
            "maintenance JSON, not hidden chain-of-thought."
        )

    def _execute_evidence_proposal(
        self,
        *,
        report_id: str,
        background_run_id: str | None,
        group_index: int,
        evidence_snapshot: dict[str, Any],
        group_memories: list[dict[str, Any]],
        data: dict[str, Any],
        ordinal_offset: int,
    ) -> dict[str, Any]:
        dispositions = self._validated_focal_dispositions(
            evidence_snapshot,
            data.get("focalDispositions"),
        )
        changes = (
            data.get("changes") if isinstance(data.get("changes"), list) else []
        )
        self._validate_group_changes(
            changes,
            {str(memory["id"]) for memory in group_memories},
            snapshot=evidence_snapshot,
            claim_coverage=data.get("claimCoverage"),
        )
        group_change_set_ids = self._persist_changes(
            report_id,
            changes,
            background_run_id=background_run_id,
            ordinal_offset=ordinal_offset,
        )
        group_outcomes = [
            self._advance_change_set(change_set_id)
            for change_set_id in group_change_set_ids
        ]
        failed_outcomes = [
            item
            for item in group_outcomes
            if item.get("status") in {"failed", "stale"}
        ]
        successful_outcomes = [
            item
            for item in group_outcomes
            if item.get("status") not in {"failed", "stale"}
        ]
        if failed_outcomes and successful_outcomes:
            status = "partial"
            classification = "mixed_application_outcome"
        elif failed_outcomes:
            status = "failed"
            classification = "application_failed"
        else:
            status = "complete"
            classification = "accepted"
            self._record_version_treads(
                report_id,
                dispositions,
                operation_id=f"{report_id}:evidence:{group_index}",
            )
        return {
            "status": status,
            "classification": classification,
            "dispositions": dispositions,
            "changeSetIds": group_change_set_ids,
            "outcomes": group_outcomes,
            "reflection": self._bounded(data.get("reflection"), 20_000),
            "summary": self._bounded(data.get("summary"), 2_000),
            "claimCoverage": data.get("claimCoverage") or [],
        }

    @staticmethod
    def _validate_group_changes(
        changes: list[Any],
        allowed_memory_ids: set[str],
        *,
        snapshot: dict[str, Any],
        claim_coverage: Any,
    ) -> None:
        memories_by_id = {
            str(memory["id"]): memory
            for memory in snapshot.get("memories") or []
            if isinstance(memory, Mapping) and memory.get("id")
        }
        analyses_by_memory: dict[str, dict[str, Any]] = {}
        claims_by_id: dict[str, dict[str, Any]] = {}
        for analysis in snapshot.get("claimAnalyses") or []:
            if not isinstance(analysis, Mapping):
                continue
            memory_id = str(analysis.get("memoryId") or "")
            normalized_analysis = dict(analysis)
            analyses_by_memory[memory_id] = normalized_analysis
            for claim in analysis.get("claims") or []:
                if not isinstance(claim, Mapping) or not claim.get("claimId"):
                    continue
                claims_by_id[str(claim["claimId"])] = {
                    **dict(claim),
                    "sourceMemoryId": memory_id,
                    "sourceVersionId": str(
                        analysis.get("memoryVersionId") or ""
                    ),
                }
        if not claims_by_id:
            raise ValueError(
                "Evidence adjudication requires extracted claim evidence."
            )
        known_memory_ids = {
            str(memory.get("memoryId") or "")
            for memory in snapshot.get("corpusIndex") or []
            if isinstance(memory, Mapping) and memory.get("memoryId")
        }
        known_memory_ids.update(memories_by_id)
        corpus_atomicity = {
            str(memory.get("memoryId") or ""): str(
                memory.get("atomicity") or ""
            )
            for memory in snapshot.get("corpusIndex") or []
            if isinstance(memory, Mapping) and memory.get("memoryId")
        }
        corpus_atomicity.update(
            {
                memory_id: str(analysis.get("atomicity") or "")
                for memory_id, analysis in analyses_by_memory.items()
            }
        )

        operation_keys: dict[str, tuple[str, str]] = {}
        update_claims: dict[str, set[str]] = {}
        split_claims: dict[str, set[str]] = {}
        split_targets: set[str] = set()
        projection_claims: dict[str, str] = {}

        def exact_claim_ids(
            raw: Any,
            *,
            label: str,
            exactly_one: bool = False,
        ) -> list[str]:
            values = (
                list(dict.fromkeys(str(value).strip() for value in raw))
                if isinstance(raw, list)
                else []
            )
            if not values or any(value not in claims_by_id for value in values):
                raise ValueError(
                    f"{label} requires exact supplied claimIds."
                )
            if exactly_one and len(values) != 1:
                raise ValueError(f"{label} must represent exactly one claim.")
            return values

        def register_key(
            key: Any,
            *,
            representation: str,
            claim_id: str,
        ) -> str:
            normalized = str(key or "").strip()
            if not normalized:
                raise ValueError(
                    f"{representation} requires a stable operationKey."
                )
            if normalized in operation_keys:
                raise ValueError(
                    "Evidence adjudication returned duplicate operationKey values."
                )
            operation_keys[normalized] = (representation, claim_id)
            return normalized

        for raw_change in changes:
            if not isinstance(raw_change, Mapping):
                continue
            for operation in raw_change.get("operations") or []:
                if not isinstance(operation, Mapping):
                    continue
                operation_type = str(operation.get("type") or "")
                if not operation_type.startswith("memory_"):
                    continue
                target_id = str(operation.get("targetId") or "").strip()
                if operation_type != "memory_create" and (
                    not target_id or target_id not in allowed_memory_ids
                ):
                    raise ValueError(
                        "Evidence adjudication targeted a memory outside its "
                        "discovered group."
                    )
                payload = operation.get("payload")
                if not isinstance(payload, dict):
                    if operation_type.startswith("memory_"):
                        raise ValueError(
                            f"{operation_type} requires an object payload."
                        )
                    continue
                if operation_type == "memory_update":
                    claim_ids = exact_claim_ids(
                        payload.get("claimIds"),
                        label="Memory replacement",
                    )
                    if any(
                        claims_by_id[claim_id]["sourceMemoryId"] != target_id
                        for claim_id in claim_ids
                    ):
                        raise ValueError(
                            "Memory replacement cited a claim from another source."
                        )
                    update_claims.setdefault(target_id, set()).update(claim_ids)
                    if not isinstance(payload.get("changes"), Mapping) or not str(
                        payload["changes"].get("content") or ""
                    ).strip():
                        raise ValueError(
                            "Atomization memory_update requires replacement content."
                        )
                    unknown_changes = set(payload["changes"]).difference(
                        MEMORY_MUTABLE_FIELDS
                    )
                    if unknown_changes:
                        raise ValueError(
                            "Atomization memory_update put governance or unsupported "
                            "fields inside payload.changes: "
                            + ", ".join(sorted(unknown_changes))
                        )
                    payload.setdefault(
                        "sourceRefs",
                        [
                            f"memory-version:{memories_by_id[target_id]['currentVersionId']}"
                        ],
                    )
                elif operation_type == "memory_create":
                    source_memory_id = str(
                        payload.get("sourceMemoryId") or ""
                    ).strip()
                    if source_memory_id:
                        if source_memory_id not in allowed_memory_ids:
                            raise ValueError(
                                "Projected memory cited a source outside its "
                                "evidence group."
                            )
                        claim_ids = exact_claim_ids(
                            payload.get("claimIds"),
                            label="Projected memory",
                            exactly_one=True,
                        )
                        claim_id = claim_ids[0]
                        claim = claims_by_id[claim_id]
                        if claim["sourceMemoryId"] != source_memory_id:
                            raise ValueError(
                                "Projected memory claim does not belong to its "
                                "source memory."
                            )
                        operation_key = register_key(
                            payload.get("operationKey"),
                            representation="projected_atomic",
                            claim_id=claim_id,
                        )
                        projection_claims[operation_key] = claim_id
                        source_memory = memories_by_id[source_memory_id]
                        payload["kind"] = "semantic"
                        payload.setdefault("subject", claim.get("subject") or "user")
                        if not str(payload.get("content") or "").strip():
                            raise ValueError(
                                "Projected atomic memory requires content."
                            )
                        payload.setdefault(
                            "importance", source_memory.get("importance") or "normal"
                        )
                        payload.setdefault(
                            "confidence", source_memory.get("confidence", 0.5)
                        )
                        payload.setdefault(
                            "confidenceBasis",
                            source_memory.get("confidenceBasis")
                            or "deepseek_meditation_atomization",
                        )
                        payload.setdefault(
                            "consentScopes",
                            list(source_memory.get("consentScopes") or []),
                        )
                        payload.setdefault(
                            "sensitivity",
                            source_memory.get("sensitivity") or "normal",
                        )
                        payload.setdefault(
                            "sourceRefs",
                            list(
                                dict.fromkeys(
                                    [
                                        *claim.get("sourceRefs", []),
                                        (
                                            "memory-version:"
                                            f"{claim['sourceVersionId']}"
                                        ),
                                    ]
                                )
                            ),
                        )
                        claim_metadata = (
                            dict(payload["claimMetadata"])
                            if isinstance(payload.get("claimMetadata"), Mapping)
                            else {}
                        )
                        claim_metadata["atomization"] = {
                            "representation": "projected_atomic",
                            "sourceMemoryId": source_memory_id,
                            "sourceMemoryVersionId": claim["sourceVersionId"],
                            "claimIds": [claim_id],
                            "operationKey": operation_key,
                            "claimType": claim.get("claimType"),
                            "temporalScope": claim.get("temporalScope"),
                        }
                        payload["claimMetadata"] = claim_metadata
                elif operation_type == "memory_split":
                    if memories_by_id[target_id].get("kind") == "episodic":
                        raise ValueError(
                            "Compound episodic memories require a concise "
                            "replacement plus projections, not destructive splitting."
                        )
                    parts = payload.get("parts")
                    if not isinstance(parts, list) and isinstance(
                        payload.get("children"), list
                    ):
                        parts = payload.pop("children")
                        payload["parts"] = parts
                    if not isinstance(parts, list) or len(parts) < 2:
                        raise ValueError(
                            "Memory split requires at least two atomic parts."
                        )
                    target_claims: set[str] = set()
                    for part in parts:
                        if not isinstance(part, dict):
                            raise ValueError(
                                "Memory split parts must be JSON objects."
                            )
                        if not str(part.get("content") or "").strip():
                            raise ValueError(
                                "Memory split parts require non-empty content."
                            )
                        claim_ids = exact_claim_ids(
                            part.get("claimIds"),
                            label="Memory split part",
                            exactly_one=True,
                        )
                        claim_id = claim_ids[0]
                        if claims_by_id[claim_id]["sourceMemoryId"] != target_id:
                            raise ValueError(
                                "Memory split part cited a claim from another source."
                            )
                        operation_key = register_key(
                            part.get("operationKey"),
                            representation="split_atomic",
                            claim_id=claim_id,
                        )
                        target_claims.add(claim_id)
                        claim_metadata = (
                            dict(part["claimMetadata"])
                            if isinstance(part.get("claimMetadata"), Mapping)
                            else {}
                        )
                        claim_metadata["atomization"] = {
                            "representation": "split_atomic",
                            "sourceMemoryId": target_id,
                            "sourceMemoryVersionId": claims_by_id[claim_id][
                                "sourceVersionId"
                            ],
                            "claimIds": [claim_id],
                            "operationKey": operation_key,
                            "claimType": claims_by_id[claim_id].get("claimType"),
                            "temporalScope": claims_by_id[claim_id].get(
                                "temporalScope"
                            ),
                        }
                        part["claimMetadata"] = claim_metadata
                    split_targets.add(target_id)
                    split_claims[target_id] = target_claims
                if operation_type == "memory_merge" and isinstance(
                    payload, Mapping
                ):
                    source_memories = payload.get("sourceMemories")
                    if not isinstance(source_memories, list) or not source_memories:
                        raise ValueError(
                            "Memory merge requires non-empty payload.sourceMemories[]."
                        )
                    merge_changes = payload.get("changes")
                    if not isinstance(merge_changes, Mapping) or not str(
                        merge_changes.get("content") or ""
                    ).strip():
                        raise ValueError(
                            "Memory merge requires payload.changes.content."
                        )
                    unknown_changes = set(merge_changes).difference(
                        MEMORY_MUTABLE_FIELDS
                    )
                    if unknown_changes:
                        raise ValueError(
                            "Memory merge put governance or unsupported fields inside "
                            "payload.changes: "
                            + ", ".join(sorted(unknown_changes))
                        )
                    for source in source_memories:
                        if (
                            not isinstance(source, Mapping)
                            or str(source.get("memoryId") or "")
                            not in allowed_memory_ids
                        ):
                            raise ValueError(
                                "Evidence merge cited a memory outside its "
                                "discovered group."
                            )
                        source_memory_id = str(source.get("memoryId") or "")
                        if source_memory_id == target_id:
                            raise ValueError(
                                "Memory merge cannot list its survivor as a source."
                            )
                        if str(source.get("expectedVersionId") or "") != str(
                            memories_by_id[source_memory_id].get("currentVersionId")
                            or ""
                        ):
                            raise ValueError(
                                "Memory merge requires each source's exact supplied "
                                "expectedVersionId."
                            )

        if not isinstance(claim_coverage, list):
            raise ValueError(
                "Evidence adjudication must return claimCoverage[]."
            )
        coverage_by_claim: dict[str, dict[str, Any]] = {}
        allowed_representations = {
            "retained_atomic",
            "retained_in_replacement",
            "projected_atomic",
            "split_atomic",
            "existing_atomic",
        }
        for raw in claim_coverage:
            if not isinstance(raw, Mapping):
                raise ValueError("claimCoverage entries must be JSON objects.")
            claim_id = str(raw.get("claimId") or "").strip()
            representation = str(raw.get("representation") or "").strip()
            target_memory_id = str(raw.get("targetMemoryId") or "").strip()
            operation_key = str(raw.get("operationKey") or "").strip()
            rationale = str(raw.get("rationale") or "").strip()
            if claim_id not in claims_by_id or claim_id in coverage_by_claim:
                raise ValueError(
                    "claimCoverage cited an unknown or duplicate claimId."
                )
            if representation not in allowed_representations or len(rationale) < 3:
                raise ValueError(
                    "claimCoverage requires a supported representation and rationale."
                )
            claim = claims_by_id[claim_id]
            source_memory_id = str(claim["sourceMemoryId"])
            analysis = analyses_by_memory[source_memory_id]
            if representation == "retained_atomic":
                if (
                    analysis.get("atomicity") != "atomic"
                    or target_memory_id != source_memory_id
                    or operation_key
                ):
                    raise ValueError(
                        "retained_atomic is only valid for an unchanged atomic source."
                    )
            elif representation == "retained_in_replacement":
                if (
                    target_memory_id != source_memory_id
                    or claim_id not in update_claims.get(source_memory_id, set())
                    or operation_key
                ):
                    raise ValueError(
                        "retained_in_replacement must match its source update."
                    )
            elif representation in {"projected_atomic", "split_atomic"}:
                expected = operation_keys.get(operation_key)
                if expected != (representation, claim_id) or target_memory_id:
                    raise ValueError(
                        f"{representation} must match one exact operationKey."
                    )
            elif (
                target_memory_id not in known_memory_ids
                or target_memory_id == source_memory_id
                or corpus_atomicity.get(target_memory_id) != "atomic"
                or operation_key
            ):
                raise ValueError(
                    "existing_atomic requires another exact corpus memory."
                )
            coverage_by_claim[claim_id] = dict(raw)

        missing_claims = set(claims_by_id).difference(coverage_by_claim)
        if missing_claims:
            raise ValueError(
                "Evidence adjudication omitted claim coverage for "
                f"{len(missing_claims)} supplied claims."
            )
        covered_operation_keys = {
            str(item.get("operationKey") or "").strip()
            for item in coverage_by_claim.values()
            if str(item.get("operationKey") or "").strip()
        }
        if covered_operation_keys != set(operation_keys):
            raise ValueError(
                "Every atomic projection or split part must have exactly one "
                "matching claimCoverage entry."
            )

        for memory_id, analysis in analyses_by_memory.items():
            if analysis.get("atomicity") != "compound":
                continue
            source_claim_ids = {
                str(claim["claimId"])
                for claim in analysis.get("claims") or []
                if isinstance(claim, Mapping) and claim.get("claimId")
            }
            representations = {
                claim_id: str(coverage_by_claim[claim_id]["representation"])
                for claim_id in source_claim_ids
            }
            retained_count = sum(
                value == "retained_in_replacement"
                for value in representations.values()
            )
            source_kind = str(memories_by_id[memory_id].get("kind") or "")
            if source_kind == "episodic":
                if memory_id in split_targets:
                    raise ValueError(
                        "Episodic atomization cannot soft-delete the source episode."
                    )
                if not update_claims.get(memory_id):
                    raise ValueError(
                        "Compound episodic memory requires a concise replacement."
                    )
                if retained_count > 2:
                    raise ValueError(
                        "Concise episodic replacement may cover at most two "
                        "tightly coupled event claims."
                    )
            elif memory_id not in split_targets:
                if retained_count > 1:
                    raise ValueError(
                        "A non-episodic replacement may retain only one atomic claim."
                    )
                if not update_claims.get(memory_id) and not all(
                    value == "existing_atomic"
                    for value in representations.values()
                ):
                    raise ValueError(
                        "Compound non-episodic memory requires an atomic split or "
                        "one-claim replacement plus projections."
                    )
            if any(
                value == "retained_atomic" for value in representations.values()
            ):
                raise ValueError(
                    "Compound memory claims cannot be marked retained_atomic."
                )

    @staticmethod
    def _validated_focal_dispositions(
        snapshot: dict[str, Any],
        raw_dispositions: Any,
    ) -> list[dict[str, Any]]:
        expected = {
            str(memory["currentVersionId"])
            for memory in snapshot.get("memories") or []
            if isinstance(memory, Mapping) and memory.get("currentVersionId")
        }
        return MeditationService._validated_global_dispositions(
            expected,
            raw_dispositions,
        )

    def _checkpoint_batched_report(
        self,
        report_id: str,
        *,
        batch_receipts: list[dict[str, Any]],
        change_set_ids: list[str],
        outcomes: list[dict[str, Any]],
        reflections: list[str],
        summaries: list[str],
        followup: dict[str, Any] | None,
        provider: str,
        model: str,
    ) -> None:
        reflection = self._bounded("\n\n".join(reflections), 20_000)
        summary = self._bounded("; ".join(summaries), 2_000)
        digest = self._batched_digest(
            summary=summary,
            batch_receipts=batch_receipts,
            change_set_ids=change_set_ids,
            outcomes=outcomes,
            followup=followup,
        )
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE meditation_reports
                SET status = 'applying', reflection = ?,
                    change_digest_json = ?, provider = ?, model = ?,
                    error = NULL
                WHERE id = ?
                """,
                (
                    reflection,
                    canonical_json(digest),
                    provider,
                    model,
                    report_id,
                ),
            )
            self._event(
                connection,
                "report_batch_completed",
                report_id=report_id,
                metadata={
                    "batch": len(batch_receipts),
                    "status": batch_receipts[-1]["status"],
                    "memoryCount": batch_receipts[-1]["memoryCount"],
                },
            )

    @staticmethod
    def _batched_digest(
        *,
        summary: str,
        batch_receipts: list[dict[str, Any]],
        change_set_ids: list[str],
        outcomes: list[dict[str, Any]],
        followup: dict[str, Any] | None,
    ) -> dict[str, Any]:
        failed_batch_count = sum(
            1 for batch in batch_receipts if batch["status"] == "failed"
        )
        unresolved_batch_count = sum(
            1 for batch in batch_receipts if batch["status"] == "unresolved"
        )
        partial_batch_count = sum(
            1 for batch in batch_receipts if batch["status"] == "partial"
        )
        completed_batch_count = (
            len(batch_receipts)
            - failed_batch_count
            - unresolved_batch_count
        )
        processed_memory_count = sum(
            int(batch.get("memoryCount") or 0)
            for batch in batch_receipts
            if batch["status"] not in {"failed", "unresolved", "repair_pending"}
        )
        return {
            "summary": summary,
            "batchCount": len(batch_receipts),
            "completedBatchCount": completed_batch_count,
            "failedBatchCount": failed_batch_count,
            "unresolvedBatchCount": unresolved_batch_count,
            "partialBatchCount": partial_batch_count,
            "processedMemoryCount": processed_memory_count,
            "batches": batch_receipts,
            "changeSetIds": change_set_ids,
            "outcomes": outcomes,
            "followupId": followup.get("id") if followup else None,
        }

    def apply_graph_reviews(
        self,
        *,
        background_run_id: str,
        decisions: list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Apply a DeepSeek graph adjudication through the reversible ledger."""

        kind_order = {"entity": 0, "alias": 1, "edge": 2}
        operation_types = {
            "entity": "graph_entity_review",
            "alias": "graph_alias_review",
            "edge": "graph_edge_review",
        }
        normalized: list[dict[str, Any]] = []
        for decision in decisions:
            kind = str(decision.get("candidateKind") or "").strip().lower()
            candidate_id = str(decision.get("candidateId") or "").strip()
            version_id = str(decision.get("candidateVersionId") or "").strip()
            review_state = str(decision.get("reviewState") or "").strip().lower()
            rationale = str(decision.get("rationale") or "").strip()
            if kind not in kind_order:
                raise ValueError(f"Unsupported graph candidate kind: {kind}")
            if not candidate_id or not version_id:
                raise ValueError("Graph review requires exact candidate and version IDs.")
            if review_state not in {"accepted", "disputed", "rejected"}:
                raise ValueError(
                    "Graph review must be accepted, disputed, or rejected."
                )
            if len(rationale) < 3:
                raise ValueError("Graph review rationale must be at least 3 characters.")
            evidence_refs = [
                str(value)
                for value in decision.get("evidenceRefs") or []
                if str(value).strip()
            ]
            candidate = (
                dict(decision["candidate"])
                if isinstance(decision.get("candidate"), Mapping)
                else {}
            )
            dependencies: list[str] = []
            if kind == "alias" and candidate.get("entityNodeId"):
                dependencies.append(str(candidate["entityNodeId"]))
            elif kind == "edge":
                dependencies.extend(
                    str(candidate[key])
                    for key in ("sourceId", "targetId")
                    if candidate.get(key)
                )
            normalized.append(
                {
                    "candidateKind": kind,
                    "candidateId": candidate_id,
                    "candidateVersionId": version_id,
                    "reviewState": review_state,
                    "rationale": rationale,
                    "evidenceRefs": list(dict.fromkeys(evidence_refs)),
                    "dependencies": list(dict.fromkeys(dependencies)),
                }
            )
        if not normalized:
            return {
                "outcome": "no_op",
                "status": "complete",
                "changeSetId": None,
                "reviews": [],
            }
        normalized.sort(
            key=lambda item: (
                kind_order[str(item["candidateKind"])],
                str(item["candidateId"]),
            )
        )

        report_id = new_id("meditation-report")
        now = utc_now()
        focal_snapshot = {
            "backgroundRunId": background_run_id,
            "source": "deepseek_background_graph_adjudication",
            "graphReviews": normalized,
            "memories": [],
            "reflectionNotes": [],
        }
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO meditation_reports(
                    id, background_run_id, status, focal_snapshot_json,
                    reflection, change_digest_json, provider, model, error,
                    created_at, completed_at
                ) VALUES (?, NULL, 'applying', ?, ?, '{}', 'deepseek', ?,
                          NULL, ?, NULL)
                """,
                (
                    report_id,
                    canonical_json(focal_snapshot),
                    "I reviewed the bounded graph candidates against their "
                    "retained evidence.",
                    str(getattr(self.provider, "model", "")),
                    now,
                ),
            )
            self._event(
                connection,
                "graph_adjudication_started",
                report_id=report_id,
                actor="maya_background",
                metadata={"backgroundRunId": background_run_id},
            )

        operations = [
            {
                "type": operation_types[str(decision["candidateKind"])],
                "targetType": "graph",
                "targetId": decision["candidateId"],
                "expectedVersionId": decision["candidateVersionId"],
                "payload": {
                    "candidateKind": decision["candidateKind"],
                    "reviewState": decision["reviewState"],
                    "rationale": decision["rationale"],
                    "evidenceRefs": decision["evidenceRefs"],
                    "backgroundRunId": background_run_id,
                    "sourceRef": f"background-run:{background_run_id}",
                },
                "dependencies": decision["dependencies"],
                "summary": (
                    f"{decision['candidateKind']} graph review · "
                    f"{decision['candidateId']}"
                ),
            }
            for decision in normalized
        ]
        change_set_ids = self._persist_changes(
            report_id,
            [
                {
                    "disposition": "apply",
                    "urgency": "routine",
                    "rationale": (
                        "DeepSeek adjudicated these exact graph candidate versions "
                        "against retained evidence."
                    ),
                    "dependencyGroup": (
                        f"background-graph-adjudication:{background_run_id}"
                    ),
                    "operations": operations,
                }
            ],
            background_run_id=background_run_id,
        )
        if not change_set_ids:
            self._fail_report(report_id, "No supported graph review operations.")
            return {
                "outcome": "failed",
                "status": "error",
                "reportId": report_id,
                "changeSetId": None,
                "reviews": [],
                "error": "No supported graph review operations.",
            }

        change_set_id = change_set_ids[0]
        outcome = self._advance_change_set(change_set_id)
        applied = str(outcome.get("status") or "") in {
            "applied",
            "applied_flagged",
        }
        reviewed = []
        if applied:
            getters = {
                "entity": self.graph.get_node,
                "alias": self.graph.get_alias,
                "edge": self.graph.get_edge,
            }
            reviewed = [
                {
                    **decision,
                    "review": getters[str(decision["candidateKind"])](
                        str(decision["candidateId"])
                    ),
                }
                for decision in normalized
            ]
        completed_at = utc_now()
        digest = {
            "summary": (
                "Applied reversible graph adjudication."
                if applied
                else "Graph adjudication did not apply."
            ),
            "backgroundRunId": background_run_id,
            "changeSetIds": [change_set_id],
            "outcomes": [outcome],
        }
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE meditation_reports
                SET status = ?, change_digest_json = ?, error = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (
                    "complete" if applied else "error",
                    canonical_json(digest),
                    None if applied else str(outcome.get("error") or "")[:4000],
                    completed_at,
                    report_id,
                ),
            )
            self._event(
                connection,
                (
                    "graph_adjudication_applied"
                    if applied
                    else "graph_adjudication_failed"
                ),
                report_id=report_id,
                change_set_id=change_set_id,
                actor="maya_background",
                metadata={
                    "backgroundRunId": background_run_id,
                    "status": outcome.get("status"),
                },
            )
        return {
            "outcome": "applied" if applied else "failed",
            "status": "complete" if applied else "error",
            "reportId": report_id,
            "changeSetId": change_set_id,
            "reviews": reviewed,
            "error": None if applied else outcome.get("error"),
        }

    def status(self) -> dict[str, Any]:
        intake_status = self.intake.status()
        candidates = self.intake.list_candidates(limit=500)
        candidate_counts: dict[str, int] = {}
        for candidate in candidates:
            state = str(candidate["status"])
            candidate_counts[state] = candidate_counts.get(state, 0) + 1
        counts = intake_status["counts"]
        return {
            "intake": {
                "queued": int(counts.get("queued", 0)),
                "running": int(counts.get("running", 0)),
                "retryPending": int(counts.get("retry_pending", 0)),
                "applied": int(candidate_counts.get("applied", 0))
                + int(candidate_counts.get("applied_flagged", 0)),
                "held": int(candidate_counts.get("held", 0)),
                "superseded": int(candidate_counts.get("stale", 0))
                + int(candidate_counts.get("no_op", 0)),
                "errors": int(counts.get("error", 0)),
            },
            "provider": {
                "provider": "deepseek",
                "model": str(getattr(self.provider, "model", "")) or None,
                "configured": self.configured,
                "status": "ready" if self.configured else "unconfigured",
            },
            "maintenanceProvider": {
                "provider": "deepseek",
                "model": str(getattr(self.provider, "model", "")) or None,
                "configured": self.configured,
                "status": "ready" if self.configured else "unconfigured",
            },
            "reports": self.list_reports(),
            "reviewItems": self.list_review_items(),
            "recentChanges": self.list_recent_changes(),
            "followup": self._queued_followup(),
        }

    def list_reports(self, limit: int = 40) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM meditation_reports
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (max(1, min(200, int(limit))),),
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                change_rows = connection.execute(
                    """
                    SELECT id
                    FROM meditation_change_sets
                    WHERE report_id = ?
                    ORDER BY ordinal
                    """,
                    (row["id"],),
                ).fetchall()
                digest = self._json_object(row["change_digest_json"])
                results.append(
                    {
                        "id": str(row["id"]),
                        "status": str(row["status"]),
                        "reflection": str(row["reflection"]),
                        "summary": str(digest.get("summary") or ""),
                        "changeSetId": (
                            str(change_rows[0]["id"]) if change_rows else None
                        ),
                        "changeSetIds": [
                            str(change["id"]) for change in change_rows
                        ],
                        "changeDigest": digest,
                        "provider": str(row["provider"]),
                        "model": str(row["model"]),
                        "error": row["error"],
                        "createdAt": str(row["created_at"]),
                        "completedAt": row["completed_at"],
                    }
                )
        return results

    def list_review_items(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT review.*, change_set.disposition,
                       operation.operation_type, operation.target_type,
                       operation.target_id, operation.payload_json
                FROM meditation_review_items AS review
                JOIN meditation_change_sets AS change_set
                  ON change_set.id = review.change_set_id
                LEFT JOIN meditation_operations AS operation
                  ON operation.id = review.operation_id
                WHERE review.status IN ('pending', 'reconsider_requested')
                  AND change_set.status NOT IN (
                      'failed', 'stale', 'rejected', 'rolled_back'
                  )
                ORDER BY
                    CASE review.urgency
                        WHEN 'urgent' THEN 0
                        WHEN 'important' THEN 1
                        ELSE 2
                    END,
                    review.created_at,
                    review.id
                LIMIT ?
                """,
                (max(1, min(500, int(limit))),),
            ).fetchall()
        meditation_items = [
            {
                "id": str(row["id"]),
                "changeSetId": str(row["change_set_id"]),
                "operationId": row["operation_id"],
                "state": str(row["status"]),
                "disposition": str(row["disposition"]),
                "urgent": str(row["urgency"]) == "urgent",
                "urgency": str(row["urgency"]),
                "domain": str(row["target_type"] or "maintenance"),
                "action": {
                    "type": row["operation_type"],
                    "targetId": row["target_id"],
                    "payload": self._json_object(row["payload_json"]),
                },
                "summary": str(row["summary"]),
                "rationale": str(row["rationale"]),
                "createdAt": str(row["created_at"]),
            }
            for row in rows
        ]
        intake_items = [
            {
                "id": str(candidate["id"]),
                "candidateId": str(candidate["id"]),
                "state": str(candidate["status"]),
                "disposition": str(candidate["disposition"]),
                "urgent": (
                    candidate.get("importance") == "high-impact"
                    or candidate.get("sensitivity") != "normal"
                ),
                "urgency": (
                    "urgent"
                    if candidate.get("importance") == "high-impact"
                    or candidate.get("sensitivity") != "normal"
                    else "important"
                ),
                "domain": "memory_intake",
                "action": {
                    "type": candidate["proposedAction"],
                    "candidateType": candidate["candidateType"],
                    "content": candidate["content"],
                    "targetMemoryIds": candidate["targetMemoryIds"],
                    "targetVersionIds": candidate["targetVersionIds"],
                    "sourceRefs": candidate["sourceRefs"],
                },
                "summary": candidate["content"],
                "rationale": candidate["rationale"],
                "createdAt": candidate["createdAt"],
            }
            for candidate in self.intake.list_candidates(limit=limit)
            if candidate.get("status") in {"held", "applied_flagged"}
        ]
        return sorted(
            [*intake_items, *meditation_items],
            key=lambda item: (
                0 if item.get("urgent") else 1,
                str(item.get("createdAt") or ""),
                str(item["id"]),
            ),
        )[: max(1, min(500, int(limit)))]

    def list_recent_changes(self, limit: int = 100) -> list[dict[str, Any]]:
        bounded_limit = max(1, min(500, int(limit)))
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT change_set.*, report.created_at AS report_created_at,
                       operation.operation_type, operation.target_type,
                       operation.target_id, operation.payload_json
                FROM meditation_change_sets AS change_set
                JOIN meditation_reports AS report
                  ON report.id = change_set.report_id
                LEFT JOIN meditation_operations AS operation
                  ON operation.change_set_id = change_set.id
                 AND operation.ordinal = 0
                WHERE change_set.status IN (
                    'applied', 'applied_flagged', 'rolled_back'
                )
                ORDER BY COALESCE(change_set.applied_at, change_set.created_at) DESC,
                         change_set.id DESC
                LIMIT ?
                """,
                (bounded_limit,),
            ).fetchall()
        meditation_changes = [
            {
                "id": str(row["id"]),
                "kind": "meditation",
                "state": str(row["status"]),
                "urgent": str(row["urgency"]) == "urgent",
                "summary": self._operation_summary(
                    {
                        "type": row["operation_type"],
                        "targetId": row["target_id"],
                    }
                ),
                "rationale": str(row["rationale"]),
                "action": {
                    "type": row["operation_type"],
                    "targetType": row["target_type"],
                    "targetId": row["target_id"],
                    "payload": self._json_object(row["payload_json"]),
                },
                "canRollback": str(row["status"])
                in {"applied", "applied_flagged"},
                "createdAt": str(row["report_created_at"]),
                "appliedAt": row["applied_at"],
            }
            for row in rows
        ]
        intake_changes = [
            {
                "id": str(candidate["id"]),
                "kind": "memory_intake",
                "state": str(candidate["status"]),
                "urgent": (
                    candidate.get("importance") == "high-impact"
                    or candidate.get("sensitivity") != "normal"
                ),
                "summary": str(candidate["content"]),
                "rationale": str(candidate["rationale"]),
                "action": {
                    "type": candidate["proposedAction"],
                    "candidateType": candidate["candidateType"],
                    "targetMemoryIds": candidate["targetMemoryIds"],
                    "sourceRefs": candidate["sourceRefs"],
                },
                "canRollback": True,
                "createdAt": str(candidate["createdAt"]),
                "appliedAt": candidate["appliedAt"],
            }
            for candidate in self.intake.list_candidates(limit=bounded_limit)
            if candidate.get("status") in {"applied", "applied_flagged"}
        ]
        return sorted(
            [*meditation_changes, *intake_changes],
            key=lambda item: (
                str(item.get("appliedAt") or item.get("createdAt") or ""),
                str(item["id"]),
            ),
            reverse=True,
        )[:bounded_limit]

    def decide(
        self,
        review_item_id: str,
        *,
        decision: str,
        rationale: str = "",
    ) -> dict[str, Any]:
        if decision not in {"approve", "reject", "rollback", "reconsider"}:
            raise ValueError("Unsupported Meditation review decision.")
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT review.*, change_set.status AS change_status,
                       operation.operation_type
                FROM meditation_review_items AS review
                JOIN meditation_change_sets AS change_set
                  ON change_set.id = review.change_set_id
                LEFT JOIN meditation_operations AS operation
                  ON operation.id = review.operation_id
                WHERE review.id = ?
                """,
                (review_item_id,),
            ).fetchone()
        if row is None:
            with self.database.connect() as connection:
                change = connection.execute(
                    """
                    SELECT id
                    FROM meditation_change_sets
                    WHERE id = ?
                    """,
                    (review_item_id,),
                ).fetchone()
            if change is not None:
                return self._decide_change_set(
                    review_item_id,
                    decision=decision,
                    rationale=rationale,
                )
            return self._decide_intake_review(
                review_item_id,
                decision=decision,
                rationale=rationale,
            )
        change_set_id = str(row["change_set_id"])
        operation_type = str(row["operation_type"] or "")
        outcome: dict[str, Any]
        if decision == "approve":
            if operation_type == "source_correction":
                outcome = {
                    "status": "proposal_approved",
                    "requiresManualSourceEdit": True,
                }
            elif str(row["change_status"]) == "held":
                outcome = self._apply_change_set(change_set_id, approve_held=True)
            else:
                outcome = {"status": str(row["change_status"])}
            review_status = "approved"
        elif decision == "reject":
            if str(row["change_status"]) in {"applied", "applied_flagged"}:
                outcome = self._rollback_change_set(change_set_id)
                review_status = (
                    "rolled_back"
                    if outcome.get("status") == "rolled_back"
                    else "pending"
                )
            else:
                outcome = self._reject_change_set(change_set_id)
                review_status = "rejected"
        elif decision == "rollback":
            outcome = self._rollback_change_set(change_set_id)
            review_status = (
                "rolled_back"
                if outcome.get("status") == "rolled_back"
                else "pending"
            )
        else:
            outcome = {"status": "reconsider_requested"}
            review_status = "reconsider_requested"
        now = utc_now()
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE meditation_review_items
                SET status = ?, decided_at = ?
                WHERE id = ?
                """,
                (
                    review_status,
                    None if review_status == "pending" else now,
                    review_item_id,
                ),
            )
            self._event(
                connection,
                f"review_{decision}",
                change_set_id=change_set_id,
                review_item_id=review_item_id,
                actor="lead_architect",
                metadata={"rationale": rationale.strip(), "outcome": outcome},
            )
        return {
            "id": review_item_id,
            "decision": decision,
            "state": review_status,
            "changeSetId": change_set_id,
            "outcome": outcome,
        }

    def _decide_change_set(
        self,
        change_set_id: str,
        *,
        decision: str,
        rationale: str,
    ) -> dict[str, Any]:
        with self.database.connect() as connection:
            change = connection.execute(
                """
                SELECT report_id, status
                FROM meditation_change_sets
                WHERE id = ?
                """,
                (change_set_id,),
            ).fetchone()
        if change is None:
            raise KeyError(change_set_id)
        status = str(change["status"])
        if decision == "approve":
            outcome = (
                self._apply_change_set(change_set_id, approve_held=True)
                if status == "held"
                else {"changeSetId": change_set_id, "status": status}
            )
        elif decision in {"reject", "rollback"}:
            outcome = (
                self._rollback_change_set(change_set_id)
                if status in {"applied", "applied_flagged"}
                else self._reject_change_set(change_set_id)
            )
        else:
            review_item_id = self._queue_reconsider_review(
                change_set_id,
                rationale=rationale,
            )
            outcome = {
                "changeSetId": change_set_id,
                "status": "reconsider_requested",
                "reviewItemId": review_item_id,
            }
        with self.database.transaction() as connection:
            self._event(
                connection,
                f"change_set_{decision}",
                report_id=str(change["report_id"]),
                change_set_id=change_set_id,
                actor="lead_architect",
                metadata={
                    "rationale": rationale.strip(),
                    "outcome": outcome,
                },
            )
        return {
            "id": change_set_id,
            "decision": decision,
            "changeSetId": change_set_id,
            "outcome": outcome,
        }

    def _queue_reconsider_review(
        self,
        change_set_id: str,
        *,
        rationale: str,
    ) -> str:
        now = utc_now()
        with self.database.transaction() as connection:
            operation = connection.execute(
                """
                SELECT id, operation_type, target_id
                FROM meditation_operations
                WHERE change_set_id = ?
                ORDER BY ordinal
                LIMIT 1
                """,
                (change_set_id,),
            ).fetchone()
            if operation is None:
                raise ValueError("Meditation change has no operation to reconsider.")
            existing = connection.execute(
                """
                SELECT id
                FROM meditation_review_items
                WHERE change_set_id = ?
                ORDER BY created_at, id
                LIMIT 1
                """,
                (change_set_id,),
            ).fetchone()
            summary = self._operation_summary(
                {
                    "type": operation["operation_type"],
                    "targetId": operation["target_id"],
                }
            )
            if existing is None:
                review_item_id = new_id("meditation-review")
                connection.execute(
                    """
                    INSERT INTO meditation_review_items(
                        id, change_set_id, operation_id, activation_policy,
                        urgency, status, summary, rationale, created_at,
                        decided_at
                    ) VALUES (?, ?, ?, 'apply_and_flag', 'important',
                              'reconsider_requested', ?, ?, ?, NULL)
                    """,
                    (
                        review_item_id,
                        change_set_id,
                        operation["id"],
                        summary,
                        rationale.strip() or "Reconsider requested by the user.",
                        now,
                    ),
                )
            else:
                review_item_id = str(existing["id"])
                connection.execute(
                    """
                    UPDATE meditation_review_items
                    SET status = 'reconsider_requested', urgency = 'important',
                        rationale = ?, decided_at = NULL
                    WHERE id = ?
                    """,
                    (
                        rationale.strip() or "Reconsider requested by the user.",
                        review_item_id,
                    ),
                )
        return review_item_id

    def _decide_intake_review(
        self,
        candidate_id: str,
        *,
        decision: str,
        rationale: str,
    ) -> dict[str, Any]:
        result = self.intake.decide_candidate(
            candidate_id,
            decision=decision,
        )
        with self.database.transaction() as connection:
            self._event(
                connection,
                f"intake_candidate_{decision}",
                actor="lead_architect",
                metadata={
                    "candidateId": candidate_id,
                    "rationale": rationale.strip(),
                    "resultStatus": result.get("status"),
                    "resultMemoryId": result.get("resultMemoryId"),
                },
            )
        return {
            "id": candidate_id,
            "candidateId": candidate_id,
            "decision": decision,
            "state": str(result.get("status") or ""),
            "domain": "memory_intake",
            "outcome": result,
        }

    def attach_next_followup(self, session_id: str) -> dict[str, Any] | None:
        now = utc_now()
        with self.database.transaction() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM meditation_followups
                WHERE lifecycle = 'queued'
                ORDER BY created_at, id
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                """
                UPDATE meditation_followups
                SET lifecycle = 'presented', target_session_id = ?,
                    presented_at = ?
                WHERE id = ?
                """,
                (session_id, now, row["id"]),
            )
        return self.followup_for_session(session_id)

    def followup_for_session(self, session_id: str) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM meditation_followups
                WHERE target_session_id = ?
                  AND lifecycle IN ('presented', 'resolved')
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return self._followup_dict(row) if row is not None else None

    def _focal_snapshot(
        self,
        background_run_id: str | None,
        focus: str | None,
    ) -> dict[str, Any]:
        active = self.memories.list("active")
        active.sort(
            key=lambda memory: (
                int(memory.get("hygieneTread") or 0),
                0
                if memory.get("reviewState") in {"unreviewed", "unsure"}
                else 1,
                0 if memory.get("importance") == "high-impact" else 1,
                str(memory.get("updatedAt") or ""),
                str(memory["id"]),
            )
        )
        focal = active[:160]
        memory_rows = [
            {
                "id": memory["id"],
                "currentVersionId": memory["currentVersionId"],
                "kind": memory["kind"],
                "subject": memory["subject"],
                "content": memory["content"],
                "importance": memory["importance"],
                "sensitivity": memory["sensitivity"],
                "confidence": memory["confidence"],
                "confidenceBasis": memory["confidenceBasis"],
                "claimMetadata": memory.get("claimMetadata") or {},
                "reviewState": memory["reviewState"],
                "reviewRationale": memory["reviewRationale"],
                "sourceRefs": memory["sourceRefs"],
                "consentScopes": memory["consentScopes"],
                "treads": memory["treads"],
            }
            for memory in focal
        ]
        graph_candidates = self.graph.list_unreviewed_candidates(limit=80)
        reflection_notes: list[dict[str, Any]] = []
        if background_run_id:
            with self.database.connect() as connection:
                rows = connection.execute(
                    """
                    SELECT topic, content, counterargument, evidence_refs_json,
                           confidence, open_question
                    FROM reflection_notes
                    WHERE background_run_id = ?
                    ORDER BY created_at
                    """,
                    (background_run_id,),
                ).fetchall()
            reflection_notes = [
                {
                    "topic": str(row["topic"]),
                    "content": str(row["content"]),
                    "counterargument": str(row["counterargument"]),
                    "evidenceRefs": self._json_list(row["evidence_refs_json"]),
                    "confidence": float(row["confidence"]),
                    "openQuestion": str(row["open_question"]),
                }
                for row in rows
            ]
        identity = self.identity.active()
        prompt = self.main_prompt.active()
        return {
            "backgroundRunId": background_run_id,
            "requestedFocus": focus,
            "selection": {
                "activeMemoryCount": len(active),
                "focalMemoryCount": len(focal),
                "policy": (
                    "lowest exact-version hygiene tread first, then uncertain "
                    "review state, high impact, age, and stable ID"
                ),
                "bounded": len(active) > len(focal),
            },
            "memories": memory_rows,
            "graphCandidates": graph_candidates,
            "identity": {
                "contentHash": identity["contentHash"],
                "version": identity["version"],
                "content": identity["content"],
            },
            "mainPrompt": {
                "id": prompt["id"],
                "version": prompt["version"],
                "content": prompt["content"],
            },
            "settings": self.app_settings.all(),
            "reflectionNotes": reflection_notes,
        }

    def _persist_changes(
        self,
        report_id: str,
        changes: list[Any],
        *,
        background_run_id: str | None,
        ordinal_offset: int = 0,
    ) -> list[str]:
        change_set_ids: list[str] = []
        current_memories = {
            str(memory["id"]): memory for memory in self.memories.list()
        }
        with self.database.transaction() as connection:
            for _change_ordinal, raw_change in enumerate(changes[:80]):
                if not isinstance(raw_change, Mapping):
                    continue
                raw_operations = raw_change.get("operations")
                if not isinstance(raw_operations, list) or not raw_operations:
                    continue
                operations = [
                    dict(operation)
                    for operation in raw_operations[:40]
                    if isinstance(operation, Mapping)
                    and str(operation.get("type") or "") in SUPPORTED_OPERATIONS
                ]
                if not operations:
                    continue
                disposition = str(raw_change.get("disposition") or "hold")
                if disposition not in {"apply", "apply_and_flag", "hold"}:
                    disposition = "hold"
                operation_types = {
                    str(operation.get("type") or "") for operation in operations
                }
                urgency = str(raw_change.get("urgency") or "routine")
                if urgency not in {"routine", "important", "urgent"}:
                    urgency = "important"
                if (
                    operation_types & ARCHITECT_REVIEW_OPERATIONS
                    or self._contains_high_impact_removal(
                        operations,
                        current_memories,
                    )
                ):
                    disposition = "hold"
                    urgency = "urgent"
                elif disposition == "apply" and operation_types & FLAGGED_OPERATIONS:
                    disposition = "apply_and_flag"
                    if urgency == "routine":
                        urgency = "important"
                change_set_id = new_id("meditation-change")
                change_set_ids.append(change_set_id)
                now = utc_now()
                absolute_ordinal = ordinal_offset + len(change_set_ids) - 1
                connection.execute(
                    """
                    INSERT INTO meditation_change_sets(
                        id, report_id, ordinal, disposition, urgency, rationale,
                        base_state_json, dependency_group, inverse_json, status,
                        created_at, applied_at, rolled_back_at
                    ) VALUES (?, ?, ?, ?, ?, ?, '{}', ?, '{}', 'proposed', ?, NULL, NULL)
                    """,
                    (
                        change_set_id,
                        report_id,
                        absolute_ordinal,
                        disposition,
                        urgency,
                        self._bounded(raw_change.get("rationale"), 4000),
                        self._bounded(
                            raw_change.get("dependencyGroup"),
                            200,
                        )
                        or f"group-{absolute_ordinal + 1}",
                        now,
                    ),
                )
                first_operation_id: str | None = None
                for operation_ordinal, operation in enumerate(operations):
                    operation_id = new_id("meditation-operation")
                    first_operation_id = first_operation_id or operation_id
                    payload = (
                        dict(operation["payload"])
                        if isinstance(operation.get("payload"), Mapping)
                        else {}
                    )
                    dependencies = (
                        list(operation["dependencies"])
                        if isinstance(operation.get("dependencies"), list)
                        else []
                    )
                    connection.execute(
                        """
                        INSERT INTO meditation_operations(
                            id, change_set_id, ordinal, operation_type,
                            target_type, target_id, expected_version_id,
                            payload_json, inverse_json, dependencies_json,
                            status, error, created_at, applied_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '{}', ?, 'proposed',
                                  NULL, ?, NULL)
                        """,
                        (
                            operation_id,
                            change_set_id,
                            operation_ordinal,
                            str(operation["type"]),
                            str(operation.get("targetType") or "memory"),
                            self._optional_text(operation.get("targetId")),
                            self._optional_text(
                                operation.get("expectedVersionId")
                            ),
                            canonical_json(payload),
                            canonical_json(dependencies),
                            now,
                        ),
                    )
                if disposition in {"hold", "apply_and_flag"}:
                    review_id = new_id("meditation-review")
                    first = operations[0]
                    connection.execute(
                        """
                        INSERT INTO meditation_review_items(
                            id, change_set_id, operation_id, activation_policy,
                            urgency, status, summary, rationale, created_at,
                            decided_at
                        ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, NULL)
                        """,
                        (
                            review_id,
                            change_set_id,
                            first_operation_id,
                            disposition,
                            urgency,
                            self._bounded(first.get("summary"), 1000)
                            or self._operation_summary(first),
                            self._bounded(raw_change.get("rationale"), 4000),
                            now,
                        ),
                    )
                self._event(
                    connection,
                    "change_set_proposed",
                    report_id=report_id,
                    change_set_id=change_set_id,
                    metadata={
                        "disposition": disposition,
                        "urgency": urgency,
                        "backgroundRunId": background_run_id,
                    },
                )
        return change_set_ids

    @staticmethod
    def _contains_high_impact_removal(
        operations: list[dict[str, Any]],
        memories: dict[str, dict[str, Any]],
    ) -> bool:
        for operation in operations:
            operation_type = str(operation.get("type") or "")
            if operation_type not in {"memory_soft_delete", "memory_merge"}:
                continue
            target_ids = [str(operation.get("targetId") or "")]
            payload = (
                operation.get("payload")
                if isinstance(operation.get("payload"), Mapping)
                else {}
            )
            if operation_type == "memory_merge":
                target_ids.extend(
                    str(source.get("memoryId") or "")
                    for source in payload.get("sourceMemories") or []
                    if isinstance(source, Mapping)
                )
            if any(
                memories.get(memory_id, {}).get("importance") == "high-impact"
                for memory_id in target_ids
            ):
                return True
        return False

    def _advance_change_set(self, change_set_id: str) -> dict[str, Any]:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT disposition FROM meditation_change_sets WHERE id = ?",
                (change_set_id,),
            ).fetchone()
        if row is None:
            raise KeyError(change_set_id)
        if str(row["disposition"]) == "hold":
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    UPDATE meditation_change_sets
                    SET status = 'held'
                    WHERE id = ?
                    """,
                    (change_set_id,),
                )
                connection.execute(
                    """
                    UPDATE meditation_operations
                    SET status = 'held'
                    WHERE change_set_id = ?
                    """,
                    (change_set_id,),
                )
            return {"changeSetId": change_set_id, "status": "held"}
        return self._apply_change_set(change_set_id)

    def _apply_change_set(
        self,
        change_set_id: str,
        *,
        approve_held: bool = False,
    ) -> dict[str, Any]:
        change: Any | None = None
        current_operation_id: str | None = None
        try:
            with self.database.transaction() as connection:
                change = connection.execute(
                    "SELECT * FROM meditation_change_sets WHERE id = ?",
                    (change_set_id,),
                ).fetchone()
                if change is None:
                    raise KeyError(change_set_id)
                if str(change["status"]) in {"applied", "applied_flagged"}:
                    return {
                        "changeSetId": change_set_id,
                        "status": str(change["status"]),
                    }
                if str(change["disposition"]) == "hold" and not approve_held:
                    return {"changeSetId": change_set_id, "status": "held"}
                operations = connection.execute(
                    """
                    SELECT *
                    FROM meditation_operations
                    WHERE change_set_id = ?
                    ORDER BY ordinal
                    """,
                    (change_set_id,),
                ).fetchall()
                connection.execute(
                    """
                    UPDATE meditation_change_sets
                    SET status = 'proposed'
                    WHERE id = ?
                    """,
                    (change_set_id,),
                )
                inverses: list[dict[str, Any]] = []
                for operation in operations:
                    current_operation_id = str(operation["id"])
                    inverse = self._apply_operation(
                        operation,
                        connection=connection,
                    )
                    inverses.append(
                        {
                            "operationId": current_operation_id,
                            "inverse": inverse,
                        }
                    )
                    connection.execute(
                        """
                        UPDATE meditation_operations
                        SET status = 'applied', inverse_json = ?,
                            error = NULL, applied_at = ?
                        WHERE id = ?
                        """,
                        (
                            canonical_json(inverse),
                            utc_now(),
                            operation["id"],
                        ),
                    )
                status = (
                    "applied_flagged"
                    if str(change["disposition"]) == "apply_and_flag"
                    else "applied"
                )
                connection.execute(
                    """
                    UPDATE meditation_change_sets
                    SET status = ?, inverse_json = ?, applied_at = ?
                    WHERE id = ?
                    """,
                    (status, canonical_json(inverses), utc_now(), change_set_id),
                )
                self._event(
                    connection,
                    "change_set_applied",
                    report_id=str(change["report_id"]),
                    change_set_id=change_set_id,
                    metadata={"status": status},
                )
            return {"changeSetId": change_set_id, "status": status}
        except Exception as error:
            if change is None:
                raise
            now = utc_now()
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    UPDATE meditation_change_sets
                    SET status = 'failed', inverse_json = '[]',
                        applied_at = NULL, rolled_back_at = ?
                    WHERE id = ?
                    """,
                    (now, change_set_id),
                )
                connection.execute(
                    """
                    UPDATE meditation_operations
                    SET status = 'failed', inverse_json = '{}',
                        error = ?, applied_at = NULL
                    WHERE change_set_id = ?
                    """,
                    (
                        (
                            f"Atomic change set failed at {current_operation_id}: "
                            f"{str(error)[:3900]}"
                        ),
                        change_set_id,
                    ),
                )
                connection.execute(
                    """
                    UPDATE meditation_review_items
                    SET status = 'stale', decided_at = ?
                    WHERE change_set_id = ?
                      AND status IN ('pending', 'reconsider_requested')
                    """,
                    (now, change_set_id),
                )
                self._event(
                    connection,
                    "change_set_failed",
                    report_id=str(change["report_id"]),
                    change_set_id=change_set_id,
                    metadata={
                        "error": str(error)[:4000],
                        "failedOperationId": current_operation_id,
                        "atomicRollback": "complete",
                    },
                )
            return {
                "changeSetId": change_set_id,
                "status": "failed",
                "error": str(error)[:4000],
                "automaticRollback": "complete",
                "atomic": True,
            }

    def _apply_operation(
        self,
        operation: Any,
        *,
        connection: Any,
    ) -> dict[str, Any]:
        operation_type = str(operation["operation_type"])
        target_id = (
            str(operation["target_id"]) if operation["target_id"] else None
        )
        expected_version_id = (
            str(operation["expected_version_id"])
            if operation["expected_version_id"]
            else None
        )
        payload = self._json_object(operation["payload_json"])
        source_ref = f"meditation-operation:{operation['id']}"

        if operation_type == "memory_create":
            memory_id, _ = self.memories._create_in_transaction(
                connection,
                kind=str(payload.get("kind") or "synthesis"),
                subject=str(payload.get("subject") or "user"),
                content=str(payload.get("content") or ""),
                importance=str(payload.get("importance") or "normal"),
                confidence=float(payload.get("confidence", 0.5)),
                confidence_basis=str(
                    payload.get("confidenceBasis") or "deepseek_meditation"
                ),
                source_refs=self._validated_operation_source_refs(
                    operation,
                    payload,
                    source_ref,
                    connection=connection,
                ),
                consent_scopes=self._consent_scopes(payload),
                sensitivity=self._sensitivity(payload.get("sensitivity")),
                claim_metadata=(
                    dict(payload["claimMetadata"])
                    if isinstance(payload.get("claimMetadata"), Mapping)
                    else {}
                ),
                created_by="deepseek_meditation",
            )
            return {
                "type": "memory_soft_delete",
                "memoryId": memory_id,
                "expectedPostState": self._memory_state(
                    memory_id,
                    connection=connection,
                ),
            }

        if operation_type == "memory_update":
            before = self._require_memory_version(
                target_id,
                expected_version_id,
                connection=connection,
            )
            changes = (
                dict(payload["changes"])
                if isinstance(payload.get("changes"), Mapping)
                else dict(payload)
            )
            for governance_field in (
                "sourceRefs",
                "consentScopes",
                "sensitivity",
                "rationale",
            ):
                changes.pop(governance_field, None)
            self.memories._validate_memory_changes(changes)
            evidence_refs = self._validated_operation_source_refs(
                operation,
                payload,
                source_ref,
                connection=connection,
            )
            current = connection.execute(
                """
                SELECT current_version_id, lifecycle
                FROM memory_items
                WHERE id = ?
                """,
                (target_id,),
            ).fetchone()
            if (
                current is None
                or str(current["lifecycle"]) != "active"
                or str(current["current_version_id"])
                != str(before["currentVersionId"])
            ):
                raise ValueError("Meditation memory update became stale.")
            self.memories._update_in_transaction(
                connection,
                str(target_id),
                changes=changes,
                source_refs=[
                    *evidence_refs,
                    f"memory-version:{before['currentVersionId']}",
                ],
                actor="deepseek_meditation",
                event_metadata={"meditationOperationId": str(operation["id"])},
            )
            if payload.get("sensitivity") is not None:
                sensitivity = self._sensitivity(payload.get("sensitivity"))
                connection.execute(
                    "UPDATE memory_items SET sensitivity = ? WHERE id = ?",
                    (sensitivity, target_id),
                )
            if payload.get("consentScopes") is not None:
                scopes = self._consent_scopes(payload)
                connection.execute(
                    "DELETE FROM memory_consent WHERE memory_id = ?",
                    (target_id,),
                )
                connection.executemany(
                    """
                    INSERT INTO memory_consent(memory_id, scope)
                    VALUES (?, ?)
                    """,
                    [(target_id, scope) for scope in scopes],
                )
            return {
                "type": "memory_reactivate",
                "snapshot": before,
                "expectedPostState": self._memory_state(
                    str(target_id),
                    connection=connection,
                ),
            }

        if operation_type == "memory_review":
            before = self._require_memory_version(
                target_id,
                expected_version_id,
                connection=connection,
            )
            evidence_refs = self._validated_operation_source_refs(
                operation,
                payload,
                source_ref,
                connection=connection,
            )
            applied_review = self.memories._review_in_transaction(
                connection,
                str(target_id),
                review_state=str(payload.get("reviewState") or "unsure"),
                rationale=str(payload.get("rationale") or "Meditation review."),
                reviewed_by="deepseek_meditation",
                source_ref=evidence_refs[0],
                expected_version_id=str(before["currentVersionId"]),
            )
            return {
                "type": "memory_review",
                "memoryId": target_id,
                "versionId": before["currentVersionId"],
                "reviewState": before["reviewState"],
                "rationale": before.get("reviewRationale") or "Restored prior review.",
                "appliedReviewId": applied_review["reviewId"],
            }

        if operation_type == "memory_soft_delete":
            before = self._require_memory_version(
                target_id,
                expected_version_id,
                connection=connection,
            )
            self.memories._soft_delete_in_transaction(
                connection,
                str(target_id),
                actor="deepseek_meditation",
            )
            return {
                "type": "memory_restore",
                "memoryId": target_id,
                "snapshot": before,
                "expectedPostState": self._memory_state(
                    str(target_id),
                    connection=connection,
                ),
            }

        if operation_type == "memory_restore":
            before = self._require_memory_version(
                target_id,
                expected_version_id,
                connection=connection,
            )
            if str(before["lifecycle"]) != "soft_deleted":
                raise ValueError("Meditation restore requires a soft-deleted memory.")
            self.memories._restore_in_transaction(
                connection,
                str(target_id),
                actor="deepseek_meditation",
            )
            return {
                "type": "memory_soft_delete",
                "memoryId": target_id,
                "expectedPostState": self._memory_state(
                    str(target_id),
                    connection=connection,
                ),
            }

        if operation_type == "memory_split":
            before = self._require_memory_version(
                target_id,
                expected_version_id,
                connection=connection,
            )
            parts = payload.get("parts")
            if not isinstance(parts, list) and isinstance(
                payload.get("children"), list
            ):
                parts = payload.get("children")
            if not isinstance(parts, list) or len(parts) < 2:
                raise ValueError("Memory split requires at least two atomic parts.")
            atomic_parts = [part for part in parts[:20] if isinstance(part, Mapping)]
            if len(atomic_parts) < 2:
                raise ValueError("Memory split requires at least two valid parts.")
            evidence_refs = self._validated_operation_source_refs(
                operation,
                payload,
                source_ref,
                connection=connection,
            )
            created_ids: list[str] = []
            current = connection.execute(
                """
                SELECT current_version_id, lifecycle
                FROM memory_items
                WHERE id = ?
                """,
                (target_id,),
            ).fetchone()
            if (
                current is None
                or str(current["lifecycle"]) != "active"
                or str(current["current_version_id"])
                != str(before["currentVersionId"])
            ):
                raise ValueError("Memory split target became stale.")
            for part in atomic_parts:
                memory_id, _ = self.memories._create_in_transaction(
                    connection,
                    kind=str(part.get("kind") or before["kind"]),
                    subject=str(part.get("subject") or before["subject"]),
                    content=str(part.get("content") or ""),
                    importance=str(
                        part.get("importance") or before["importance"]
                    ),
                    confidence=float(
                        part.get("confidence", before["confidence"])
                    ),
                    confidence_basis=str(
                        part.get("confidenceBasis")
                        or "deepseek_meditation_split"
                    ),
                    source_refs=list(
                        dict.fromkeys(
                            [
                                *before["sourceRefs"],
                                f"memory-version:{before['currentVersionId']}",
                                *evidence_refs,
                            ]
                        )
                    ),
                    consent_scopes=list(before["consentScopes"]),
                    sensitivity=self._sensitivity(
                        part.get("sensitivity") or before["sensitivity"]
                    ),
                    claim_metadata=(
                        dict(part["claimMetadata"])
                        if isinstance(part.get("claimMetadata"), Mapping)
                        else dict(before.get("claimMetadata") or {})
                    ),
                    created_by="deepseek_meditation",
                )
                created_ids.append(memory_id)
            self.memories._soft_delete_in_transaction(
                connection,
                str(target_id),
                actor="deepseek_meditation",
                metadata={
                    "rationale": str(
                        payload.get("rationale")
                        or "Meditation split a compound memory."
                    ),
                    "createdMemoryIds": created_ids,
                    "sourceRef": source_ref,
                },
            )
            return {
                "type": "memory_split_rollback",
                "original": before,
                "originalPostState": self._memory_state(
                    str(target_id),
                    connection=connection,
                ),
                "createdPostStates": [
                    self._memory_state(memory_id, connection=connection)
                    for memory_id in created_ids
                ],
            }

        if operation_type == "memory_merge":
            survivor = self._require_memory_version(
                target_id,
                expected_version_id,
                connection=connection,
            )
            raw_sources = payload.get("sourceMemories")
            if not isinstance(raw_sources, list) or not raw_sources:
                raise ValueError("Memory merge requires sourceMemories[].")
            source_snapshots = [
                self._require_memory_version(
                    str(source.get("memoryId") or ""),
                    str(source.get("expectedVersionId") or ""),
                    connection=connection,
                )
                for source in raw_sources
                if isinstance(source, Mapping)
            ]
            operation_payload = {
                "action": "merge",
                "survivorMemoryId": str(target_id),
                "expectedSurvivorVersionId": str(expected_version_id),
                "sourceMemories": [
                    {
                        "memoryId": source["id"],
                        "expectedVersionId": source["currentVersionId"],
                    }
                    for source in source_snapshots
                ],
                "changes": (
                    dict(payload["changes"])
                    if isinstance(payload.get("changes"), Mapping)
                    else {}
                ),
                "rationale": str(
                    payload.get("rationale") or "Meditation duplicate consolidation."
                ),
            }
            evidence_refs = self._validated_operation_source_refs(
                operation,
                payload,
                source_ref,
                connection=connection,
            )
            changes = dict(operation_payload["changes"])
            self.memories._validate_memory_changes(changes)
            if "content" not in changes:
                raise ValueError("Memory merge requires changes.content.")
            source_ids = [str(source["id"]) for source in source_snapshots]
            merged_source_refs = [f"memory:{source_id}" for source_id in source_ids]
            for source in source_snapshots:
                merged_source_refs.extend(str(ref) for ref in source["sourceRefs"])
            self.memories._update_in_transaction(
                connection,
                str(target_id),
                changes=changes,
                source_refs=[
                    *evidence_refs,
                    "maintenance-action:merge",
                    *merged_source_refs,
                ],
                actor="deepseek_meditation",
                event_metadata={
                    "rationale": operation_payload["rationale"],
                    "mergedMemoryIds": source_ids,
                },
            )
            for source_id in source_ids:
                self.memories._soft_delete_in_transaction(
                    connection,
                    source_id,
                    actor="deepseek_meditation",
                    metadata={
                        "rationale": operation_payload["rationale"],
                        "mergedIntoMemoryId": str(target_id),
                        "sourceRefs": evidence_refs,
                    },
                )
            return {
                "type": "memory_merge_rollback",
                "survivor": survivor,
                "sources": source_snapshots,
                "survivorPostState": self._memory_state(
                    str(target_id),
                    connection=connection,
                ),
                "sourcePostStates": [
                    self._memory_state(
                        str(source["id"]),
                        connection=connection,
                    )
                    for source in source_snapshots
                ],
            }

        if operation_type == "identity_patch":
            active = self.identity._active_in_transaction(connection)
            patch = payload.get("patch")
            if not isinstance(patch, list) or not patch:
                raise ValueError("identity_patch requires patch[].")
            updated = self.identity.apply_patch(active["content"], patch)
            applied_hash = self.identity._activate_in_transaction(
                connection,
                updated,
                active["contentHash"],
                str(payload.get("rationale") or "Approved Meditation identity patch."),
            )
            return {
                "type": "identity_reactivate",
                "contentHash": active["contentHash"],
                "expectedActiveHash": applied_hash,
            }

        if operation_type == "main_prompt_update":
            active = self.main_prompt._active_in_transaction(connection)
            applied = self.main_prompt._update_in_transaction(
                connection,
                str(payload.get("content") or ""),
                created_by="deepseek_meditation",
                rationale=str(
                    payload.get("rationale") or "Approved Meditation prompt update."
                ),
                source_ref=source_ref,
            )
            return {
                "type": "main_prompt_reactivate",
                "promptId": active["id"],
                "expectedActivePromptId": applied["id"],
            }

        if operation_type == "setting_update":
            key = str(payload.get("key") or target_id or "")
            previous = self.app_settings._get_in_transaction(connection, key)
            applied = self.app_settings._set_in_transaction(
                connection,
                key,
                payload.get("value"),
            )
            return {
                "type": "setting_update",
                "key": key,
                "value": previous,
                "expectedValue": applied["value"],
            }

        graph_kinds = {
            "graph_entity_review": "entity",
            "graph_alias_review": "alias",
            "graph_edge_review": "edge",
        }
        if operation_type in graph_kinds:
            candidate_kind = graph_kinds[operation_type]
            if str(payload.get("candidateKind") or candidate_kind) != candidate_kind:
                raise ValueError("Graph review candidate kind does not match operation.")
            if not target_id or not expected_version_id:
                raise ValueError(
                    "Graph review requires exact candidate and version IDs."
                )
            before = self.graph._review_state_in_transaction(
                connection,
                candidate_kind,
                target_id,
            )
            if str(before["currentVersionId"]) != expected_version_id:
                raise ValueError("Meditation graph review targets a stale version.")
            review_state = str(payload.get("reviewState") or "")
            rationale = str(payload.get("rationale") or "")
            review_kwargs = {
                "review_state": review_state,
                "rationale": rationale,
                "expected_version_id": expected_version_id,
                "actor": "maya_background",
                "source_ref": str(payload.get("sourceRef") or source_ref),
                "background_run_id": (
                    str(payload["backgroundRunId"])
                    if payload.get("backgroundRunId")
                    else None
                ),
            }
            if candidate_kind == "entity":
                applied = self.graph._review_node_in_transaction(
                    connection,
                    target_id,
                    **review_kwargs,
                )
            elif candidate_kind == "alias":
                applied = self.graph._review_alias_in_transaction(
                    connection,
                    target_id,
                    **review_kwargs,
                )
            else:
                applied = self.graph._review_edge_in_transaction(
                    connection,
                    target_id,
                    **review_kwargs,
                )
            post_state = self.graph._review_state_in_transaction(
                connection,
                candidate_kind,
                target_id,
            )
            if str(post_state.get("reviewId") or "") != str(applied["reviewId"]):
                raise ValueError("Graph review post-state receipt was not current.")
            return {
                "type": operation_type,
                "candidateKind": candidate_kind,
                "candidateId": target_id,
                "candidateVersionId": expected_version_id,
                "reviewState": before["reviewState"],
                "rationale": (
                    before.get("reviewRationale")
                    or "Restored the prior unreviewed graph state."
                ),
                "expectedPostState": post_state,
            }

        if operation_type == "source_correction":
            return {
                "type": "source_correction_proposal",
                "targetId": target_id,
                "payload": payload,
            }
        raise ValueError(f"Unsupported Meditation operation: {operation_type}")

    def _rollback_change_set(self, change_set_id: str) -> dict[str, Any]:
        change: Any | None = None
        operations: list[Any] = []
        phase = "precondition"
        operation_id: str | None = None
        try:
            with self.database.transaction() as connection:
                change = connection.execute(
                    "SELECT * FROM meditation_change_sets WHERE id = ?",
                    (change_set_id,),
                ).fetchone()
                if change is None:
                    raise KeyError(change_set_id)
                if str(change["status"]) == "rolled_back":
                    return {
                        "changeSetId": change_set_id,
                        "status": "rolled_back",
                    }
                operations = connection.execute(
                    """
                    SELECT *
                    FROM meditation_operations
                    WHERE change_set_id = ? AND status = 'applied'
                    ORDER BY ordinal DESC
                    """,
                    (change_set_id,),
                ).fetchall()
                if not operations:
                    raise ValueError(
                        "This Meditation change has no applied operations "
                        "to roll back."
                    )
                inverses = [
                    (
                        str(operation["id"]),
                        self._json_object(operation["inverse_json"]),
                    )
                    for operation in operations
                ]
                for operation_id, inverse in inverses:
                    phase = "precondition"
                    self._assert_inverse_applicable(
                        inverse,
                        connection=connection,
                    )
                    phase = "execution"
                    self._apply_inverse(
                        inverse,
                        validate=False,
                        connection=connection,
                    )
                    connection.execute(
                        """
                        UPDATE meditation_operations
                        SET status = 'rolled_back', error = NULL
                        WHERE id = ?
                        """,
                        (operation_id,),
                    )
                now = utc_now()
                connection.execute(
                    """
                    UPDATE meditation_change_sets
                    SET status = 'rolled_back', rolled_back_at = ?
                    WHERE id = ?
                    """,
                    (now, change_set_id),
                )
                self._event(
                    connection,
                    "change_set_rolled_back",
                    report_id=str(change["report_id"]),
                    change_set_id=change_set_id,
                    actor="lead_architect",
                )
        except Exception as error:
            if change is None:
                raise
            if not operations:
                raise
            review_item_id = self._flag_rollback_failure(
                change,
                operations,
                error,
                phase=phase,
                operation_id=operation_id,
            )
            return {
                "changeSetId": change_set_id,
                "status": "applied_flagged",
                "rollback": "blocked",
                "atomic": True,
                "reviewItemId": review_item_id,
                "error": str(error)[:4000],
            }
        return {"changeSetId": change_set_id, "status": "rolled_back"}

    def _apply_inverse(
        self,
        inverse: dict[str, Any],
        *,
        connection: Any,
        validate: bool = True,
    ) -> None:
        if validate:
            self._assert_inverse_applicable(
                inverse,
                connection=connection,
            )
        inverse_type = str(inverse.get("type") or "")
        if inverse_type == "memory_soft_delete":
            self.memories._soft_delete_in_transaction(
                connection,
                str(inverse["memoryId"]),
                actor="meditation_rollback",
            )
            return
        if inverse_type == "memory_restore":
            self.memories._restore_in_transaction(
                connection,
                str(inverse["memoryId"]),
                actor="meditation_rollback",
            )
            return
        if inverse_type == "memory_reactivate":
            self._reactivate_memory_in_transaction(
                connection,
                dict(inverse["snapshot"]),
            )
            return
        if inverse_type == "memory_review":
            self.memories._review_in_transaction(
                connection,
                str(inverse["memoryId"]),
                review_state=str(inverse["reviewState"]),
                rationale=str(inverse.get("rationale") or "Meditation rollback."),
                reviewed_by="meditation_rollback",
                source_ref="meditation-rollback",
                expected_version_id=str(inverse["versionId"]),
            )
            return
        if inverse_type == "memory_split_rollback":
            for state in inverse.get("createdPostStates") or []:
                if not isinstance(state, Mapping):
                    continue
                self.memories._soft_delete_in_transaction(
                    connection,
                    str(state["id"]),
                    actor="meditation_rollback",
                    metadata={"rollback": "memory_split"},
                )
            self._reactivate_memory_in_transaction(
                connection,
                dict(inverse["original"]),
                restore=True,
            )
            return
        if inverse_type == "memory_merge_rollback":
            self._reactivate_memory_in_transaction(
                connection,
                dict(inverse["survivor"]),
            )
            for snapshot in inverse.get("sources") or []:
                if isinstance(snapshot, Mapping):
                    self._reactivate_memory_in_transaction(
                        connection,
                        dict(snapshot),
                        restore=True,
                    )
            return
        if inverse_type == "identity_reactivate":
            self.identity._reactivate_in_transaction(
                connection,
                str(inverse["contentHash"]),
                "Rolled back through Meditation review.",
            )
            return
        if inverse_type == "main_prompt_reactivate":
            self.main_prompt._reactivate_in_transaction(
                connection,
                str(inverse["promptId"]),
                rationale="Rolled back through Meditation review.",
            )
            return
        if inverse_type == "setting_update":
            self.app_settings._set_in_transaction(
                connection,
                str(inverse["key"]),
                inverse.get("value"),
            )
            return
        if inverse_type in {
            "graph_entity_review",
            "graph_alias_review",
            "graph_edge_review",
        }:
            candidate_kind = {
                "graph_entity_review": "entity",
                "graph_alias_review": "alias",
                "graph_edge_review": "edge",
            }[inverse_type]
            review_kwargs = {
                "review_state": str(inverse["reviewState"]),
                "rationale": str(inverse["rationale"]),
                "expected_version_id": str(inverse["candidateVersionId"]),
                "actor": "meditation_rollback",
                "source_ref": "meditation-rollback",
                "background_run_id": None,
                "allow_unreviewed": True,
            }
            candidate_id = str(inverse["candidateId"])
            if candidate_kind == "entity":
                self.graph._review_node_in_transaction(
                    connection,
                    candidate_id,
                    **review_kwargs,
                )
            elif candidate_kind == "alias":
                self.graph._review_alias_in_transaction(
                    connection,
                    candidate_id,
                    **review_kwargs,
                )
            else:
                self.graph._review_edge_in_transaction(
                    connection,
                    candidate_id,
                    **review_kwargs,
                )
            return
        if inverse_type == "source_correction_proposal":
            # A source correction proposal never mutates the source.
            return
        raise ValueError(f"Unsupported Meditation inverse: {inverse_type}")

    def _assert_inverse_applicable(
        self,
        inverse: dict[str, Any],
        *,
        connection: Any,
    ) -> None:
        inverse_type = str(inverse.get("type") or "")
        if inverse_type in {
            "memory_soft_delete",
            "memory_restore",
            "memory_reactivate",
        }:
            self._assert_memory_state(
                dict(inverse.get("expectedPostState") or {}),
                connection=connection,
            )
            return
        if inverse_type == "memory_review":
            memory_id = str(inverse["memoryId"])
            version_id = str(inverse["versionId"])
            current = connection.execute(
                """
                SELECT current_version_id
                FROM memory_items
                WHERE id = ? AND lifecycle != 'purged'
                """,
                (memory_id,),
            ).fetchone()
            latest = connection.execute(
                """
                SELECT id
                FROM memory_reviews
                WHERE memory_id = ? AND memory_version_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (memory_id, version_id),
            ).fetchone()
            if (
                current is None
                or str(current["current_version_id"]) != version_id
                or latest is None
                or str(latest["id"]) != str(inverse.get("appliedReviewId") or "")
            ):
                raise ValueError(
                    "The reviewed memory changed after Meditation; rollback is blocked."
                )
            return
        if inverse_type == "memory_split_rollback":
            self._assert_memory_state(
                dict(inverse.get("originalPostState") or {}),
                connection=connection,
            )
            for state in inverse.get("createdPostStates") or []:
                if isinstance(state, Mapping):
                    self._assert_memory_state(
                        dict(state),
                        connection=connection,
                    )
            return
        if inverse_type == "memory_merge_rollback":
            self._assert_memory_state(
                dict(inverse.get("survivorPostState") or {}),
                connection=connection,
            )
            for state in inverse.get("sourcePostStates") or []:
                if isinstance(state, Mapping):
                    self._assert_memory_state(
                        dict(state),
                        connection=connection,
                    )
            return
        if inverse_type == "identity_reactivate":
            if (
                str(
                    self.identity._active_in_transaction(connection)[
                        "contentHash"
                    ]
                )
                != str(inverse.get("expectedActiveHash") or "")
            ):
                raise ValueError(
                    "Identity changed after Meditation; rollback is blocked."
                )
            return
        if inverse_type == "main_prompt_reactivate":
            if (
                str(self.main_prompt._active_in_transaction(connection)["id"])
                != str(inverse.get("expectedActivePromptId") or "")
            ):
                raise ValueError(
                    "The main prompt changed after Meditation; rollback is blocked."
                )
            return
        if inverse_type == "setting_update":
            if self.app_settings._get_in_transaction(
                connection,
                str(inverse["key"]),
            ) != inverse.get("expectedValue"):
                raise ValueError(
                    "The application setting changed after Meditation; "
                    "rollback is blocked."
                )
            return
        if inverse_type in {
            "graph_entity_review",
            "graph_alias_review",
            "graph_edge_review",
        }:
            self._assert_graph_review_state(
                dict(inverse.get("expectedPostState") or {}),
                connection=connection,
            )
            return
        if inverse_type == "source_correction_proposal":
            return
        raise ValueError(f"Unsupported Meditation inverse: {inverse_type}")

    def _reject_change_set(self, change_set_id: str) -> dict[str, Any]:
        with self.database.transaction() as connection:
            change = connection.execute(
                "SELECT report_id, status FROM meditation_change_sets WHERE id = ?",
                (change_set_id,),
            ).fetchone()
            if change is None:
                raise KeyError(change_set_id)
            if str(change["status"]) not in {"held", "proposed", "failed"}:
                raise ValueError("Applied changes must be rolled back, not merely rejected.")
            connection.execute(
                """
                UPDATE meditation_change_sets
                SET status = 'rejected'
                WHERE id = ?
                """,
                (change_set_id,),
            )
            connection.execute(
                """
                UPDATE meditation_operations
                SET status = 'rejected'
                WHERE change_set_id = ? AND status IN ('held', 'proposed', 'failed')
                """,
                (change_set_id,),
            )
            self._event(
                connection,
                "change_set_rejected",
                report_id=str(change["report_id"]),
                change_set_id=change_set_id,
                actor="lead_architect",
            )
        return {"changeSetId": change_set_id, "status": "rejected"}

    def _record_focal_treads(
        self,
        report_id: str,
        snapshot: dict[str, Any],
        dispositions: Any,
        *,
        operation_id: str | None = None,
    ) -> None:
        disposition_by_version = (
            {
                str(item["memoryVersionId"]): str(
                    item.get("disposition") or "examined"
                )
                for item in dispositions
                if isinstance(item, Mapping) and item.get("memoryVersionId")
            }
            if isinstance(dispositions, list)
            else {}
        )
        for memory in snapshot.get("memories") or []:
            if not isinstance(memory, Mapping) or not memory.get("currentVersionId"):
                continue
            version_id = str(memory["currentVersionId"])
            self.memories.record_tread(
                version_id,
                tread_kind="hygiene",
                operation_id=operation_id or report_id,
                disposition=disposition_by_version.get(version_id, "examined"),
                source_ref=f"meditation-report:{report_id}",
            )

    def _record_version_treads(
        self,
        report_id: str,
        dispositions: list[dict[str, Any]],
        *,
        operation_id: str,
    ) -> None:
        for item in dispositions:
            version_id = str(item.get("memoryVersionId") or "").strip()
            if not version_id:
                continue
            self.memories.record_tread(
                version_id,
                tread_kind="hygiene",
                operation_id=operation_id,
                disposition=str(item.get("disposition") or "examined"),
                source_ref=f"meditation-report:{report_id}",
                metadata={
                    "rationale": str(item.get("rationale") or "")[:4_000],
                },
            )

    def _queue_followup(
        self,
        report_id: str,
        raw_followup: Any,
        snapshot: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not isinstance(raw_followup, Mapping):
            return None
        question = self._bounded(raw_followup.get("question"), 1000)
        if not question:
            return None
        allowed_refs = {
            str(ref)
            for memory in snapshot.get("memories") or []
            if isinstance(memory, Mapping)
            for ref in [
                f"memory-version:{memory.get('currentVersionId')}",
                *(memory.get("sourceRefs") or []),
            ]
            if ref
        }
        source_refs = [
            str(ref)
            for ref in raw_followup.get("sourceRefs") or []
            if str(ref) in allowed_refs
        ]
        followup_id = new_id("meditation-followup")
        now = utc_now()
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE meditation_followups
                SET lifecycle = 'dismissed', resolved_at = ?
                WHERE lifecycle = 'queued'
                """,
                (now,),
            )
            connection.execute(
                """
                INSERT INTO meditation_followups(
                    id, report_id, question, rationale, source_refs_json,
                    lifecycle, target_session_id, created_at, presented_at,
                    resolved_at
                ) VALUES (?, ?, ?, ?, ?, 'queued', NULL, ?, NULL, NULL)
                """,
                (
                    followup_id,
                    report_id,
                    question,
                    self._bounded(raw_followup.get("rationale"), 2000),
                    canonical_json(source_refs),
                    now,
                ),
            )
        return {
            "id": followup_id,
            "question": question,
            "rationale": self._bounded(raw_followup.get("rationale"), 2000),
            "sourceRefs": source_refs,
            "lifecycle": "queued",
            "createdAt": now,
        }

    def _queued_followup(self) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM meditation_followups
                WHERE lifecycle = 'queued'
                ORDER BY created_at, id
                LIMIT 1
                """
            ).fetchone()
        return self._followup_dict(row) if row is not None else None

    def _report_for_background(self, background_run_id: str) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id
                FROM meditation_reports
                WHERE background_run_id = ?
                """,
                (background_run_id,),
            ).fetchone()
        if row is None:
            return None
        return next(
            (
                report
                for report in self.list_reports(limit=200)
                if report["id"] == str(row["id"])
            ),
            None,
        )

    def _fail_report(self, report_id: str, error: str) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE meditation_reports
                SET status = 'error', error = ?, completed_at = ?
                WHERE id = ?
                """,
                (error[:4000], utc_now(), report_id),
            )
            self._event(
                connection,
                "report_failed",
                report_id=report_id,
                metadata={"error": error[:4000]},
            )

    def _require_memory_version(
        self,
        memory_id: str | None,
        version_id: str | None,
        *,
        connection: Any,
    ) -> dict[str, Any]:
        if not memory_id or not version_id:
            raise ValueError("Memory operation requires exact target and version IDs.")
        memory = self._memory_snapshot_in_transaction(
            connection,
            str(memory_id),
        )
        if memory is None or str(memory["currentVersionId"]) != str(version_id):
            raise ValueError("Meditation operation targets a stale memory version.")
        return memory

    @staticmethod
    def _memory_snapshot_in_transaction(
        connection: Any,
        memory_id: str,
    ) -> dict[str, Any] | None:
        row = connection.execute(
            """
            SELECT item.*, version.content, version.confidence,
                   version.confidence_basis, version.claim_metadata_json,
                   version.created_by AS version_created_by,
                   version.created_at AS version_created_at
            FROM memory_items AS item
            JOIN memory_versions AS version
              ON version.id = item.current_version_id
            WHERE item.id = ? AND item.lifecycle != 'purged'
            """,
            (memory_id,),
        ).fetchone()
        if row is None:
            return None
        source_rows = connection.execute(
            """
            SELECT source_ref
            FROM memory_sources
            WHERE memory_version_id = ?
            ORDER BY source_ref
            """,
            (row["current_version_id"],),
        ).fetchall()
        scope_rows = connection.execute(
            """
            SELECT scope
            FROM memory_consent
            WHERE memory_id = ?
            ORDER BY scope
            """,
            (memory_id,),
        ).fetchall()
        review = connection.execute(
            """
            SELECT review_state, rationale, reviewed_by, created_at
            FROM memory_reviews
            WHERE memory_id = ? AND memory_version_id = ?
            ORDER BY created_at DESC, rowid DESC
            LIMIT 1
            """,
            (memory_id, row["current_version_id"]),
        ).fetchone()
        return {
            "id": str(row["id"]),
            "kind": str(row["kind"]),
            "subject": str(row["subject"]),
            "lifecycle": str(row["lifecycle"]),
            "importance": str(row["importance"]),
            "sensitivity": str(row["sensitivity"]),
            "content": str(row["content"]),
            "confidence": float(row["confidence"]),
            "confidenceBasis": str(row["confidence_basis"]),
            "claimMetadata": json.loads(
                str(row["claim_metadata_json"] or "{}")
            ),
            "currentVersionId": str(row["current_version_id"]),
            "reviewState": (
                str(review["review_state"]) if review is not None else "unreviewed"
            ),
            "reviewRationale": (
                str(review["rationale"]) if review is not None else None
            ),
            "reviewedBy": (
                str(review["reviewed_by"]) if review is not None else None
            ),
            "reviewedAt": (
                str(review["created_at"]) if review is not None else None
            ),
            "sourceRefs": [str(source["source_ref"]) for source in source_rows],
            "consentScopes": [str(scope["scope"]) for scope in scope_rows],
            "createdBy": str(row["version_created_by"]),
            "createdAt": str(row["version_created_at"]),
            "updatedAt": str(row["updated_at"]),
            "softDeletedAt": row["soft_deleted_at"],
        }

    def _memory_state(
        self,
        memory_id: str,
        *,
        connection: Any | None = None,
    ) -> dict[str, Any]:
        if connection is None:
            with self.database.connect() as owned_connection:
                return self._memory_state(
                    memory_id,
                    connection=owned_connection,
                )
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

    def _assert_memory_state(
        self,
        expected: dict[str, Any],
        *,
        connection: Any | None = None,
    ) -> None:
        memory_id = str(expected.get("id") or "")
        if not memory_id:
            raise ValueError("Meditation rollback receipt omitted memory state.")
        try:
            current = self._memory_state(
                memory_id,
                connection=connection,
            )
        except KeyError as error:
            raise ValueError(
                "Meditation rollback target no longer exists."
            ) from error
        if canonical_json(current) != canonical_json(expected):
            raise ValueError(
                f"Memory {memory_id} changed after Meditation; rollback is blocked."
            )

    def _assert_graph_review_state(
        self,
        expected: dict[str, Any],
        *,
        connection: Any,
    ) -> None:
        candidate_kind = str(expected.get("candidateKind") or "")
        candidate_id = str(expected.get("candidateId") or "")
        if not candidate_kind or not candidate_id:
            raise ValueError(
                "Meditation rollback receipt omitted graph review state."
            )
        try:
            current = self.graph._review_state_in_transaction(
                connection,
                candidate_kind,
                candidate_id,
            )
        except KeyError as error:
            raise ValueError(
                "Meditation graph rollback target no longer exists."
            ) from error
        if canonical_json(current) != canonical_json(expected):
            raise ValueError(
                f"Graph {candidate_kind} {candidate_id} changed after "
                "Meditation; rollback is blocked."
            )

    def _reactivate_memory(
        self,
        snapshot: dict[str, Any],
        *,
        restore: bool = False,
    ) -> None:
        with self.database.transaction() as connection:
            self._reactivate_memory_in_transaction(
                connection,
                snapshot,
                restore=restore,
            )

    def _reactivate_memory_in_transaction(
        self,
        connection: Any,
        snapshot: dict[str, Any],
        *,
        restore: bool = False,
    ) -> None:
        memory_id = str(snapshot["id"])
        version_id = str(snapshot["currentVersionId"])
        now = utc_now()
        exists = connection.execute(
            """
            SELECT 1
            FROM memory_versions
            WHERE id = ? AND memory_id = ?
            """,
            (version_id, memory_id),
        ).fetchone()
        if exists is None:
            raise ValueError("Rollback memory version no longer exists.")
        changed = connection.execute(
            """
            UPDATE memory_items
            SET kind = ?, subject = ?, importance = ?, sensitivity = ?,
                lifecycle = 'active', current_version_id = ?,
                updated_at = ?, soft_deleted_at = NULL
            WHERE id = ? AND lifecycle != 'purged'
            """,
            (
                snapshot["kind"],
                snapshot["subject"],
                snapshot["importance"],
                snapshot["sensitivity"],
                version_id,
                now,
                memory_id,
            ),
        ).rowcount
        if not changed:
            raise ValueError("Rollback memory is no longer retained.")
        connection.execute(
            "DELETE FROM memory_fts WHERE memory_id = ?",
            (memory_id,),
        )
        connection.execute(
            "INSERT INTO memory_fts(memory_id, content) VALUES (?, ?)",
            (memory_id, snapshot["content"]),
        )
        connection.execute(
            "DELETE FROM memory_consent WHERE memory_id = ?",
            (memory_id,),
        )
        scopes = [
            str(scope)
            for scope in snapshot.get("consentScopes") or DEFAULT_MEMORY_SCOPES
        ]
        connection.executemany(
            "INSERT INTO memory_consent(memory_id, scope) VALUES (?, ?)",
            [(memory_id, scope) for scope in scopes],
        )
        self.memories._event(
            connection,
            memory_id,
            "restored" if restore else "version_reactivated",
            "meditation_rollback",
            {"memoryVersionId": version_id},
        )

    def _validated_operation_source_refs(
        self,
        operation: Any,
        payload: dict[str, Any],
        fallback: str,
        *,
        connection: Any | None = None,
    ) -> list[str]:
        if connection is None:
            with self.database.connect() as owned_connection:
                return self._validated_operation_source_refs(
                    operation,
                    payload,
                    fallback,
                    connection=owned_connection,
                )
        row = connection.execute(
                """
                SELECT report.focal_snapshot_json
                FROM meditation_operations AS operation
                JOIN meditation_change_sets AS change_set
                  ON change_set.id = operation.change_set_id
                JOIN meditation_reports AS report
                  ON report.id = change_set.report_id
                WHERE operation.id = ?
                """,
                (operation["id"],),
            ).fetchone()
        if row is None:
            raise KeyError(str(operation["id"]))
        snapshot = self._json_object(row["focal_snapshot_json"])
        allowed: set[str] = set()
        for memory in snapshot.get("memories") or []:
            if not isinstance(memory, Mapping):
                continue
            if memory.get("currentVersionId"):
                allowed.add(f"memory-version:{memory['currentVersionId']}")
            allowed.update(
                str(value)
                for value in memory.get("sourceRefs") or []
                if str(value).strip()
            )
        for note in snapshot.get("reflectionNotes") or []:
            if isinstance(note, Mapping):
                allowed.update(
                    str(value)
                    for value in note.get("evidenceRefs") or []
                    if str(value).strip()
                )
        refs = payload.get("sourceRefs")
        supplied = (
            [str(value) for value in refs if str(value).strip()]
            if isinstance(refs, list)
            else []
        )
        unknown = set(supplied) - allowed
        if unknown:
            raise ValueError(
                "Meditation memory operation cited evidence outside its focal "
                "snapshot: " + ", ".join(sorted(unknown))
            )
        if not supplied:
            raise ValueError(
                "Meditation memory operation requires exact retained evidence."
            )
        return list(dict.fromkeys([*supplied, fallback]))

    @staticmethod
    def _consent_scopes(payload: dict[str, Any]) -> list[str]:
        scopes = payload.get("consentScopes")
        if scopes is None:
            return list(DEFAULT_MEMORY_SCOPES)
        if not isinstance(scopes, list):
            raise ValueError("Meditation consentScopes must be a list.")
        allowed = set(DEFAULT_MEMORY_SCOPES)
        normalized = list(dict.fromkeys(str(scope) for scope in scopes))
        unsupported = set(normalized) - allowed
        if unsupported:
            raise ValueError(
                "Meditation cannot grant unsupported consent scopes: "
                + ", ".join(sorted(unsupported))
            )
        if "store" not in normalized:
            raise ValueError("Retained memory requires the store consent scope.")
        return normalized

    @staticmethod
    def _sensitivity(value: Any) -> str:
        sensitivity = str(value or "normal")
        if sensitivity not in {"normal", "sensitive"}:
            raise ValueError("Memory sensitivity must be normal or sensitive.")
        return sensitivity

    def _flag_rollback_failure(
        self,
        change: Any,
        operations: list[Any],
        error: Exception,
        *,
        phase: str,
        operation_id: str | None = None,
    ) -> str:
        change_set_id = str(change["id"])
        now = utc_now()
        target_operation_id = operation_id or (
            str(operations[0]["id"]) if operations else None
        )
        with self.database.transaction() as connection:
            existing = connection.execute(
                """
                SELECT id
                FROM meditation_review_items
                WHERE change_set_id = ?
                ORDER BY created_at, id
                LIMIT 1
                """,
                (change_set_id,),
            ).fetchone()
            if existing is None:
                review_item_id = new_id("meditation-review")
                connection.execute(
                    """
                    INSERT INTO meditation_review_items(
                        id, change_set_id, operation_id, activation_policy,
                        urgency, status, summary, rationale, created_at,
                        decided_at
                    ) VALUES (?, ?, ?, 'apply_and_flag', 'urgent', 'pending',
                              ?, ?, ?, NULL)
                    """,
                    (
                        review_item_id,
                        change_set_id,
                        target_operation_id,
                        "Meditation rollback needs attention.",
                        str(error)[:4000],
                        now,
                    ),
                )
            else:
                review_item_id = str(existing["id"])
                connection.execute(
                    """
                    UPDATE meditation_review_items
                    SET operation_id = COALESCE(?, operation_id),
                        urgency = 'urgent', status = 'pending',
                        summary = ?, rationale = ?, decided_at = NULL
                    WHERE id = ?
                    """,
                    (
                        target_operation_id,
                        "Meditation rollback needs attention.",
                        str(error)[:4000],
                        review_item_id,
                    ),
                )
            connection.execute(
                """
                UPDATE meditation_change_sets
                SET status = 'applied_flagged'
                WHERE id = ?
                """,
                (change_set_id,),
            )
            if operation_id is not None:
                connection.execute(
                    """
                    UPDATE meditation_operations
                    SET error = ?
                    WHERE id = ?
                    """,
                    (str(error)[:4000], operation_id),
                )
            self._event(
                connection,
                "change_set_rollback_blocked",
                report_id=str(change["report_id"]),
                change_set_id=change_set_id,
                review_item_id=review_item_id,
                actor="lead_architect",
                metadata={"phase": phase, "error": str(error)[:4000]},
            )
        return review_item_id

    @staticmethod
    def _operation_summary(operation: Mapping[str, Any]) -> str:
        operation_type = str(operation.get("type") or "maintenance")
        target = str(operation.get("targetId") or "")
        return f"{operation_type.replace('_', ' ')}{f' · {target}' if target else ''}"

    @staticmethod
    def _followup_dict(row: Any) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "reportId": str(row["report_id"]),
            "question": str(row["question"]),
            "rationale": str(row["rationale"]),
            "sourceRefs": MeditationService._json_list(row["source_refs_json"]),
            "lifecycle": str(row["lifecycle"]),
            "targetSessionId": row["target_session_id"],
            "createdAt": str(row["created_at"]),
            "presentedAt": row["presented_at"],
            "resolvedAt": row["resolved_at"],
        }

    @staticmethod
    def _event(
        connection: Any,
        event_type: str,
        *,
        report_id: str | None = None,
        change_set_id: str | None = None,
        review_item_id: str | None = None,
        actor: str = "deepseek_meditation",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        connection.execute(
            """
            INSERT INTO meditation_events(
                id, report_id, change_set_id, review_item_id,
                event_type, actor, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id("meditation-event"),
                report_id,
                change_set_id,
                review_item_id,
                event_type,
                actor,
                canonical_json(dict(metadata or {})),
                utc_now(),
            ),
        )

    @staticmethod
    def _json_object(value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            return dict(value)
        if not value:
            return {}
        parsed = json.loads(str(value))
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _json_list(value: Any) -> list[Any]:
        if isinstance(value, list):
            return value
        if not value:
            return []
        parsed = json.loads(str(value))
        return parsed if isinstance(parsed, list) else []

    @staticmethod
    def _bounded(value: Any, limit: int) -> str:
        if not isinstance(value, str):
            return ""
        return value.strip()[:limit].rstrip()

    @staticmethod
    def _optional_text(value: Any) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip()
        return normalized or None
