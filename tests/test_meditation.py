from __future__ import annotations

import json
from typing import Any

import pytest

from maya.meditation import MeditationService
from maya.runtime import Runtime
from maya.util import canonical_json, new_id, utc_now


def _memory(runtime: Runtime, content: str) -> dict[str, Any]:
    memory_id = runtime.memories.create(
        kind="direct_fact",
        subject="user",
        content=content,
        importance="normal",
        confidence=1.0,
        confidence_basis="direct statement",
        source_refs=["test:meditation-evidence"],
    )
    return next(
        item for item in runtime.memories.list("active") if item["id"] == memory_id
    )


class _HierarchicalMeditationProvider:
    configured = True
    model = "deepseek-v4-flash"

    def __init__(self, *, link_first_last: bool = False) -> None:
        self.link_first_last = link_first_last
        self.calls: list[dict[str, Any]] = []
        self.all_versions: list[str] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        **_options: Any,
    ) -> dict[str, Any]:
        snapshot = json.loads(messages[-1]["content"])
        self.calls.append(snapshot)
        phase = snapshot["phase"]
        if phase == "claim_extraction":
            analyses = []
            for memory in snapshot["memories"]:
                version_id = str(memory["currentVersionId"])
                self.all_versions.append(version_id)
                analyses.append(
                    {
                        "memoryId": memory["id"],
                        "memoryVersionId": version_id,
                        "atomicity": "atomic",
                        "rationale": "The supplied statement is independently useful.",
                        "claims": [
                            {
                                "statement": memory["content"],
                                "claimType": "fact",
                                "subject": memory["subject"],
                                "temporalScope": "unspecified",
                                "entities": [],
                                "sourceRefs": memory["sourceRefs"],
                            }
                        ],
                    }
                )
            data = {"summary": "Extracted every supplied memory.", "memoryAnalyses": analyses}
        elif phase == "global_linkage":
            versions = [
                str(item["memoryVersionId"]) for item in snapshot["corpusIndex"]
            ]
            linked = {versions[0], versions[-1]} if self.link_first_last else set()
            dispositions = [
                {
                    "memoryVersionId": version_id,
                    "disposition": "flagged" if version_id in linked else "kept",
                    "rationale": (
                        "Requires joint evidence review."
                        if version_id in linked
                        else "No maintenance change is required."
                    ),
                }
                for version_id in versions
            ]
            clusters = []
            if linked:
                claim_ids = [
                    claim["claimId"]
                    for analysis in snapshot["claimAnalyses"]
                    if analysis["memoryVersionId"] in linked
                    for claim in analysis["claims"]
                ]
                clusters.append(
                    {
                        "clusterId": "cross-batch-link",
                        "purpose": "other",
                        "memoryVersionIds": [versions[0], versions[-1]],
                        "claimIds": claim_ids,
                        "requiresChange": True,
                        "rationale": "The globally visible claims need joint review.",
                    }
                )
            data = {
                "reflection": "I compared the complete extracted inventory.",
                "summary": "Completed global linkage.",
                "memoryDispositions": dispositions,
                "clusters": clusters,
                "followup": {"question": "", "rationale": "", "sourceRefs": []},
            }
        else:
            data = {
                "reflection": "I adjudicated the globally discovered group.",
                "summary": "No edit was ultimately required.",
                "focalDispositions": [
                    {
                        "memoryVersionId": memory["currentVersionId"],
                        "disposition": "kept",
                        "rationale": "Full evidence supports retaining this version.",
                    }
                    for memory in snapshot["memories"]
                ],
                "claimCoverage": [
                    {
                        "claimId": claim["claimId"],
                        "representation": "retained_atomic",
                        "targetMemoryId": analysis["memoryId"],
                        "operationKey": "",
                        "rationale": "The source already contains this atomic claim.",
                    }
                    for analysis in snapshot["claimAnalyses"]
                    for claim in analysis["claims"]
                ],
                "changes": [],
                "followup": {"question": "", "rationale": "", "sourceRefs": []},
            }
        return {
            "data": data,
            "provider": "DeepSeekProvider",
            "model": self.model,
            "requestId": f"request-{len(self.calls)}",
        }


class _RepairingMeditationProvider(_HierarchicalMeditationProvider):
    def __init__(self, *, repair_succeeds: bool) -> None:
        super().__init__(link_first_last=True)
        self.repair_succeeds = repair_succeeds

    @staticmethod
    def _valid_proposal(evidence: dict[str, Any]) -> dict[str, Any]:
        return {
            "reflection": "I corrected the proposal against the supplied contract.",
            "summary": "Corrected the invalid evidence proposal.",
            "focalDispositions": [
                {
                    "memoryVersionId": memory["currentVersionId"],
                    "disposition": "kept",
                    "rationale": "The atomic source remains its complete representation.",
                }
                for memory in evidence["memories"]
            ],
            "claimCoverage": [
                {
                    "claimId": claim["claimId"],
                    "representation": "retained_atomic",
                    "targetMemoryId": analysis["memoryId"],
                    "operationKey": "",
                    "rationale": "The source already contains this atomic claim.",
                }
                for analysis in evidence["claimAnalyses"]
                for claim in analysis["claims"]
            ],
            "changes": [],
            "followup": {"question": "", "rationale": "", "sourceRefs": []},
        }

    async def complete(
        self,
        messages: list[dict[str, Any]],
        **options: Any,
    ) -> dict[str, Any]:
        snapshot = json.loads(messages[-1]["content"])
        if snapshot["phase"] not in {"evidence_adjudication", "evidence_repair"}:
            return await super().complete(messages, **options)
        self.calls.append(snapshot)
        if snapshot["phase"] == "evidence_adjudication":
            data = self._valid_proposal(snapshot)
            data["claimCoverage"] = []
        else:
            repairs = []
            if self.repair_succeeds:
                repairs = [
                    {
                        "group": group["group"],
                        "correctionRationale": (
                            "Restored complete claim coverage for the group."
                        ),
                        "proposal": self._valid_proposal(group["evidence"]),
                    }
                    for group in snapshot["repairGroups"]
                ]
            data = {"repairs": repairs}
        return {
            "data": data,
            "provider": "DeepSeekProvider",
            "model": self.model,
            "requestId": f"request-{len(self.calls)}",
        }


@pytest.mark.asyncio
async def test_meditation_extracts_in_batches_then_links_globally(
    runtime: Runtime,
) -> None:
    memories = [
        _memory(runtime, f"Independent retained detail {index}.")
        for index in range(13)
    ]
    provider = _HierarchicalMeditationProvider(link_first_last=True)
    runtime.meditation.provider = provider

    result = await runtime.meditation.run()

    assert result["outcome"] == "complete"
    extraction_calls = [
        call for call in provider.calls if call["phase"] == "claim_extraction"
    ]
    assert len(extraction_calls) > 1
    assert all(1 <= len(call["memories"]) <= 12 for call in extraction_calls)
    linkage_call = next(
        call for call in provider.calls if call["phase"] == "global_linkage"
    )
    assert len(linkage_call["corpusIndex"]) == sum(
        len(call["memories"]) for call in extraction_calls
    )
    evidence_call = next(
        call for call in provider.calls if call["phase"] == "evidence_adjudication"
    )
    assert {
        memory["currentVersionId"] for memory in evidence_call["memories"]
    } == {
        linkage_call["corpusIndex"][0]["memoryVersionId"],
        linkage_call["corpusIndex"][-1]["memoryVersionId"],
    }
    current = {
        memory["currentVersionId"]: memory
        for memory in runtime.memories.list("active")
    }
    assert all(
        current[memory["currentVersionId"]]["hygieneTread"] == 1
        for memory in memories
    )


@pytest.mark.asyncio
async def test_meditation_repairs_invalid_groups_in_one_final_sweep(
    runtime: Runtime,
) -> None:
    memories = [
        _memory(runtime, "The synthetic catalog is stored in the blue wing."),
        _memory(runtime, "The synthetic catalog indexes books."),
    ]
    provider = _RepairingMeditationProvider(repair_succeeds=True)
    runtime.meditation.provider = provider

    result = await runtime.meditation.run()

    assert result["outcome"] == "complete"
    repair_calls = [
        call for call in provider.calls if call["phase"] == "evidence_repair"
    ]
    assert len(repair_calls) == 1
    evidence_receipt = next(
        batch
        for batch in result["batches"]
        if batch["phase"] == "evidence_adjudication"
    )
    repair_receipt = next(
        batch
        for batch in result["batches"]
        if batch["phase"] == "evidence_repair"
    )
    assert evidence_receipt["status"] == "complete"
    assert evidence_receipt["classification"] == "repaired"
    assert evidence_receipt["repair"]["initialClassification"] == "proposal_invalid"
    assert evidence_receipt["repair"]["outcome"] == "repaired"
    assert repair_receipt["status"] == "complete"
    assert repair_receipt["repairedGroupCount"] == 1
    current = {memory["id"]: memory for memory in runtime.memories.list("active")}
    assert all(current[memory["id"]]["hygieneTread"] == 1 for memory in memories)


@pytest.mark.asyncio
async def test_meditation_reports_unresolved_when_final_repair_omits_group(
    runtime: Runtime,
) -> None:
    _memory(runtime, "The synthetic catalog is stored in the blue wing.")
    _memory(runtime, "The synthetic catalog indexes books.")
    provider = _RepairingMeditationProvider(repair_succeeds=False)
    runtime.meditation.provider = provider

    result = await runtime.meditation.run()

    assert result["outcome"] == "partial"
    assert result["reason"] == "meditation_groups_incomplete"
    assert result["failedBatchCount"] == 1
    assert result["unresolvedBatchCount"] == 1
    evidence_receipt = next(
        batch
        for batch in result["batches"]
        if batch["phase"] == "evidence_adjudication"
    )
    assert evidence_receipt["status"] == "unresolved"
    assert evidence_receipt["classification"] == "proposal_unresolved"
    assert evidence_receipt["repair"]["outcome"] == "missing"
    assert result["changeSetIds"] == []


def test_meditation_compound_action_window_is_deterministic() -> None:
    analyses = [
        {
            "memoryVersionId": f"version-{index}",
            "atomicity": "compound",
        }
        for index in range(13)
    ]
    dispositions = [
        {
            "memoryVersionId": f"version-{index}",
            "disposition": "revised" if index < 12 else "deferred",
            "rationale": "Process now." if index < 12 else "Process next run.",
        }
        for index in range(13)
    ]

    result = MeditationService._validated_global_dispositions(
        {f"version-{index}" for index in range(13)},
        dispositions,
        analyses=analyses,
    )
    assert result[-1]["disposition"] == "deferred"

    dispositions[-1]["disposition"] = "kept"
    with pytest.raises(ValueError, match="compound memories kept"):
        MeditationService._validated_global_dispositions(
            {f"version-{index}" for index in range(13)},
            dispositions,
            analyses=analyses,
        )


def _change_set(
    runtime: Runtime,
    memory: dict[str, Any],
    *,
    content: str,
) -> str:
    report_id = new_id("meditation-report")
    now = utc_now()
    snapshot = {
        "memories": [memory],
        "reflectionNotes": [],
    }
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            INSERT INTO meditation_reports(
                id, background_run_id, status, focal_snapshot_json,
                reflection, change_digest_json, provider, model, error,
                created_at, completed_at
            ) VALUES (?, NULL, 'draft', ?, '', '{}', 'deepseek', 'test',
                      NULL, ?, NULL)
            """,
            (report_id, canonical_json(snapshot), now),
        )
    return runtime.meditation._persist_changes(
        report_id,
        [
            {
                "disposition": "apply_and_flag",
                "urgency": "important",
                "rationale": "Exercise exact reversible maintenance.",
                "operations": [
                    {
                        "type": "memory_update",
                        "targetType": "memory",
                        "targetId": memory["id"],
                        "expectedVersionId": memory["currentVersionId"],
                        "payload": {
                            "changes": {"content": content},
                            "sourceRefs": [
                                f"memory-version:{memory['currentVersionId']}"
                            ],
                        },
                    }
                ],
            }
        ],
        background_run_id=None,
    )[0]


def test_meditation_rollback_is_exact_and_memory_can_evolve(
    runtime: Runtime,
) -> None:
    original = _memory(runtime, "The synthetic catalog is stored in the blue wing.")
    change_set_id = _change_set(
        runtime,
        original,
        content="The synthetic catalog is stored in the center of the blue wing.",
    )

    applied = runtime.meditation._advance_change_set(change_set_id)
    rolled_back = runtime.meditation._rollback_change_set(change_set_id)
    runtime.memories.update(
        original["id"],
        changes={"content": "The synthetic catalog is currently stored near shelf B."},
        source_refs=["test:post-rollback-update"],
    )

    current = next(
        item
        for item in runtime.memories.list("active")
        if item["id"] == original["id"]
    )
    assert applied["status"] == "applied_flagged"
    assert rolled_back["status"] == "rolled_back"
    assert current["content"] == "The synthetic catalog is currently stored near shelf B."
    with runtime.database.connect() as connection:
        version_numbers = connection.execute(
            """
            SELECT version_no
            FROM memory_versions
            WHERE memory_id = ?
            ORDER BY version_no
            """,
            (original["id"],),
        ).fetchall()
    assert [int(row["version_no"]) for row in version_numbers] == [1, 2, 3]


def test_meditation_rollback_will_not_overwrite_a_later_edit(
    runtime: Runtime,
) -> None:
    original = _memory(runtime, "The synthetic catalog indexes books.")
    change_set_id = _change_set(
        runtime,
        original,
        content="The synthetic catalog is a book index.",
    )
    runtime.meditation._advance_change_set(change_set_id)
    runtime.memories.update(
        original["id"],
        changes={"content": "The synthetic catalog currently indexes illustrated books."},
        source_refs=["test:later-valid-edit"],
    )

    outcome = runtime.meditation._rollback_change_set(change_set_id)
    current = next(
        item
        for item in runtime.memories.list("active")
        if item["id"] == original["id"]
    )

    assert outcome["status"] == "applied_flagged"
    assert outcome["rollback"] == "blocked"
    assert current["content"] == "The synthetic catalog currently indexes illustrated books."
    assert any(
        item["changeSetId"] == change_set_id
        and item["urgent"]
        and item["state"] == "pending"
        for item in runtime.meditation.list_review_items()
    )


def test_meditation_multi_operation_failure_is_atomic(
    runtime: Runtime,
) -> None:
    first = _memory(runtime, "The synthetic catalog is stored in the blue wing.")
    second = _memory(runtime, "The synthetic catalog indexes books.")
    report_id = new_id("meditation-report")
    now = utc_now()
    snapshot = {
        "memories": [first, second],
        "reflectionNotes": [],
    }
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            INSERT INTO meditation_reports(
                id, background_run_id, status, focal_snapshot_json,
                reflection, change_digest_json, provider, model, error,
                created_at, completed_at
            ) VALUES (?, NULL, 'draft', ?, '', '{}', 'deepseek', 'test',
                      NULL, ?, NULL)
            """,
            (report_id, canonical_json(snapshot), now),
        )
    change_set_id = runtime.meditation._persist_changes(
        report_id,
        [
            {
                "disposition": "apply_and_flag",
                "urgency": "important",
                "rationale": "The second operation deliberately fails.",
                "operations": [
                    {
                        "type": "memory_update",
                        "targetType": "memory",
                        "targetId": first["id"],
                        "expectedVersionId": first["currentVersionId"],
                        "payload": {
                            "changes": {
                                "content": "The synthetic catalog is stored in the center of the blue wing."
                            },
                            "sourceRefs": [
                                f"memory-version:{first['currentVersionId']}"
                            ],
                        },
                    },
                    {
                        "type": "memory_update",
                        "targetType": "memory",
                        "targetId": second["id"],
                        "expectedVersionId": second["currentVersionId"],
                        "payload": {
                            "changes": {"content": ""},
                            "sourceRefs": [
                                f"memory-version:{second['currentVersionId']}"
                            ],
                        },
                    },
                ],
            }
        ],
        background_run_id=None,
    )[0]

    outcome = runtime.meditation._advance_change_set(change_set_id)

    active = {
        str(memory["id"]): memory
        for memory in runtime.memories.list("active")
        if memory["id"] in {first["id"], second["id"]}
    }
    assert outcome["status"] == "failed"
    assert outcome["atomic"] is True
    assert active[first["id"]]["content"] == first["content"]
    assert active[second["id"]]["content"] == second["content"]
    with runtime.database.connect() as connection:
        version_counts = {
            str(row["memory_id"]): int(row["version_count"])
            for row in connection.execute(
                """
                SELECT memory_id, COUNT(*) AS version_count
                FROM memory_versions
                WHERE memory_id IN (?, ?)
                GROUP BY memory_id
                """,
                (first["id"], second["id"]),
            ).fetchall()
        }
        change = connection.execute(
            """
            SELECT status, inverse_json
            FROM meditation_change_sets
            WHERE id = ?
            """,
            (change_set_id,),
        ).fetchone()
        operations = connection.execute(
            """
            SELECT status, inverse_json, applied_at
            FROM meditation_operations
            WHERE change_set_id = ?
            ORDER BY ordinal
            """,
            (change_set_id,),
        ).fetchall()
        applied_events = connection.execute(
            """
            SELECT COUNT(*)
            FROM meditation_events
            WHERE change_set_id = ? AND event_type = 'change_set_applied'
            """,
            (change_set_id,),
        ).fetchone()[0]
        review_states = [
            str(row["status"])
            for row in connection.execute(
                """
                SELECT status
                FROM meditation_review_items
                WHERE change_set_id = ?
                """,
                (change_set_id,),
            ).fetchall()
        ]

    assert version_counts == {first["id"]: 1, second["id"]: 1}
    assert change is not None
    assert str(change["status"]) == "failed"
    assert str(change["inverse_json"]) == "[]"
    assert all(str(operation["status"]) == "failed" for operation in operations)
    assert all(str(operation["inverse_json"]) == "{}" for operation in operations)
    assert all(operation["applied_at"] is None for operation in operations)
    assert int(applied_events) == 0
    assert review_states == ["stale"]
    assert all(
        item["changeSetId"] != change_set_id
        for item in runtime.meditation.list_review_items()
    )


def test_meditation_atomizes_episode_as_grouped_replacement_and_projections(
    runtime: Runtime,
) -> None:
    memory_id = runtime.memories.create(
        kind="episodic",
        subject="synthetic catalog reindex",
        content=(
            "The synthetic catalog was reindexed in March 2040 "
            "and is stored in the blue wing."
        ),
        importance="high-impact",
        confidence=0.95,
        confidence_basis="direct user account",
        source_refs=["test:meditation-evidence"],
    )
    original = next(
        item
        for item in runtime.memories.list("active")
        if item["id"] == memory_id
    )
    event_claim_id = f"{original['currentVersionId']}:claim:1"
    location_claim_id = f"{original['currentVersionId']}:claim:2"
    analysis = {
        "memoryId": memory_id,
        "memoryVersionId": original["currentVersionId"],
        "kind": "episodic",
        "atomicity": "compound",
        "rationale": "The location can change independently of the reindex event.",
        "claims": [
            {
                "claimId": event_claim_id,
                "memoryId": memory_id,
                "memoryVersionId": original["currentVersionId"],
                "statement": "The synthetic catalog was reindexed in March 2040.",
                "claimType": "event",
                "subject": "user",
                "temporalScope": "March 2040",
                "entities": [],
                "sourceRefs": ["test:meditation-evidence"],
            },
            {
                "claimId": location_claim_id,
                "memoryId": memory_id,
                "memoryVersionId": original["currentVersionId"],
                "statement": "The synthetic catalog is stored in the blue wing.",
                "claimType": "fact",
                "subject": "user",
                "temporalScope": "current",
                "entities": ["blue wing"],
                "sourceRefs": ["test:meditation-evidence"],
            },
        ],
    }
    snapshot = {
        "memories": [original],
        "claimAnalyses": [analysis],
        "corpusIndex": [
            {
                "memoryId": memory_id,
                "memoryVersionId": original["currentVersionId"],
                "kind": "episodic",
            }
        ],
        "reflectionNotes": [],
    }
    changes = [
        {
            "disposition": "apply_and_flag",
            "urgency": "important",
            "rationale": "Replace the compound episode and project its location fact.",
            "operations": [
                {
                    "type": "memory_update",
                    "targetType": "memory",
                    "targetId": memory_id,
                    "expectedVersionId": original["currentVersionId"],
                    "payload": {
                        "claimIds": [event_claim_id],
                        "changes": {
                            "content": "The synthetic catalog was reindexed in March 2040."
                        },
                        "sourceRefs": ["test:meditation-evidence"],
                    },
                    "summary": "Keep a concise reindex episode and project its facts.",
                },
                {
                    "type": "memory_create",
                    "targetType": "memory",
                    "targetId": None,
                    "expectedVersionId": None,
                    "payload": {
                        "operationKey": "project-user-location",
                        "claimIds": [location_claim_id],
                        "sourceMemoryId": memory_id,
                        "content": "The synthetic catalog is stored in the blue wing.",
                    },
                    "summary": "Project the user's location as an atomic memory.",
                },
            ],
        }
    ]
    coverage = [
        {
            "claimId": event_claim_id,
            "representation": "retained_in_replacement",
            "targetMemoryId": memory_id,
            "operationKey": "",
            "rationale": "The concise episode retains the reindex event.",
        },
        {
            "claimId": location_claim_id,
            "representation": "projected_atomic",
            "targetMemoryId": "",
            "operationKey": "project-user-location",
            "rationale": "Location has an independent lifecycle.",
        },
    ]

    runtime.meditation._validate_group_changes(
        changes,
        {memory_id},
        snapshot=snapshot,
        claim_coverage=coverage,
    )
    projection_payload = changes[0]["operations"][1]["payload"]
    assert projection_payload["kind"] == "semantic"
    assert projection_payload["claimMetadata"]["atomization"] == {
        "representation": "projected_atomic",
        "sourceMemoryId": memory_id,
        "sourceMemoryVersionId": original["currentVersionId"],
        "claimIds": [location_claim_id],
        "operationKey": "project-user-location",
        "claimType": "fact",
        "temporalScope": "current",
    }

    report_id = new_id("meditation-report")
    now = utc_now()
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            INSERT INTO meditation_reports(
                id, background_run_id, status, focal_snapshot_json,
                reflection, change_digest_json, provider, model, error,
                created_at, completed_at
            ) VALUES (?, NULL, 'draft', ?, '', '{}', 'deepseek', 'test',
                      NULL, ?, NULL)
            """,
            (report_id, canonical_json(snapshot), now),
        )
    change_set_id = runtime.meditation._persist_changes(
        report_id,
        changes,
        background_run_id=None,
    )[0]
    outcome = runtime.meditation._advance_change_set(change_set_id)

    active = runtime.memories.list("active")
    current_episode = next(item for item in active if item["id"] == memory_id)
    projected = next(
        item for item in active if item["content"] == "The synthetic catalog is stored in the blue wing."
    )
    assert outcome["status"] == "applied_flagged"
    assert current_episode["content"] == (
        "The synthetic catalog was reindexed in March 2040."
    )
    assert current_episode["currentVersionId"] != original["currentVersionId"]
    assert projected["kind"] == "semantic"
    assert projected["claimMetadata"]["atomization"]["sourceMemoryId"] == memory_id
    reviews = [
        item
        for item in runtime.meditation.list_review_items()
        if item["changeSetId"] == change_set_id
    ]
    assert len(reviews) == 1


def test_meditation_rejects_destructive_split_of_compound_episode(
    runtime: Runtime,
) -> None:
    memory_id = runtime.memories.create(
        kind="episodic",
        subject="synthetic catalog reindex",
        content="The synthetic catalog was reindexed and is stored in the blue wing.",
        importance="normal",
        confidence=1.0,
        confidence_basis="direct statement",
        source_refs=["test:meditation-evidence"],
    )
    original = next(
        item
        for item in runtime.memories.list("active")
        if item["id"] == memory_id
    )
    claim_ids = [
        f"{original['currentVersionId']}:claim:1",
        f"{original['currentVersionId']}:claim:2",
    ]
    snapshot = {
        "memories": [original],
        "claimAnalyses": [
            {
                "memoryId": memory_id,
                "memoryVersionId": original["currentVersionId"],
                "kind": "episodic",
                "atomicity": "compound",
                "claims": [
                    {
                        "claimId": claim_ids[0],
                        "statement": "The synthetic catalog was reindexed.",
                        "claimType": "event",
                        "sourceRefs": ["test:meditation-evidence"],
                    },
                    {
                        "claimId": claim_ids[1],
                        "statement": "The synthetic catalog is stored in the blue wing.",
                        "claimType": "fact",
                        "sourceRefs": ["test:meditation-evidence"],
                    },
                ],
            }
        ],
        "corpusIndex": [{"memoryId": memory_id}],
    }
    changes = [
        {
            "operations": [
                {
                    "type": "memory_split",
                    "targetId": memory_id,
                    "payload": {
                        "children": [
                            {
                                "operationKey": "event",
                                "claimIds": [claim_ids[0]],
                                "content": "The synthetic catalog was reindexed.",
                            },
                            {
                                "operationKey": "location",
                                "claimIds": [claim_ids[1]],
                                "content": "The synthetic catalog is stored in the blue wing.",
                            },
                        ]
                    },
                }
            ]
        }
    ]

    with pytest.raises(ValueError, match="concise replacement"):
        runtime.meditation._validate_group_changes(
            changes,
            {memory_id},
            snapshot=snapshot,
            claim_coverage=[],
        )


def test_graph_adjudication_is_receipted_and_rolls_back_in_dependency_order(
    runtime: Runtime,
) -> None:
    memory = _memory(runtime, "The synthetic librarian prefers numbered catalog labels.")
    runtime.memories.review(
        memory["id"],
        review_state="accepted",
        rationale="The retained direct statement supports this preference.",
        reviewed_by="test",
        source_ref="test",
        expected_version_id=memory["currentVersionId"],
    )
    memory_node = next(
        node
        for node in runtime.memory_graph.snapshot(limit=500)["nodes"]
        if node.get("memoryId") == memory["id"]
    )
    evidence_ref = f"memory-version:{memory['currentVersionId']}"
    entity = runtime.memory_graph.create_entity_candidate(
        label="Catalog labels",
        description="A catalog format preferred by the synthetic librarian.",
        confidence=0.9,
        source_refs=[evidence_ref],
    )
    alias = runtime.memory_graph.create_alias_candidate(
        entity_node_id=entity["id"],
        alias="Labels",
        alias_kind="abbreviation",
        confidence=0.85,
        source_refs=[evidence_ref],
    )
    edge = runtime.memory_graph.create_edge_candidate(
        source_node_id=memory_node["id"],
        target_node_id=entity["id"],
        relation_type="about",
        rationale="The preference memory is about catalog labels.",
        confidence=0.9,
        source_refs=[evidence_ref],
    )

    # Deliberately pass reverse dependency order. The governed receipt normalizes
    # application to entity -> alias -> edge and rollback reverses that ordering.
    outcome = runtime.meditation.apply_graph_reviews(
        background_run_id="test-background-graph-review",
        decisions=[
            {
                "candidateKind": "edge",
                "candidateId": edge["id"],
                "candidateVersionId": edge["currentVersionId"],
                "reviewState": "accepted",
                "rationale": "The exact memory evidence supports this relation.",
                "evidenceRefs": [evidence_ref],
                "candidate": edge,
            },
            {
                "candidateKind": "alias",
                "candidateId": alias["id"],
                "candidateVersionId": alias["currentVersionId"],
                "reviewState": "accepted",
                "rationale": "The exact memory evidence supports this alias.",
                "evidenceRefs": [evidence_ref],
                "candidate": alias,
            },
            {
                "candidateKind": "entity",
                "candidateId": entity["id"],
                "candidateVersionId": entity["currentVersionId"],
                "reviewState": "accepted",
                "rationale": "The exact memory evidence supports this entity.",
                "evidenceRefs": [evidence_ref],
                "candidate": entity,
            },
        ],
    )

    assert outcome["outcome"] == "applied"
    change_set_id = str(outcome["changeSetId"])
    assert runtime.memory_graph.get_node(entity["id"])["reviewState"] == "accepted"
    assert runtime.memory_graph.get_alias(alias["id"])["reviewState"] == "accepted"
    assert runtime.memory_graph.get_edge(edge["id"])["reviewState"] == "accepted"
    recent = runtime.meditation.list_recent_changes()
    assert any(
        item["id"] == change_set_id
        and item["action"]["type"] == "graph_entity_review"
        and item["canRollback"]
        for item in recent
    )

    rolled_back = runtime.meditation.decide(
        change_set_id,
        decision="rollback",
        rationale="Restore the exact pre-adjudication graph state.",
    )

    assert rolled_back["outcome"]["status"] == "rolled_back"
    for record in (
        runtime.memory_graph.get_node(entity["id"]),
        runtime.memory_graph.get_alias(alias["id"]),
        runtime.memory_graph.get_edge(edge["id"]),
    ):
        assert record["reviewState"] == "unreviewed"
        assert record["lifecycle"] == "candidate"
    with runtime.database.connect() as connection:
        operation_states = connection.execute(
            """
            SELECT operation_type, status
            FROM meditation_operations
            WHERE change_set_id = ?
            ORDER BY ordinal
            """,
            (change_set_id,),
        ).fetchall()
    assert [
        (str(row["operation_type"]), str(row["status"]))
        for row in operation_states
    ] == [
        ("graph_entity_review", "rolled_back"),
        ("graph_alias_review", "rolled_back"),
        ("graph_edge_review", "rolled_back"),
    ]


def test_graph_adjudication_rollback_will_not_overwrite_a_later_review(
    runtime: Runtime,
) -> None:
    memory = _memory(runtime, "The synthetic librarian values alphabetically ordered shelf labels.")
    runtime.memories.review(
        memory["id"],
        review_state="accepted",
        rationale="The direct retained statement supports this preference.",
        reviewed_by="test",
        source_ref="test",
        expected_version_id=memory["currentVersionId"],
    )
    evidence_ref = f"memory-version:{memory['currentVersionId']}"
    entity = runtime.memory_graph.create_entity_candidate(
        label="Reversible maintenance",
        description="A shelf-label property valued by the synthetic librarian.",
        confidence=0.9,
        source_refs=[evidence_ref],
    )
    outcome = runtime.meditation.apply_graph_reviews(
        background_run_id="test-background-graph-poststate",
        decisions=[
            {
                "candidateKind": "entity",
                "candidateId": entity["id"],
                "candidateVersionId": entity["currentVersionId"],
                "reviewState": "accepted",
                "rationale": "The exact evidence supports this entity.",
                "evidenceRefs": [evidence_ref],
                "candidate": entity,
            }
        ],
    )
    runtime.memory_graph.review_node(
        entity["id"],
        review_state="disputed",
        rationale="A later independent review disputes this interpretation.",
        expected_version_id=entity["currentVersionId"],
    )

    rollback = runtime.meditation.decide(
        str(outcome["changeSetId"]),
        decision="rollback",
        rationale="Attempt an exact rollback.",
    )

    assert rollback["outcome"]["rollback"] == "blocked"
    assert runtime.memory_graph.get_node(entity["id"])["reviewState"] == "disputed"
