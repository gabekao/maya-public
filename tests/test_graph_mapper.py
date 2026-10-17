from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from maya.db import Database
from maya.graph import MemoryGraphService
from maya.graph_mapper import MemoryGraphMapper
from maya.memory import MemoryService


def _create_memory(
    memories: MemoryService,
    content: str,
    *,
    accepted: bool,
    consent_scopes: list[str] | None = None,
) -> dict[str, Any]:
    memory_id = memories.create(
        kind="semantic",
        subject="mapping test",
        content=content,
        importance="normal",
        confidence=0.9,
        confidence_basis="mapper_test",
        source_refs=[f"test:{content}"],
        consent_scopes=consent_scopes,
    )
    memory = next(
        item for item in memories.list("active") if item["id"] == memory_id
    )
    if accepted:
        memories.review(
            memory_id,
            review_state="accepted",
            rationale="Eligible exact-version evidence for mapping.",
            reviewed_by="test",
            source_ref="test:mapper-review",
            expected_version_id=memory["currentVersionId"],
        )
        memory = next(
            item for item in memories.list("active") if item["id"] == memory_id
        )
    return memory


@pytest.mark.asyncio
async def test_mapper_makes_one_governed_call_and_only_stages_valid_edges(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "mapper.db")
    database.initialize()
    memories = MemoryService(database)
    graph = MemoryGraphService(database)
    first = _create_memory(
        memories,
        "A concrete decision was supported by a cited project constraint.",
        accepted=True,
    )
    second = _create_memory(
        memories,
        "The project constraint explains why that concrete decision was chosen.",
        accepted=True,
    )
    unreviewed = _create_memory(
        memories,
        "This unreviewed memory must not enter the mapping corpus.",
        accepted=False,
    )
    non_disclosable = _create_memory(
        memories,
        "This accepted but non-disclosable memory must remain local.",
        accepted=True,
        consent_scopes=["store", "retrieve", "self_revision_evidence"],
    )
    accepted_entity = graph.create_entity_candidate(
        label="Accepted mapping entity",
        description="A governed entity that may be reused during mapping.",
        confidence=0.9,
        source_refs=[f"memory-version:{first['currentVersionId']}"],
    )
    accepted_entity = graph.review_node(
        accepted_entity["id"],
        review_state="accepted",
        rationale="This entity is supported and may enter an external prompt.",
        expected_version_id=accepted_entity["currentVersionId"],
    )
    accepted_alias = graph.create_alias_candidate(
        entity_node_id=accepted_entity["id"],
        alias="Accepted alternate name",
        alias_kind="name",
        confidence=0.85,
        source_refs=[f"memory-version:{first['currentVersionId']}"],
    )
    accepted_alias = graph.review_alias(
        accepted_alias["id"],
        review_state="accepted",
        rationale="This alternate name is supported by exact evidence.",
        expected_version_id=accepted_alias["currentVersionId"],
    )
    rejected_entity = graph.create_entity_candidate(
        label="Rejected mapping entity",
        description="This rejected interpretation must stay out of prompts.",
        confidence=0.4,
        source_refs=[f"memory-version:{second['currentVersionId']}"],
    )
    rejected_entity = graph.review_node(
        rejected_entity["id"],
        review_state="rejected",
        rationale="This interpretation is not supported strongly enough.",
        expected_version_id=rejected_entity["currentVersionId"],
    )
    rejected_alias = graph.create_alias_candidate(
        entity_node_id=accepted_entity["id"],
        alias="Rejected alternate name",
        alias_kind="name",
        confidence=0.4,
        source_refs=[f"memory-version:{second['currentVersionId']}"],
    )
    rejected_alias = graph.review_alias(
        rejected_alias["id"],
        review_state="rejected",
        rationale="This alternate name is not a valid reference.",
        expected_version_id=rejected_alias["currentVersionId"],
    )
    local_only_entity = graph.create_entity_candidate(
        label="Local-only mapping entity",
        description="This accepted entity lacks external-prompt consent.",
        confidence=0.9,
        source_refs=[
            f"memory-version:{non_disclosable['currentVersionId']}"
        ],
    )
    local_only_entity = graph.review_node(
        local_only_entity["id"],
        review_state="accepted",
        rationale="This remains accepted local provenance only.",
        expected_version_id=local_only_entity["currentVersionId"],
    )

    class BrainStub:
        supports_usage_context = True
        supports_json_generation_options = True
        supports_json_streaming = True

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def complete_json(
            self,
            messages: list[dict[str, Any]],
            schema_hint: dict[str, Any] | None = None,
            usage_context: dict[str, Any] | None = None,
            reasoning: dict[str, Any] | None = None,
            max_output_tokens: int | None = None,
            request_timeout_seconds: float | None = None,
            stream_response: bool = False,
        ) -> dict[str, Any]:
            self.calls.append(
                {
                    "messages": messages,
                    "schemaHint": schema_hint,
                    "usageContext": usage_context,
                    "reasoning": reasoning,
                    "maxOutputTokens": max_output_tokens,
                    "requestTimeoutSeconds": request_timeout_seconds,
                    "streamResponse": stream_response,
                }
            )
            return {
                "edges": [
                    {
                        "sourceMemoryId": first["id"],
                        "sourceMemoryVersionId": first["currentVersionId"],
                        "targetMemoryId": second["id"],
                        "targetMemoryVersionId": second["currentVersionId"],
                        "relationType": "supports",
                        "rationale": (
                            "The first record supplies the concrete constraint "
                            "that supports the decision in the second."
                        ),
                        "confidence": 0.84,
                    },
                    {
                        "sourceMemoryId": first["id"],
                        "sourceMemoryVersionId": first["currentVersionId"],
                        "targetMemoryId": second["id"],
                        "targetMemoryVersionId": second["currentVersionId"],
                        "relationType": "about",
                        "rationale": "Both records concern the same broad project.",
                        "confidence": 0.9,
                    },
                    {
                        "sourceMemoryId": first["id"],
                        "sourceMemoryVersionId": "stale-version",
                        "targetMemoryId": second["id"],
                        "targetMemoryVersionId": second["currentVersionId"],
                        "relationType": "elaborates",
                        "rationale": "This proposal deliberately cites a stale version.",
                        "confidence": 0.7,
                    },
                ]
            }

    brain = BrainStub()
    mapper = MemoryGraphMapper(memories, graph, brain)
    result = await mapper.map_corpus()

    assert len(brain.calls) == 1
    call = brain.calls[0]
    system_prompt = call["messages"][0]["content"]
    assert "Do not propose ABOUT links" in system_prompt
    assert "Do not create a broad user-node or Maya-node fanout" in system_prompt
    assert "beyond lexical similarity" in system_prompt
    assert call["usageContext"] == {
        "mapping_run_id": result["mappingRunId"],
        "operation_id": result["disclosureId"],
        "purpose": "memory_graph_mapping",
    }
    assert call["reasoning"] == {"type": "enabled"}
    assert call["maxOutputTokens"] is None
    assert call["requestTimeoutSeconds"] == 900
    assert call["streamResponse"] is True
    corpus = json.loads(
        call["messages"][1]["content"].split("\n", 1)[1]
    )
    assert {item["memoryId"] for item in corpus} == {
        first["id"],
        second["id"],
    }
    assert unreviewed["id"] not in {item["memoryId"] for item in corpus}
    assert non_disclosable["id"] not in {item["memoryId"] for item in corpus}
    prompt_catalog = json.loads(
        call["messages"][2]["content"].split("\n", 1)[1]
    )
    assert {item["id"] for item in prompt_catalog["entities"]} == {
        accepted_entity["id"]
    }
    assert {item["id"] for item in prompt_catalog["aliases"]} == {
        accepted_alias["id"]
    }
    assert rejected_entity["id"] not in {
        item["id"] for item in prompt_catalog["entities"]
    }
    assert local_only_entity["id"] not in {
        item["id"] for item in prompt_catalog["entities"]
    }
    assert rejected_alias["id"] not in {
        item["id"] for item in prompt_catalog["aliases"]
    }

    assert result["eligibleMemoryCount"] == 2
    assert result["providerProposalCount"] == 3
    assert result["createdCandidateCount"] == 1
    assert result["autoAcceptedCount"] == 0
    assert [item["reason"] for item in result["skipped"]] == [
        "relation_not_allowed",
        "provider_version_mismatch",
    ]
    candidate = result["createdCandidates"][0]
    assert candidate["relationType"] == "supports"
    assert candidate["lifecycle"] == "candidate"
    assert candidate["reviewState"] == "unreviewed"
    assert candidate["retrievalEligible"] is False
    with database.connect() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM memory_graph_retrieval_edges"
        ).fetchone()[0] == 0
        disclosure = connection.execute(
            """
            SELECT purpose, memory_ids_json, source_ids_json
            FROM external_disclosures
            WHERE id = ?
            """,
            (result["disclosureId"],),
        ).fetchone()
    assert disclosure["purpose"] == "memory_graph_mapping"
    assert set(json.loads(disclosure["memory_ids_json"])) == {
        first["id"],
        second["id"],
    }
    disclosed_sources = set(json.loads(disclosure["source_ids_json"]))
    assert f"memory-graph-node:{accepted_entity['id']}" in disclosed_sources
    assert f"memory-graph-alias:{accepted_alias['id']}" in disclosed_sources
    assert f"memory-graph-node:{rejected_entity['id']}" not in disclosed_sources
    assert f"memory-graph-alias:{rejected_alias['id']}" not in disclosed_sources
    assert (
        f"memory-graph-node:{local_only_entity['id']}"
        not in disclosed_sources
    )
    mapping_run = mapper.get_run(result["mappingRunId"])
    assert mapping_run is not None
    assert mapping_run["status"] == "completed"
    assert mapping_run["selectedMemoryCount"] == 2
    assert mapping_run["providerProposalCount"] == 3
    assert mapping_run["createdCandidateCount"] == 1
    assert mapping_run["totalCreatedCandidateCount"] == 1
    assert [
        event["phase"] for event in mapping_run["events"]
    ] == [
        "queued",
        "snapshotting",
        "snapshotting",
        "awaiting_model",
        "validating",
        "persisting_entities",
        "persisting_aliases",
        "persisting_about",
        "persisting_edges",
        "validating",
        "completed",
    ]
    durable_result = json.dumps(mapping_run["result"])
    assert "concrete constraint" not in durable_result
    assert candidate["id"] in mapping_run["result"]["createdCandidateIds"]


@pytest.mark.asyncio
async def test_mapping_timeout_is_visible_and_interrupted_runs_are_reconciled(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "mapper-timeout.db")
    database.initialize()
    memories = MemoryService(database)
    graph = MemoryGraphService(database)
    _create_memory(
        memories,
        "This accepted memory gives the slow mapper a governed input.",
        accepted=True,
    )

    class SlowBrain:
        async def complete_json(
            self,
            messages: list[dict[str, Any]],
            schema_hint: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            await asyncio.sleep(1)
            return {}

    mapper = MemoryGraphMapper(memories, graph, SlowBrain())
    mapper.PROVIDER_TIMEOUT_SECONDS = 0.01
    with pytest.raises(TimeoutError):
        await mapper.map_corpus()

    timed_out = mapper.list_runs(limit=1)[0]
    assert timed_out["status"] == "failed"
    assert timed_out["phase"] == "failed"
    assert timed_out["errorCode"] == "provider_timeout"
    assert timed_out["timeoutSeconds"] == 0
    assert timed_out["events"][-1]["metrics"]["errorCode"] == "provider_timeout"

    interrupted = mapper.queue_manual_run()
    recovery = mapper.reconcile_interrupted_runs(
        started_before="9999-12-31T23:59:59Z"
    )
    assert recovery["runIds"] == [interrupted["id"]]
    reconciled = mapper.get_run(interrupted["id"])
    assert reconciled is not None
    assert reconciled["status"] == "failed"
    assert reconciled["errorCode"] == "service_restart"


def test_mapping_batch_budget_keeps_whole_memory_versions(tmp_path: Path) -> None:
    database = Database(tmp_path / "mapper-budget.db")
    database.initialize()
    mapper = MemoryGraphMapper(
        MemoryService(database),
        MemoryGraphService(database),
        object(),
    )
    memories = [
        {
            "id": f"memory-{index}",
            "currentVersionId": f"version-{index}",
            "kind": "semantic",
            "subject": "bounded prompt",
            "content": chr(65 + index) * 12_000,
            "importance": "normal",
            "confidence": 0.9,
            "confidenceBasis": "budget_test",
            "sourceRefs": [f"test:budget:{index}"],
            "updatedAt": f"2026-08-03T00:00:0{index}Z",
        }
        for index in range(6)
    ]

    selected, selection = mapper._select_memory_batch(memories)

    assert 1 <= len(selected) < len(memories)
    assert selection["corpusCharacters"] <= mapper.MAX_CORPUS_CHARACTERS
    for memory in selected:
        index = int(str(memory["id"]).rsplit("-", 1)[1])
        assert memory["content"] == chr(65 + index) * 12_000

    oversized, oversized_selection = mapper._select_memory_batch(
        [{**memories[0], "content": "Z" * 60_000}]
    )
    assert oversized == []
    assert oversized_selection["corpusCharacters"] == 2
    assert oversized_selection["oversizedMemoryCount"] == 1

    oversized_prefix = [
        {
            **memories[0],
            "id": f"oversized-{index:02d}",
            "currentVersionId": f"oversized-version-{index:02d}",
            "content": "Z" * 60_000,
        }
        for index in range(mapper.FAIR_MEMORY_SLOTS)
    ]
    valid_tail = [
        {
            **memories[0],
            "id": f"valid-{index:02d}",
            "currentVersionId": f"valid-version-{index:02d}",
            "content": f"Whole valid memory {index}.",
        }
        for index in range(10)
    ]
    selected_after_oversized, mixed_selection = mapper._select_memory_batch(
        [*oversized_prefix, *valid_tail]
    )
    assert {memory["id"] for memory in selected_after_oversized} == {
        memory["id"] for memory in valid_tail
    }
    assert mixed_selection["oversizedMemoryCount"] == mapper.FAIR_MEMORY_SLOTS


def test_mapping_batch_uses_fair_seeds_and_embedding_neighbors(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "mapper-neighborhood.db")
    database.initialize()
    memories = [
        {
            "id": f"memory-{index:02d}",
            "currentVersionId": f"version-{index:02d}",
            "kind": "semantic",
            "subject": "neighborhood prompt",
            "content": f"Memory content {index:02d}",
            "importance": "normal",
            "confidence": 0.9,
            "confidenceBasis": "neighborhood_test",
            "sourceRefs": [f"test:neighborhood:{index:02d}"],
            "updatedAt": f"2026-08-03T00:00:{index:02d}Z",
        }
        for index in range(14)
    ]

    class EmbeddingsStub:
        @staticmethod
        def rank(
            query: str,
            _eligible: list[dict[str, Any]],
            *,
            limit: int,
        ) -> list[dict[str, Any]]:
            seed_index = int(query.rsplit(" ", 1)[1])
            neighbor_index = 10 + seed_index
            return [
                {
                    "memoryId": f"memory-{seed_index:02d}",
                    "memoryVersionId": f"version-{seed_index:02d}",
                    "score": 1.0,
                },
                {
                    "memoryId": f"memory-{neighbor_index:02d}",
                    "memoryVersionId": f"version-{neighbor_index:02d}",
                    "score": 0.9,
                },
            ][:limit]

    mapper = MemoryGraphMapper(
        MemoryService(database),
        MemoryGraphService(database),
        object(),
        embeddings=EmbeddingsStub(),
    )

    selected, selection = mapper._select_memory_batch(memories)

    assert [memory["id"] for memory in selected[:4]] == [
        "memory-00",
        "memory-01",
        "memory-02",
        "memory-03",
    ]
    assert [memory["id"] for memory in selected[4:8]] == [
        "memory-10",
        "memory-11",
        "memory-12",
        "memory-13",
    ]
    assert len(selected) == mapper.MAX_MEMORY_BATCH
    assert selection["fairMemoryCount"] == 4
    assert selection["semanticNeighborCount"] == 4
    assert selection["anchorMemoryCount"] == 2
