from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from maya.context import ContextCompiler
from maya.db import Database
from maya.graph import MemoryGraphService
from maya.memory import MemoryService


def _memory_stack(tmp_path: Path) -> tuple[MemoryService, MemoryGraphService]:
    database = Database(tmp_path / "memory-graph.sqlite3")
    database.initialize()
    return MemoryService(database), MemoryGraphService(database)


def _create_memory(
    memories: MemoryService,
    content: str,
    *,
    consent_scopes: list[str] | None = None,
) -> str:
    return memories.create(
        kind="test",
        subject="user",
        content=content,
        importance="normal",
        confidence=1.0,
        confidence_basis="test_evidence",
        source_refs=[f"test:{content}"],
        consent_scopes=consent_scopes,
    )


def _accept_memory(memories: MemoryService, memory_id: str) -> None:
    memory = next(
        item for item in memories.list("active") if item["id"] == memory_id
    )
    memories.review(
        memory_id,
        review_state="accepted",
        rationale="Accepted test evidence for governed graph retrieval.",
        reviewed_by="maya",
        source_ref="test:memory-review",
        expected_version_id=str(memory["currentVersionId"]),
    )


def _accept_relation(
    memories: MemoryService,
    graph: MemoryGraphService,
    source_memory_id: str,
    target_memory_id: str,
    *,
    relation_type: str = "elaborates",
) -> dict[str, object]:
    by_id = {
        memory["id"]: memory
        for memory in memories.list("active")
        if memory["id"] in {source_memory_id, target_memory_id}
    }
    candidate = graph.create_edge_candidate(
        source_node_id=f"memory:{source_memory_id}",
        target_node_id=f"memory:{target_memory_id}",
        relation_type=relation_type,
        rationale="Architect-approved relation for retrieval testing.",
        confidence=0.9,
        source_refs=[
            f"memory-version:{by_id[source_memory_id]['currentVersionId']}",
            f"memory-version:{by_id[target_memory_id]['currentVersionId']}",
        ],
    )
    return graph.review_edge(
        str(candidate["id"]),
        review_state="accepted",
        rationale="The relation is eligible for bounded associative retrieval.",
        expected_version_id=str(candidate["currentVersionId"]),
    )


def test_graph_retrieval_selects_one_hop_neighbor_without_chaining(
    tmp_path: Path,
) -> None:
    memories, graph = _memory_stack(tmp_path)
    first_match = _create_memory(
        memories,
        "quasaranchor quasaranchor directly relevant memory",
    )
    second_match = _create_memory(memories, "quasaranchor another direct match")
    related = _create_memory(memories, "A lexically unrelated pottery detail")
    second_hop = _create_memory(memories, "A second-hop garden detail")
    for memory_id in (first_match, second_match, related, second_hop):
        _accept_memory(memories, memory_id)

    ranked = memories.search("quasaranchor", 2)
    seed_id = str(ranked[0]["id"])
    weaker_direct_id = (
        second_match if seed_id == first_match else first_match
    )
    # Store the semantic direction toward the seed to verify retrieval can traverse
    # an accepted directed edge in reverse without changing its recorded direction.
    first_edge = _accept_relation(memories, graph, related, seed_id)
    _accept_relation(memories, graph, second_hop, related)

    context = memories.eligible_for_context("quasaranchor")
    selected_ids = [memory["id"] for memory in context["exact"]]

    assert selected_ids[:2] == [seed_id, weaker_direct_id]
    assert related in selected_ids
    assert second_hop not in selected_ids
    assert context["retrieval"]["hopLimit"] == 1
    assert context["retrieval"]["seedMemoryIds"] == [
        seed_id,
        weaker_direct_id,
    ]
    assert context["retrieval"]["graphRelatedMemoryIds"] == [related]
    assert context["relations"] == [
        {
            "edgeId": first_edge["id"],
            "sourceMemoryId": related,
            "targetMemoryId": seed_id,
            "relationType": "elaborates",
            "confidence": 0.9,
        }
    ]
    assert {item["id"] for item in context["digest"]} == set(selected_ids)


def test_graph_retrieval_rechecks_endpoint_memory_governance(
    tmp_path: Path,
) -> None:
    memories, graph = _memory_stack(tmp_path)
    seed = _create_memory(memories, "policyanchor directly relevant memory")
    eligible = _create_memory(memories, "Allowed associative neighbor")
    disputed = _create_memory(memories, "Disputed associative neighbor")
    no_external_prompt = _create_memory(
        memories,
        "Non-disclosable associative neighbor",
    )
    soft_deleted = _create_memory(memories, "Deleted associative neighbor")
    for index in range(5):
        _create_memory(memories, f"Unrelated eligible distractor {index}")
    for memory_id in (
        seed,
        eligible,
        disputed,
        no_external_prompt,
        soft_deleted,
    ):
        _accept_memory(memories, memory_id)

    eligible_edge = _accept_relation(memories, graph, seed, eligible)
    _accept_relation(memories, graph, seed, disputed)
    _accept_relation(memories, graph, seed, no_external_prompt)
    _accept_relation(memories, graph, seed, soft_deleted)

    disputed_memory = next(
        memory for memory in memories.list("active") if memory["id"] == disputed
    )
    memories.review(
        disputed,
        review_state="disputed",
        rationale="The endpoint memory is not usable conversational evidence.",
        reviewed_by="lead_architect",
        source_ref="test:endpoint-review",
        expected_version_id=disputed_memory["currentVersionId"],
    )
    with memories.database.transaction() as connection:
        connection.execute(
            """
            DELETE FROM memory_consent
            WHERE memory_id = ? AND scope = 'external_prompt'
            """,
            (no_external_prompt,),
        )
    memories.soft_delete(soft_deleted)

    context = memories.eligible_for_context("policyanchor", exact_limit=4)
    selected_ids = {memory["id"] for memory in context["exact"]}

    assert seed in selected_ids
    assert eligible in selected_ids
    assert disputed not in selected_ids
    assert no_external_prompt not in selected_ids
    assert soft_deleted not in selected_ids
    assert context["retrieval"]["graphRelatedMemoryIds"] == [eligible]
    assert context["relations"] == [
        {
            "edgeId": eligible_edge["id"],
            "sourceMemoryId": seed,
            "targetMemoryId": eligible,
            "relationType": "elaborates",
            "confidence": 0.9,
        }
    ]


def test_context_labels_graph_selected_memory_and_reports_bounded_paths(
    tmp_path: Path,
) -> None:
    memories, graph = _memory_stack(tmp_path)
    database = memories.database
    first_match = _create_memory(
        memories,
        "contextanchor contextanchor directly relevant memory",
    )
    second_match = _create_memory(memories, "contextanchor another direct match")
    related = _create_memory(memories, "A lexically unrelated contextual neighbor")
    for index in range(23):
        _create_memory(memories, f"Unrelated context distractor {index}")
    for memory_id in (first_match, second_match, related):
        _accept_memory(memories, memory_id)

    seed_id = str(memories.search("contextanchor", 2)[0]["id"])
    assert seed_id in {first_match, second_match}
    accepted_edge = _accept_relation(memories, graph, seed_id, related)

    class IdentityStub:
        @staticmethod
        def active() -> dict[str, Any]:
            return {
                "content": {"identity": {"name": "Maya"}},
                "contentHash": "identity-hash",
                "version": "test",
            }

    class MainPromptStub:
        @staticmethod
        def active() -> dict[str, Any]:
            return {
                "id": "prompt-test",
                "version": 1,
                "content": "Use the supplied declarative context.",
            }

    class SessionStub:
        def __init__(self) -> None:
            self.database = database

        @staticmethod
        def context_turns(_session_id: str) -> list[dict[str, Any]]:
            return []

        @staticmethod
        def get(_session_id: str) -> None:
            return None

    class AppSettingsStub:
        @staticmethod
        def get(_key: str) -> int:
            return 32_000

    compiler = ContextCompiler(
        IdentityStub(),  # type: ignore[arg-type]
        memories,
        SessionStub(),  # type: ignore[arg-type]
        MainPromptStub(),  # type: ignore[arg-type]
        AppSettingsStub(),  # type: ignore[arg-type]
        SimpleNamespace(
            context_window_tokens=64_000,
            context_reserved_output_tokens=8_000,
        ),
    )
    compiled = compiler.compile("session-test", "contextanchor")
    system_content = compiled["messages"][0]["content"]

    assert related in compiled["memoryIds"]
    assert compiled["memoryRelationPaths"] == [
        {
            "edgeId": accepted_edge["id"],
            "sourceMemoryId": seed_id,
            "targetMemoryId": related,
            "relationType": "elaborates",
            "confidence": 0.9,
        }
    ]
    assert compiled["diagnostics"]["graphRetrievalHopLimit"] == 1
    assert compiled["diagnostics"]["graphRelatedMemoryCount"] == 1
    assert compiled["diagnostics"]["memoryRelationPathCount"] == 1
    assert "ACCEPTED_MEMORY_RELATION_PATHS_JSON" in system_content
    assert '"retrievalRole": "graph_related"' in system_content
    assert "They are not independent identity facts" in system_content
