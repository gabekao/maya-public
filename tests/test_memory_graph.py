from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from maya.api import create_app
from maya.graph import StaleGraphEdgeReviewError
from maya.runtime import Runtime


def _candidate(runtime: Runtime) -> tuple[dict, dict, dict]:
    snapshot = runtime.memory_graph.snapshot(limit=300)
    first, second = snapshot["nodes"][:2]
    edge = runtime.memory_graph.create_edge_candidate(
        source_node_id=first["id"],
        target_node_id=second["id"],
        relation_type="supports",
        rationale="The first current memory version supports the second.",
        confidence=0.8,
        source_refs=[
            f"memory-version:{first['memoryVersionId']}",
            f"memory-version:{second['memoryVersionId']}",
        ],
    )
    return first, second, edge


def test_graph_projects_memory_and_requires_exact_edge_review(runtime: Runtime) -> None:
    snapshot = runtime.memory_graph.snapshot(limit=300)
    assert snapshot["stats"] == {
        "nodeCount": 9,
        "edgeCount": 0,
        "isolatedCount": 9,
        "candidateEdgeCount": 0,
        "acceptedEdgeCount": 0,
        "truncated": False,
        "availableNodeCount": 9,
        "availableEdgeCount": 0,
    }
    assert all(node["memoryId"] for node in snapshot["nodes"])
    assert all(node["description"] for node in snapshot["nodes"])

    first, _, candidate = _candidate(runtime)
    assert candidate["lifecycle"] == "candidate"
    assert candidate["reviewState"] == "unreviewed"
    assert candidate["retrievalEligible"] is False

    reviewed = runtime.memory_graph.review_edge(
        candidate["id"],
        review_state="accepted",
        rationale="Both cited current memory versions support this connection.",
        expected_version_id=candidate["currentVersionId"],
    )
    assert reviewed["lifecycle"] == "active"
    assert reviewed["reviewState"] == "accepted"
    assert reviewed["retrievalEligible"] is True

    neighborhood = runtime.memory_graph.neighborhood(first["id"], depth=1)
    assert neighborhood["stats"]["nodeCount"] == 2
    assert neighborhood["stats"]["edgeCount"] == 1


def test_changed_endpoint_reversions_relation_and_invalidates_review(
    runtime: Runtime,
) -> None:
    first, second, candidate = _candidate(runtime)
    accepted = runtime.memory_graph.review_edge(
        candidate["id"],
        review_state="accepted",
        rationale="The current versions support the candidate relation.",
        expected_version_id=candidate["currentVersionId"],
    )
    stale_edge_version = accepted["currentVersionId"]
    runtime.memories.update(
        first["memoryId"],
        changes={"content": first["description"] + " Updated."},
        source_refs=["test:graph-reversion"],
    )
    nodes = {
        node["id"]: node
        for node in runtime.memory_graph.snapshot(limit=300)["nodes"]
    }
    reversioned = runtime.memory_graph.create_edge_candidate(
        source_node_id=first["id"],
        target_node_id=second["id"],
        relation_type="supports",
        rationale="Revalidate the relationship against the revised endpoint.",
        confidence=0.75,
        source_refs=[
            f"memory-version:{nodes[first['id']]['memoryVersionId']}",
            f"memory-version:{nodes[second['id']]['memoryVersionId']}",
        ],
    )
    assert reversioned["id"] == accepted["id"]
    assert reversioned["currentVersionId"] != stale_edge_version
    assert reversioned["lifecycle"] == "candidate"
    assert reversioned["reviewState"] == "unreviewed"
    assert reversioned["retrievalEligible"] is False

    with pytest.raises(StaleGraphEdgeReviewError):
        runtime.memory_graph.review_edge(
            reversioned["id"],
            review_state="accepted",
            rationale="This deliberately targets the stale edge version.",
            expected_version_id=stale_edge_version,
        )


def test_read_only_graph_sql_queries_governed_projection(runtime: Runtime) -> None:
    first, second, candidate = _candidate(runtime)
    runtime.memory_graph.review_edge(
        candidate["id"],
        review_state="accepted",
        rationale="The cited exact versions support graph-query retrieval.",
        expected_version_id=candidate["currentVersionId"],
    )

    result = runtime.memory_graph.query_sql(
        """
        SELECT source.label AS source_label, edge.relation_type,
               target.label AS target_label
        FROM edges AS edge
        JOIN nodes AS source ON source.id = edge.source_id
        JOIN nodes AS target ON target.id = edge.target_id
        WHERE edge.source_id = ? AND edge.target_id = ?
        """,
        parameters=[first["id"], second["id"]],
    )

    assert result["rowCount"] == 1
    assert result["rows"][0]["relation_type"] == "supports"
    assert result["projection"]["edgeCount"] == 1
    assert "maya_query_memory_graph" in {
        definition.name for definition in runtime.tools.enabled()
    }
    with pytest.raises(ValueError, match="SELECT"):
        runtime.memory_graph.query_sql("DELETE FROM nodes")


def test_memory_graph_api_candidate_review_and_neighborhood(settings) -> None:
    with TestClient(create_app(settings)) as client:
        snapshot = client.get("/api/memory-graph")
        assert snapshot.status_code == 200
        first, second = snapshot.json()["nodes"][:2]
        created = client.post(
            "/api/memory-graph/edges",
            json={
                "source_node_id": first["id"],
                "target_node_id": second["id"],
                "relation_type": "supports",
                "rationale": "The first current memory version supports the second.",
                "confidence": 0.8,
                "source_refs": [
                    f"memory-version:{first['memoryVersionId']}",
                    f"memory-version:{second['memoryVersionId']}",
                ],
            },
        )
        assert created.status_code == 200
        candidate = created.json()

        reviewed = client.post(
            f"/api/memory-graph/edges/{candidate['id']}/review",
            json={
                "review_state": "accepted",
                "rationale": "The cited exact memory versions support this connection.",
                "edge_version_id": candidate["currentVersionId"],
            },
        )
        assert reviewed.status_code == 200
        assert reviewed.json()["retrievalEligible"] is True

        neighborhood = client.get(
            f"/api/memory-graph/neighborhood/{first['id']}?depth=1"
        )
        assert neighborhood.status_code == 200
        assert neighborhood.json()["stats"]["edgeCount"] == 1


def test_memory_graph_mapping_api_is_async_and_pollable(settings) -> None:
    with TestClient(create_app(settings)) as client:
        runtime = client.app.state.runtime
        memory_id = runtime.memories.create(
            kind="semantic",
            subject="mapping visibility",
            content="A concrete accepted memory enters a transparent mapping pass.",
            importance="normal",
            confidence=0.9,
            confidence_basis="mapping_api_test",
            source_refs=["test:mapping-api"],
        )
        memory = next(
            item
            for item in runtime.memories.list("active")
            if item["id"] == memory_id
        )
        runtime.memories.review(
            memory_id,
            review_state="accepted",
            rationale="Exact-version evidence is eligible for this API test.",
            reviewed_by="test",
            source_ref="test:mapping-api-review",
            expected_version_id=memory["currentVersionId"],
        )

        started = client.post("/api/memory-graph/map")
        assert started.status_code == 202
        queued = started.json()
        assert queued["status"] == "queued"
        assert queued["phase"] == "queued"
        assert queued["events"][0]["metrics"]["trigger"] == "manual"

        run = queued
        for _ in range(100):
            run = client.get(
                f"/api/memory-graph/map-runs/{queued['id']}"
            ).json()
            if run["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)

        assert run["status"] == "completed"
        assert run["selectedMemoryCount"] >= 1
        assert run["inputCharacters"] > 0
        assert "awaiting_model" in {
            event["phase"] for event in run["events"]
        }
        recent = client.get("/api/memory-graph/map-runs?limit=12")
        assert recent.status_code == 200
        assert recent.json()["runs"][0]["id"] == queued["id"]
        assert (
            client.get("/api/memory-graph/map-runs/missing").status_code
            == 404
        )


def test_unknown_api_routes_never_fall_through_to_the_spa(settings) -> None:
    with TestClient(create_app(settings)) as client:
        for method in ("get", "post"):
            response = getattr(client, method)("/api/does-not-exist")
            assert response.status_code == 404
            assert response.headers["content-type"].startswith("application/json")
            assert response.json() == {
                "detail": "API endpoint not found",
                "path": "/api/does-not-exist",
            }
