from __future__ import annotations

from pathlib import Path

from maya.db import Database
from maya.memory import MemoryService


def _create_memory(
    memories: MemoryService,
    *,
    subject: str,
    content: str,
    source_ref: str,
) -> str:
    return memories.create(
        kind="semantic",
        subject=subject,
        content=content,
        importance="normal",
        confidence=0.9,
        confidence_basis="focused_graph_schema_test",
        source_refs=[source_ref],
        consent_scopes=["store", "retrieve", "external_prompt"],
    )


def test_graph_schema_seeds_and_synchronizes_memory_wrappers(tmp_path: Path) -> None:
    database = Database(tmp_path / "maya.db")
    database.initialize()
    memories = MemoryService(database)
    memory_id = _create_memory(
        memories,
        subject="user",
        content="The synthetic librarian prefers blue catalog labels.",
        source_ref="test:graph-wrapper",
    )
    memory = next(item for item in memories.list("active") if item["id"] == memory_id)

    with database.connect() as connection:
        relation_rows = connection.execute(
            """
            SELECT key, directionality, retrieval_eligible
            FROM memory_graph_relation_types
            ORDER BY key
            """
        ).fetchall()
        node = connection.execute(
            """
            SELECT id, memory_id, lifecycle, current_version_id
            FROM memory_graph_nodes
            WHERE memory_id = ?
            """,
            (memory_id,),
        ).fetchone()
        version = connection.execute(
            """
            SELECT memory_version_id, label, time_precision, time_basis
            FROM memory_graph_node_versions
            WHERE id = ?
            """,
            (node["current_version_id"],),
        ).fetchone()
        sources = connection.execute(
            """
            SELECT source_ref
            FROM memory_graph_node_sources
            WHERE node_version_id = ?
            """,
            (node["current_version_id"],),
        ).fetchall()
        scopes = connection.execute(
            """
            SELECT scope
            FROM memory_graph_node_consent
            WHERE node_id = ?
            ORDER BY scope
            """,
            (node["id"],),
        ).fetchall()
        schema_version = connection.execute(
            "SELECT value FROM app_meta WHERE key = 'schema_version'"
        ).fetchone()[0]

    assert {
        row["key"]: (row["directionality"], row["retrieval_eligible"])
        for row in relation_rows
    } == {
        "about": ("directed", 0),
        "contradicts": ("symmetric", 1),
        "elaborates": ("directed", 1),
        "refines": ("directed", 1),
        "same_episode": ("symmetric", 1),
        "supports": ("directed", 1),
    }
    assert node["id"] == f"memory:{memory_id}"
    assert node["lifecycle"] == "active"
    assert node["current_version_id"] == (
        f"memory-node-version:{memory['currentVersionId']}"
    )
    assert version["memory_version_id"] == memory["currentVersionId"]
    assert version["label"] == "user"
    assert version["time_precision"] == "unknown"
    assert version["time_basis"] == "not_recorded"
    assert [row["source_ref"] for row in sources] == ["test:graph-wrapper"]
    assert [row["scope"] for row in scopes] == [
        "external_prompt",
        "retrieve",
        "store",
    ]
    assert schema_version == "14"

    database.initialize()
    with database.connect() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM memory_graph_nodes WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()[0] == 1
        assert connection.execute(
            """
            SELECT COUNT(*)
            FROM memory_graph_node_versions
            WHERE memory_version_id = ?
            """,
            (memory["currentVersionId"],),
        ).fetchone()[0] == 1


def test_retrieval_view_requires_current_accepted_governed_edge(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "maya.db")
    database.initialize()
    memories = MemoryService(database)
    source_id = _create_memory(
        memories,
        subject="user motivation",
        content="The synthetic project is intended as a durable catalog for book inventories.",
        source_ref="test:graph-source",
    )
    target_id = _create_memory(
        memories,
        subject="project",
        content="The catalog project organizes synthetic library records.",
        source_ref="test:graph-target",
    )

    with database.transaction() as connection:
        source_node = connection.execute(
            """
            SELECT id, current_version_id
            FROM memory_graph_nodes
            WHERE memory_id = ?
            """,
            (source_id,),
        ).fetchone()
        target_node = connection.execute(
            """
            SELECT id, current_version_id
            FROM memory_graph_nodes
            WHERE memory_id = ?
            """,
            (target_id,),
        ).fetchone()
        connection.execute(
            """
            INSERT INTO memory_graph_edges(
                id, source_node_id, target_node_id, relation_type, lifecycle,
                sensitivity, current_version_id, created_at, updated_at,
                soft_deleted_at
            ) VALUES (
                'edge-test', ?, ?, 'supports', 'active',
                'normal', 'edge-version-test',
                '2026-08-03T00:00:00Z', '2026-08-03T00:00:00Z', NULL
            )
            """,
            (source_node["id"], target_node["id"]),
        )
        connection.execute(
            """
            INSERT INTO memory_graph_edge_versions(
                id, edge_id, version_no, source_node_version_id,
                target_node_version_id, assertion, confidence, confidence_basis,
                valid_from, valid_to, time_precision, time_basis,
                created_by, created_at
            ) VALUES (
                'edge-version-test', 'edge-test', 1, ?, ?,
                'The source supports the target.', 0.8, 'test evidence',
                NULL, NULL, 'unknown', 'not_asserted', 'test',
                '2026-08-03T00:00:00Z'
            )
            """,
            (source_node["current_version_id"], target_node["current_version_id"]),
        )
        connection.executemany(
            """
            INSERT INTO memory_graph_edge_consent(edge_id, scope)
            VALUES ('edge-test', ?)
            """,
            [("store",), ("retrieve",), ("external_prompt",)],
        )
        connection.execute(
            """
            INSERT INTO memory_graph_edge_reviews(
                id, edge_id, edge_version_id, review_state, rationale,
                reviewed_by, source_ref, created_at
            ) VALUES (
                'edge-review-test', 'edge-test', 'edge-version-test',
                'accepted', 'Exact evidence supports this link.', 'test',
                'test:graph-review', '2026-08-03T00:00:00Z'
            )
            """
        )

    with database.connect() as connection:
        assert dict(
            connection.execute(
                "SELECT * FROM memory_graph_retrieval_edges"
            ).fetchone()
        ) == {
            "edge_id": "edge-test",
            "source_memory_id": source_id,
            "target_memory_id": target_id,
            "relation_type": "supports",
            "confidence": 0.8,
        }

    memories.update(
        source_id,
        changes={
            "content": (
                "The synthetic project is intended as a durable, edition-aware catalog "
                "for book inventories."
            )
        },
        source_refs=["test:graph-source-update"],
        actor="test",
    )
    with database.connect() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM memory_graph_retrieval_edges"
        ).fetchone()[0] == 0
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
