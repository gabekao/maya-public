from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections import deque
from collections.abc import Iterable
from typing import Any

from maya.db import Database
from maya.util import new_id, stable_id, utc_now


class StaleGraphEdgeReviewError(ValueError):
    """Raised when an edge review targets a superseded graph edge version."""


class StaleGraphNodeReviewError(ValueError):
    """Raised when a node review targets a superseded graph node version."""


class StaleGraphAliasReviewError(ValueError):
    """Raised when an alias review targets a superseded graph alias version."""


class MemoryGraphService:
    """Governed graph projection over retained memory.

    The graph remains a distinct layer: memory rows are canonical narrative
    evidence, while nodes and edges organize that evidence without rewriting it.
    """

    MAX_LIMIT = 500
    MAX_EVIDENCE_REFS = 24
    ENTITY_NODE_KINDS = frozenset({"entity", "concept", "episode", "project"})
    ALIAS_KINDS = frozenset(
        {
            "name",
            "nickname",
            "handle",
            "role",
            "abbreviation",
            "former_name",
            "description",
            "generic",
            "pronoun",
            "other",
        }
    )

    def __init__(self, database: Database):
        self.database = database

    def snapshot(
        self,
        *,
        query: str | None = None,
        root_id: str | None = None,
        depth: int = 1,
        include_inactive: bool = False,
        include_isolated: bool = True,
        limit: int = 250,
    ) -> dict[str, Any]:
        bounded_depth = min(3, max(0, int(depth)))
        bounded_limit = min(self.MAX_LIMIT, max(1, int(limit)))
        with self.database.connect() as connection:
            relation_types = self._relation_types(connection)
            nodes = self._nodes(connection)
            edges = self._edges(connection, relation_types)

        if not include_inactive:
            nodes = [
                node
                for node in nodes
                if node["lifecycle"] in {"active", "candidate", "staged"}
            ]
            node_ids = {node["id"] for node in nodes}
            edges = [
                edge
                for edge in edges
                if edge["lifecycle"] in {"active", "candidate", "staged"}
                and edge["sourceId"] in node_ids
                and edge["targetId"] in node_ids
            ]

        available_node_count = len(nodes)
        available_edge_count = len(edges)
        adjacency = self._adjacency(edges)
        selected_ids = {node["id"] for node in nodes}

        if root_id is not None:
            if root_id not in selected_ids:
                raise KeyError(root_id)
            selected_ids = self._bounded_neighborhood(root_id, adjacency, bounded_depth)
        elif query and query.strip():
            normalized = query.strip().casefold()
            seeds = {
                node["id"]
                for node in nodes
                if self._node_matches(node, normalized)
            }
            selected_ids = set(seeds)
            for seed in seeds:
                selected_ids.update(adjacency.get(seed, ()))

        nodes = [node for node in nodes if node["id"] in selected_ids]
        selected_ids = {node["id"] for node in nodes}
        edges = [
            edge
            for edge in edges
            if edge["sourceId"] in selected_ids and edge["targetId"] in selected_ids
        ]
        degree = self._degree(edges)
        if not include_isolated:
            nodes = [node for node in nodes if degree.get(node["id"], 0) > 0]
            selected_ids = {node["id"] for node in nodes}
            edges = [
                edge
                for edge in edges
                if edge["sourceId"] in selected_ids and edge["targetId"] in selected_ids
            ]
            degree = self._degree(edges)

        truncated = len(nodes) > bounded_limit
        if truncated:
            nodes.sort(
                key=lambda node: (
                    node["id"] != root_id,
                    -degree.get(node["id"], 0),
                    node.get("importance") != "high-impact",
                    node.get("updatedAt") or "",
                    node["id"],
                )
            )
            nodes = nodes[:bounded_limit]
            selected_ids = {node["id"] for node in nodes}
            edges = [
                edge
                for edge in edges
                if edge["sourceId"] in selected_ids and edge["targetId"] in selected_ids
            ]
            degree = self._degree(edges)

        for node in nodes:
            node["degree"] = degree.get(node["id"], 0)
            node["isolated"] = node["degree"] == 0
        nodes.sort(
            key=lambda node: (
                node["isolated"],
                -node["degree"],
                node["label"].casefold(),
                node["id"],
            )
        )
        edges.sort(
            key=lambda edge: (
                edge["reviewState"] != "accepted",
                edge["label"].casefold(),
                edge["id"],
            )
        )

        return {
            "schemaVersion": "1.0.0",
            "generatedAt": utc_now(),
            "rootNodeId": root_id,
            "depth": bounded_depth,
            "nodes": nodes,
            "edges": edges,
            "relationTypes": [
                {
                    "id": relation["key"],
                    "label": relation["displayName"],
                    "inverseLabel": relation["inverseLabel"],
                    "directed": relation["directed"],
                    "description": relation["description"],
                }
                for relation in relation_types.values()
                if relation["lifecycle"] == "active"
            ],
            "stats": {
                "nodeCount": len(nodes),
                "edgeCount": len(edges),
                "isolatedCount": sum(node["isolated"] for node in nodes),
                "candidateEdgeCount": sum(
                    edge["reviewState"] == "unreviewed" for edge in edges
                ),
                "acceptedEdgeCount": sum(
                    edge["reviewState"] == "accepted" for edge in edges
                ),
                "truncated": truncated,
                "availableNodeCount": available_node_count,
                "availableEdgeCount": available_edge_count,
            },
        }

    def neighborhood(
        self,
        node_id: str,
        *,
        depth: int = 1,
        include_inactive: bool = False,
        limit: int = 250,
    ) -> dict[str, Any]:
        return self.snapshot(
            root_id=node_id,
            depth=depth,
            include_inactive=include_inactive,
            include_isolated=True,
            limit=limit,
        )

    def query_sql(
        self,
        sql: str,
        *,
        parameters: list[Any] | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Run model-authored SQL against a consent-filtered in-memory graph snapshot."""

        statement = str(sql).strip()
        if statement.endswith(";"):
            statement = statement[:-1].rstrip()
        if not statement or len(statement) > 12_000:
            raise ValueError("Graph SQL must contain 1 to 12,000 characters.")
        if ";" in statement:
            raise ValueError("Graph SQL must contain exactly one statement.")
        if re.match(r"^(SELECT|WITH)\b", statement, flags=re.IGNORECASE) is None:
            raise ValueError("Graph SQL must be a SELECT or WITH ... SELECT query.")
        if re.search(r"\bload_extension\s*\(", statement, flags=re.IGNORECASE):
            raise ValueError("Graph SQL cannot load SQLite extensions.")

        bound_parameters = list(parameters or ())
        if len(bound_parameters) > 64:
            raise ValueError("Graph SQL supports at most 64 bound parameters.")
        for value in bound_parameters:
            if value is not None and not isinstance(value, (str, int, float, bytes)):
                raise ValueError(
                    "Graph SQL parameters must be strings, numbers, bytes, or null."
                )
        bounded_limit = min(200, max(1, int(limit)))

        with self.database.connect() as connection:
            relation_types = self._relation_types(connection)
            nodes = self._nodes(connection)
            edges = self._edges(connection, relation_types)
            aliases = self._retrieval_aliases(connection)
        nodes = [
            node
            for node in nodes
            if node["lifecycle"] == "active"
            and node.get("reviewState") not in {"disputed", "rejected"}
            and {"retrieve", "external_prompt"}.issubset(
                set(node.get("consentScopes") or ())
            )
        ]
        node_ids = {str(node["id"]) for node in nodes}
        edges = [
            edge
            for edge in edges
            if edge["retrievalEligible"]
            and edge["sourceId"] in node_ids
            and edge["targetId"] in node_ids
        ]
        aliases = [
            alias
            for alias in aliases
            if alias["entityNodeId"] in node_ids
        ]

        projection = sqlite3.connect(":memory:")
        projection.row_factory = sqlite3.Row
        try:
            projection.executescript(
                """
                CREATE TABLE nodes (
                    id TEXT PRIMARY KEY,
                    memory_id TEXT,
                    node_type TEXT NOT NULL,
                    label TEXT NOT NULL,
                    description TEXT,
                    review_state TEXT,
                    importance TEXT,
                    confidence REAL,
                    sensitivity TEXT,
                    occurred_at_start TEXT,
                    occurred_at_end TEXT,
                    time_precision TEXT
                );
                CREATE TABLE edges (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    relation_type TEXT NOT NULL,
                    label TEXT NOT NULL,
                    directed INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    assertion TEXT,
                    valid_from TEXT,
                    valid_to TEXT
                );
                CREATE TABLE edge_evidence (
                    edge_id TEXT NOT NULL,
                    source_ref TEXT NOT NULL,
                    PRIMARY KEY(edge_id, source_ref)
                );
                CREATE TABLE aliases (
                    alias_id TEXT PRIMARY KEY,
                    entity_node_id TEXT NOT NULL,
                    alias_text TEXT NOT NULL,
                    alias_kind TEXT NOT NULL,
                    confidence REAL NOT NULL
                );
                CREATE INDEX idx_edges_source ON edges(source_id, relation_type);
                CREATE INDEX idx_edges_target ON edges(target_id, relation_type);
                CREATE INDEX idx_aliases_entity ON aliases(entity_node_id);
                CREATE INDEX idx_aliases_text ON aliases(alias_text);
                """
            )
            projection.executemany(
                """
                INSERT INTO nodes(
                    id, memory_id, node_type, label, description, review_state,
                    importance, confidence, sensitivity, occurred_at_start,
                    occurred_at_end, time_precision
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        node["id"],
                        node.get("memoryId"),
                        node["type"],
                        node["label"],
                        node.get("description"),
                        node.get("reviewState"),
                        node.get("importance"),
                        node.get("confidence"),
                        node.get("sensitivity"),
                        node.get("metadata", {}).get("occurredAtStart"),
                        node.get("metadata", {}).get("occurredAtEnd"),
                        node.get("metadata", {}).get("timePrecision"),
                    )
                    for node in nodes
                ],
            )
            projection.executemany(
                """
                INSERT INTO edges(
                    id, source_id, target_id, relation_type, label, directed,
                    confidence, assertion, valid_from, valid_to
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        edge["id"],
                        edge["sourceId"],
                        edge["targetId"],
                        edge["relationType"],
                        edge["label"],
                        int(bool(edge["directed"])),
                        edge["confidence"],
                        edge.get("metadata", {}).get("assertion"),
                        edge.get("metadata", {}).get("validFrom"),
                        edge.get("metadata", {}).get("validTo"),
                    )
                    for edge in edges
                ],
            )
            projection.executemany(
                "INSERT INTO edge_evidence(edge_id, source_ref) VALUES (?, ?)",
                [
                    (edge["id"], source_ref)
                    for edge in edges
                    for source_ref in edge.get("sourceRefs", ())
                ],
            )
            projection.executemany(
                """
                INSERT INTO aliases(
                    alias_id, entity_node_id, alias_text, alias_kind, confidence
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        alias["aliasId"],
                        alias["entityNodeId"],
                        alias["aliasText"],
                        alias["aliasKind"],
                        alias["confidence"],
                    )
                    for alias in aliases
                ],
            )
            projection.execute("PRAGMA query_only = ON")

            progress_calls = 0

            def stop_runaway_query() -> int:
                nonlocal progress_calls
                progress_calls += 1
                return int(progress_calls > 2_000)

            projection.set_progress_handler(stop_runaway_query, 1_000)
            try:
                rows = projection.execute(
                    f"SELECT * FROM ({statement}) AS graph_query LIMIT ?",
                    (*bound_parameters, bounded_limit + 1),
                ).fetchall()
            except sqlite3.Error as error:
                raise ValueError(f"Graph SQL failed: {error}") from error
            finally:
                projection.set_progress_handler(None, 0)

            truncated = len(rows) > bounded_limit
            rows = rows[:bounded_limit]
            columns = list(rows[0].keys()) if rows else []
            return {
                "schema": {
                    "nodes": [
                        "id",
                        "memory_id",
                        "node_type",
                        "label",
                        "description",
                        "review_state",
                        "importance",
                        "confidence",
                        "sensitivity",
                        "occurred_at_start",
                        "occurred_at_end",
                        "time_precision",
                    ],
                    "edges": [
                        "id",
                        "source_id",
                        "target_id",
                        "relation_type",
                        "label",
                        "directed",
                        "confidence",
                        "assertion",
                        "valid_from",
                        "valid_to",
                    ],
                    "edge_evidence": ["edge_id", "source_ref"],
                    "aliases": [
                        "alias_id",
                        "entity_node_id",
                        "alias_text",
                        "alias_kind",
                        "confidence",
                    ],
                },
                "columns": columns,
                "rows": [dict(row) for row in rows],
                "rowCount": len(rows),
                "truncated": truncated,
                "projection": {
                    "nodeCount": len(nodes),
                    "edgeCount": len(edges),
                    "aliasCount": len(aliases),
                },
            }
        finally:
            projection.close()

    def create_entity_candidate(
        self,
        *,
        label: str,
        description: str,
        confidence: float,
        source_refs: list[str],
        actor: str = "maya_graph_mapper",
        node_kind: str = "entity",
        entity_node_id: str | None = None,
    ) -> dict[str, Any]:
        """Create or re-version a governed non-memory graph node candidate."""

        normalized_label = " ".join(str(label).split())
        normalized_description = " ".join(str(description).split())
        normalized_kind = str(node_kind).strip().lower()
        if normalized_kind not in self.ENTITY_NODE_KINDS:
            raise ValueError(
                "Entity node kind must be one of: "
                + ", ".join(sorted(self.ENTITY_NODE_KINDS))
            )
        if not normalized_label or len(normalized_label) > 200:
            raise ValueError("Entity label must contain 1 to 200 characters.")
        if len(normalized_description) > 4_000:
            raise ValueError("Entity description cannot exceed 4,000 characters.")
        if not 0 <= confidence <= 1:
            raise ValueError("Entity confidence must be between 0 and 1.")

        now = utc_now()
        node_id = entity_node_id or new_id("memory-graph-node")
        with self.database.transaction() as connection:
            self._require_graph_schema(connection)
            evidence = self._validated_memory_evidence(connection, source_refs)
            evidence_scopes = self._evidence_scopes(evidence)
            evidence_sensitivity = self._most_restrictive_sensitivity(
                *(str(item["sensitivity"]) for item in evidence)
            )

            existing = connection.execute(
                """
                SELECT node.id, node.node_kind, node.memory_id, node.lifecycle,
                       node.current_version_id, version.version_no
                FROM memory_graph_nodes AS node
                LEFT JOIN memory_graph_node_versions AS version
                  ON version.id = node.current_version_id
                WHERE node.id = ?
                """,
                (node_id,),
            ).fetchone()
            if existing is None:
                version_no = 1
                node_version_id = stable_id(
                    "memory-graph-node-version",
                    node_id,
                    str(version_no),
                )
                connection.execute(
                    """
                    INSERT INTO memory_graph_nodes(
                        id, node_kind, memory_id, lifecycle, sensitivity,
                        current_version_id, created_at, updated_at,
                        soft_deleted_at
                    ) VALUES (?, ?, NULL, 'candidate', ?, ?, ?, ?, NULL)
                    """,
                    (
                        node_id,
                        normalized_kind,
                        evidence_sensitivity,
                        node_version_id,
                        now,
                        now,
                    ),
                )
                event_type = "candidate_created"
            else:
                if existing["memory_id"] is not None:
                    raise ValueError("Memory wrapper nodes cannot become entities.")
                if str(existing["node_kind"]) != normalized_kind:
                    raise ValueError(
                        "An existing graph node cannot change its node kind."
                    )
                if str(existing["lifecycle"]) in {"soft_deleted", "purged"}:
                    raise ValueError(
                        "Soft-deleted or purged graph nodes cannot be re-versioned."
                    )
                version_no = int(existing["version_no"] or 0) + 1
                node_version_id = stable_id(
                    "memory-graph-node-version",
                    node_id,
                    str(version_no),
                    *sorted(str(item["memory_version_id"]) for item in evidence),
                )
                connection.execute(
                    """
                    UPDATE memory_graph_nodes
                    SET lifecycle = 'candidate', sensitivity = ?,
                        current_version_id = ?, updated_at = ?,
                        soft_deleted_at = NULL
                    WHERE id = ?
                    """,
                    (evidence_sensitivity, node_version_id, now, node_id),
                )
                connection.execute(
                    "DELETE FROM memory_graph_node_consent WHERE node_id = ?",
                    (node_id,),
                )
                event_type = "candidate_reversioned"

            connection.execute(
                """
                INSERT INTO memory_graph_node_versions(
                    id, node_id, memory_version_id, version_no, label,
                    description, confidence, confidence_basis,
                    occurred_at_start, occurred_at_end, time_precision,
                    time_basis, created_by, created_at
                ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, NULL, NULL,
                          'unknown', 'not_recorded', ?, ?)
                """,
                (
                    node_version_id,
                    node_id,
                    version_no,
                    normalized_label,
                    normalized_description,
                    confidence,
                    (
                        "model_proposed_entity"
                        if actor in {"maya_graph_mapper", "maya_background"}
                        else f"{actor}_entity"
                    ),
                    actor,
                    now,
                ),
            )
            connection.executemany(
                """
                INSERT INTO memory_graph_node_sources(
                    node_version_id, source_ref, memory_version_id
                ) VALUES (?, ?, ?)
                """,
                [
                    (
                        node_version_id,
                        str(item["source_ref"]),
                        str(item["memory_version_id"]),
                    )
                    for item in evidence
                ],
            )
            connection.executemany(
                """
                INSERT INTO memory_graph_node_consent(node_id, scope)
                VALUES (?, ?)
                """,
                [(node_id, scope) for scope in sorted(evidence_scopes)],
            )
            self._node_event(
                connection,
                node_id,
                event_type,
                actor,
                {
                    "nodeVersionId": node_version_id,
                    "versionNo": version_no,
                    "nodeKind": normalized_kind,
                    "sourceRefs": [
                        str(item["source_ref"]) for item in evidence
                    ],
                },
            )
        return self.get_node(node_id)

    def review_node(
        self,
        node_id: str,
        *,
        review_state: str,
        rationale: str,
        expected_version_id: str,
        actor: str = "lead_architect",
        source_ref: str = "local-control-plane",
        background_run_id: str | None = None,
    ) -> dict[str, Any]:
        with self.database.transaction() as connection:
            self._review_node_in_transaction(
                connection,
                node_id,
                review_state=review_state,
                rationale=rationale,
                expected_version_id=expected_version_id,
                actor=actor,
                source_ref=source_ref,
                background_run_id=background_run_id,
            )
        return self.get_node(node_id)

    def _review_node_in_transaction(
        self,
        connection: Any,
        node_id: str,
        *,
        review_state: str,
        rationale: str,
        expected_version_id: str,
        actor: str,
        source_ref: str,
        background_run_id: str | None,
        allow_unreviewed: bool = False,
    ) -> dict[str, Any]:
        allowed_states = {"accepted", "disputed", "rejected"}
        if allow_unreviewed:
            allowed_states.add("unreviewed")
        if review_state not in allowed_states:
            raise ValueError(
                "Node review must be accepted, disputed, rejected"
                + (", or unreviewed." if allow_unreviewed else ".")
            )
        normalized_rationale = rationale.strip()
        if len(normalized_rationale) < 3:
            raise ValueError("Node review rationale must be at least 3 characters.")

        self._require_graph_schema(connection)
        node = connection.execute(
            """
            SELECT id, node_kind, memory_id, lifecycle, current_version_id
            FROM memory_graph_nodes
            WHERE id = ? AND lifecycle != 'purged'
            """,
            (node_id,),
        ).fetchone()
        if node is None:
            raise KeyError(node_id)
        if node["memory_id"] is not None:
            raise ValueError(
                "Memory wrapper nodes inherit reviews from their memory records."
            )
        current_version_id = str(node["current_version_id"])
        if current_version_id != expected_version_id:
            raise StaleGraphNodeReviewError(
                "Stale graph node review: "
                f"{node_id} expected version {expected_version_id}, "
                f"but current version is {current_version_id}."
            )
        if review_state == "accepted":
            source_refs = self._refs(
                connection,
                "memory_graph_node_sources",
                "node_version_id",
                current_version_id,
            )
            self._validated_memory_evidence(connection, source_refs)
        else:
            self._require_no_active_entity_dependents(
                connection,
                node_id,
                current_version_id,
            )

        now = utc_now()
        review_id = new_id("memory-graph-node-review")
        connection.execute(
            """
            INSERT INTO memory_graph_node_reviews(
                id, node_id, node_version_id, review_state, rationale,
                reviewed_by, source_ref, background_run_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_id,
                node_id,
                current_version_id,
                review_state,
                normalized_rationale,
                actor,
                source_ref,
                background_run_id,
                now,
            ),
        )
        lifecycle = "active" if review_state == "accepted" else "candidate"
        connection.execute(
            """
            UPDATE memory_graph_nodes
            SET lifecycle = ?, updated_at = ?
            WHERE id = ?
            """,
            (lifecycle, now, node_id),
        )
        self._node_event(
            connection,
            node_id,
            "reviewed",
            actor,
            {
                "reviewId": review_id,
                "nodeVersionId": current_version_id,
                "reviewState": review_state,
                "rationale": normalized_rationale,
                "sourceRef": source_ref,
                "backgroundRunId": background_run_id,
            },
        )
        return {
            "reviewId": review_id,
            "candidateKind": "entity",
            "candidateId": node_id,
            "candidateVersionId": current_version_id,
            "reviewState": review_state,
            "lifecycle": lifecycle,
        }

    def get_node(self, node_id: str) -> dict[str, Any]:
        with self.database.connect() as connection:
            nodes = self._nodes(connection)
        for node in nodes:
            if node["id"] == node_id:
                return node
        raise KeyError(node_id)

    def create_alias_candidate(
        self,
        *,
        entity_node_id: str,
        alias: str,
        alias_kind: str,
        confidence: float,
        source_refs: list[str],
        actor: str = "maya_graph_mapper",
    ) -> dict[str, Any]:
        """Create a governed alias pinned to an entity's exact current version."""

        alias_text = " ".join(str(alias).split())
        normalized_alias = self._normalize_alias(alias_text)
        normalized_kind = str(alias_kind).strip().lower()
        if not alias_text or len(alias_text) > 200:
            raise ValueError("Alias text must contain 1 to 200 characters.")
        if normalized_kind not in self.ALIAS_KINDS:
            raise ValueError(
                "Alias kind must be one of: "
                + ", ".join(sorted(self.ALIAS_KINDS))
            )
        if not 0 <= confidence <= 1:
            raise ValueError("Alias confidence must be between 0 and 1.")

        now = utc_now()
        alias_id = new_id("memory-graph-alias")
        idempotent_alias_id: str | None = None
        with self.database.transaction() as connection:
            self._require_graph_schema(connection)
            evidence = self._validated_memory_evidence(connection, source_refs)
            entity = connection.execute(
                """
                SELECT node.id, node.node_kind, node.memory_id, node.lifecycle,
                       node.sensitivity, node.current_version_id,
                       version.label
                FROM memory_graph_nodes AS node
                JOIN memory_graph_node_versions AS version
                  ON version.id = node.current_version_id
                WHERE node.id = ?
                """,
                (entity_node_id,),
            ).fetchone()
            if entity is None:
                raise KeyError(entity_node_id)
            if entity["memory_id"] is not None or str(entity["node_kind"]) not in (
                self.ENTITY_NODE_KINDS
            ):
                raise ValueError("Aliases may only target governed entity nodes.")
            if str(entity["lifecycle"]) not in {"active", "candidate", "staged"}:
                raise ValueError(
                    "Soft-deleted or purged entity nodes cannot receive aliases."
                )

            existing = connection.execute(
                """
                SELECT alias.id, alias.lifecycle, alias.current_version_id,
                       version.version_no, version.entity_node_version_id,
                       version.alias_text, version.alias_kind
                FROM memory_graph_aliases AS alias
                JOIN memory_graph_alias_versions AS version
                  ON version.id = alias.current_version_id
                WHERE alias.entity_node_id = ?
                  AND alias.normalized_alias = ?
                LIMIT 1
                """,
                (entity_node_id, normalized_alias),
            ).fetchone()
            normalized_refs = {
                str(item["source_ref"]) for item in evidence
            }
            if existing is not None:
                existing_refs = set(
                    self._refs(
                        connection,
                        "memory_graph_alias_sources",
                        "alias_version_id",
                        str(existing["current_version_id"]),
                    )
                )
                if (
                    str(existing["entity_node_version_id"])
                    == str(entity["current_version_id"])
                    and self._normalize_alias(str(existing["alias_text"]))
                    == normalized_alias
                    and str(existing["alias_kind"]) == normalized_kind
                    and existing_refs == normalized_refs
                ):
                    idempotent_alias_id = str(existing["id"])
                else:
                    alias_id = str(existing["id"])

            if idempotent_alias_id is None:
                evidence_scopes = self._evidence_scopes(evidence)
                entity_scopes = self._node_scopes(connection, entity_node_id)
                alias_scopes = evidence_scopes & entity_scopes
                sensitivity = self._most_restrictive_sensitivity(
                    str(entity["sensitivity"]),
                    *(str(item["sensitivity"]) for item in evidence),
                )
                if existing is None:
                    version_no = 1
                    alias_version_id = stable_id(
                        "memory-graph-alias-version",
                        alias_id,
                        str(version_no),
                    )
                    connection.execute(
                        """
                        INSERT INTO memory_graph_aliases(
                            id, entity_node_id, normalized_alias, lifecycle,
                            sensitivity, current_version_id, created_at,
                            updated_at, soft_deleted_at
                        ) VALUES (?, ?, ?, 'candidate', ?, ?, ?, ?, NULL)
                        """,
                        (
                            alias_id,
                            entity_node_id,
                            normalized_alias,
                            sensitivity,
                            alias_version_id,
                            now,
                            now,
                        ),
                    )
                    event_type = "candidate_created"
                else:
                    version_no = int(existing["version_no"]) + 1
                    alias_version_id = stable_id(
                        "memory-graph-alias-version",
                        alias_id,
                        str(version_no),
                        str(entity["current_version_id"]),
                    )
                    connection.execute(
                        """
                        UPDATE memory_graph_aliases
                        SET lifecycle = 'candidate', sensitivity = ?,
                            current_version_id = ?, updated_at = ?,
                            soft_deleted_at = NULL
                        WHERE id = ?
                        """,
                        (sensitivity, alias_version_id, now, alias_id),
                    )
                    connection.execute(
                        "DELETE FROM memory_graph_alias_consent WHERE alias_id = ?",
                        (alias_id,),
                    )
                    event_type = "candidate_reversioned"

                connection.execute(
                    """
                    INSERT INTO memory_graph_alias_versions(
                        id, alias_id, version_no, entity_node_version_id,
                        alias_text, alias_kind, confidence, confidence_basis,
                        created_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alias_version_id,
                        alias_id,
                        version_no,
                        str(entity["current_version_id"]),
                        alias_text,
                        normalized_kind,
                        confidence,
                        (
                            "model_proposed_alias"
                            if actor in {"maya_graph_mapper", "maya_background"}
                            else f"{actor}_alias"
                        ),
                        actor,
                        now,
                    ),
                )
                connection.executemany(
                    """
                    INSERT INTO memory_graph_alias_sources(
                        alias_version_id, source_ref, memory_version_id
                    ) VALUES (?, ?, ?)
                    """,
                    [
                        (
                            alias_version_id,
                            str(item["source_ref"]),
                            str(item["memory_version_id"]),
                        )
                        for item in evidence
                    ],
                )
                connection.executemany(
                    """
                    INSERT INTO memory_graph_alias_consent(alias_id, scope)
                    VALUES (?, ?)
                    """,
                    [(alias_id, scope) for scope in sorted(alias_scopes)],
                )
                self._alias_event(
                    connection,
                    alias_id,
                    event_type,
                    actor,
                    {
                        "aliasVersionId": alias_version_id,
                        "versionNo": version_no,
                        "entityNodeId": entity_node_id,
                        "entityNodeVersionId": str(entity["current_version_id"]),
                        "sourceRefs": sorted(normalized_refs),
                    },
                )
        return self.get_alias(idempotent_alias_id or alias_id)

    def review_alias(
        self,
        alias_id: str,
        *,
        review_state: str,
        rationale: str,
        expected_version_id: str,
        actor: str = "lead_architect",
        source_ref: str = "local-control-plane",
        background_run_id: str | None = None,
    ) -> dict[str, Any]:
        with self.database.transaction() as connection:
            self._review_alias_in_transaction(
                connection,
                alias_id,
                review_state=review_state,
                rationale=rationale,
                expected_version_id=expected_version_id,
                actor=actor,
                source_ref=source_ref,
                background_run_id=background_run_id,
            )
        return self.get_alias(alias_id)

    def _review_alias_in_transaction(
        self,
        connection: Any,
        alias_id: str,
        *,
        review_state: str,
        rationale: str,
        expected_version_id: str,
        actor: str,
        source_ref: str,
        background_run_id: str | None,
        allow_unreviewed: bool = False,
    ) -> dict[str, Any]:
        allowed_states = {"accepted", "disputed", "rejected"}
        if allow_unreviewed:
            allowed_states.add("unreviewed")
        if review_state not in allowed_states:
            raise ValueError(
                "Alias review must be accepted, disputed, rejected"
                + (", or unreviewed." if allow_unreviewed else ".")
            )
        normalized_rationale = rationale.strip()
        if len(normalized_rationale) < 3:
            raise ValueError("Alias review rationale must be at least 3 characters.")

        self._require_graph_schema(connection)
        alias = connection.execute(
            """
            SELECT alias.id, alias.entity_node_id, alias.lifecycle,
                   alias.current_version_id,
                   version.entity_node_version_id
            FROM memory_graph_aliases AS alias
            JOIN memory_graph_alias_versions AS version
              ON version.id = alias.current_version_id
            WHERE alias.id = ? AND alias.lifecycle != 'purged'
            """,
            (alias_id,),
        ).fetchone()
        if alias is None:
            raise KeyError(alias_id)
        current_version_id = str(alias["current_version_id"])
        if current_version_id != expected_version_id:
            raise StaleGraphAliasReviewError(
                "Stale graph alias review: "
                f"{alias_id} expected version {expected_version_id}, "
                f"but current version is {current_version_id}."
            )
        if review_state == "accepted":
            entity = connection.execute(
                """
                SELECT node.current_version_id,
                       COALESCE(
                           (
                               SELECT review.review_state
                               FROM memory_graph_node_reviews AS review
                               WHERE review.node_id = node.id
                                 AND review.node_version_id =
                                     node.current_version_id
                               ORDER BY review.created_at DESC,
                                        review.rowid DESC
                               LIMIT 1
                           ),
                           'unreviewed'
                       ) AS review_state
                FROM memory_graph_nodes AS node
                WHERE node.id = ? AND node.lifecycle = 'active'
                """,
                (str(alias["entity_node_id"]),),
            ).fetchone()
            if (
                entity is None
                or str(entity["current_version_id"])
                != str(alias["entity_node_version_id"])
                or str(entity["review_state"]) != "accepted"
            ):
                raise ValueError(
                    "An alias can only be accepted for its exact currently "
                    "accepted entity version."
                )
            alias_source_refs = self._refs(
                connection,
                "memory_graph_alias_sources",
                "alias_version_id",
                current_version_id,
            )
            self._validated_memory_evidence(connection, alias_source_refs)

        now = utc_now()
        review_id = new_id("memory-graph-alias-review")
        connection.execute(
            """
            INSERT INTO memory_graph_alias_reviews(
                id, alias_id, alias_version_id, review_state, rationale,
                reviewed_by, source_ref, background_run_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_id,
                alias_id,
                current_version_id,
                review_state,
                normalized_rationale,
                actor,
                source_ref,
                background_run_id,
                now,
            ),
        )
        lifecycle = "active" if review_state == "accepted" else "candidate"
        connection.execute(
            """
            UPDATE memory_graph_aliases
            SET lifecycle = ?, updated_at = ?
            WHERE id = ?
            """,
            (lifecycle, now, alias_id),
        )
        self._alias_event(
            connection,
            alias_id,
            "reviewed",
            actor,
            {
                "reviewId": review_id,
                "aliasVersionId": current_version_id,
                "reviewState": review_state,
                "rationale": normalized_rationale,
                "sourceRef": source_ref,
                "backgroundRunId": background_run_id,
            },
        )
        return {
            "reviewId": review_id,
            "candidateKind": "alias",
            "candidateId": alias_id,
            "candidateVersionId": current_version_id,
            "reviewState": review_state,
            "lifecycle": lifecycle,
        }

    def get_alias(self, alias_id: str) -> dict[str, Any]:
        with self.database.connect() as connection:
            aliases = self._aliases(connection, alias_ids=[alias_id])
        if not aliases:
            raise KeyError(alias_id)
        return aliases[0]

    def list_aliases(
        self,
        *,
        include_inactive: bool = False,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        bounded_limit = min(self.MAX_LIMIT, max(1, int(limit)))
        with self.database.connect() as connection:
            aliases = self._aliases(connection)
        if not include_inactive:
            aliases = [
                alias
                for alias in aliases
                if alias["lifecycle"] in {"active", "candidate", "staged"}
            ]
        return aliases[:bounded_limit]

    def list_unreviewed_entity_candidates(
        self,
        *,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        bounded_limit = min(self.MAX_LIMIT, max(1, int(limit)))
        with self.database.connect() as connection:
            nodes = self._nodes(connection)
        return [
            node
            for node in nodes
            if node["type"] in self.ENTITY_NODE_KINDS
            and node["lifecycle"] == "candidate"
            and node["reviewState"] == "unreviewed"
        ][:bounded_limit]

    def list_unreviewed_alias_candidates(
        self,
        *,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        bounded_limit = min(self.MAX_LIMIT, max(1, int(limit)))
        with self.database.connect() as connection:
            aliases = self._aliases(connection)
        return [
            alias
            for alias in aliases
            if alias["lifecycle"] == "candidate"
            and alias["reviewState"] == "unreviewed"
        ][:bounded_limit]

    def list_unreviewed_edge_candidates(
        self,
        *,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        bounded_limit = min(self.MAX_LIMIT, max(1, int(limit)))
        with self.database.connect() as connection:
            relation_types = self._relation_types(connection)
            edges = self._edges(connection, relation_types)
        return [
            edge
            for edge in edges
            if edge["lifecycle"] == "candidate"
            and edge["reviewState"] == "unreviewed"
        ][:bounded_limit]

    def list_unreviewed_candidates(
        self,
        *,
        limit: int = 200,
    ) -> dict[str, list[dict[str, Any]]]:
        return {
            "entities": self.list_unreviewed_entity_candidates(limit=limit),
            "aliases": self.list_unreviewed_alias_candidates(limit=limit),
            "edges": self.list_unreviewed_edge_candidates(limit=limit),
        }

    def create_edge_candidate(
        self,
        *,
        source_node_id: str,
        target_node_id: str,
        relation_type: str,
        rationale: str,
        confidence: float,
        source_refs: list[str],
        actor: str = "lead_architect",
    ) -> dict[str, Any]:
        if source_node_id == target_node_id:
            raise ValueError("A memory graph relation requires two different nodes.")
        normalized_rationale = rationale.strip()
        if len(normalized_rationale) < 3:
            raise ValueError("Relation rationale must be at least 3 characters.")
        if not 0 <= confidence <= 1:
            raise ValueError("Relation confidence must be between 0 and 1.")
        normalized_source_refs = [str(item).strip() for item in source_refs]
        if (
            not normalized_source_refs
            or len(normalized_source_refs) > 2
            or len(set(normalized_source_refs)) != len(normalized_source_refs)
        ):
            raise ValueError(
                "Relation candidates require one or two distinct evidence refs."
            )

        now = utc_now()
        edge_id = new_id("memory-graph-edge")
        edge_version_id = ""
        with self.database.transaction() as connection:
            self._require_graph_schema(connection)
            relation = connection.execute(
                """
                SELECT key, display_name, description, directionality,
                       retrieval_eligible, lifecycle
                FROM memory_graph_relation_types
                WHERE key = ? AND lifecycle = 'active'
                """,
                (relation_type,),
            ).fetchone()
            if relation is None:
                raise ValueError(f"Unknown active relation type: {relation_type}")

            endpoints = connection.execute(
                """
                SELECT node.id, node.node_kind, node.memory_id, node.lifecycle,
                       node.sensitivity, node.current_version_id,
                       version.memory_version_id, version.label
                FROM memory_graph_nodes AS node
                JOIN memory_graph_node_versions AS version
                  ON version.id = node.current_version_id
                WHERE node.id IN (?, ?)
                """,
                (source_node_id, target_node_id),
            ).fetchall()
            by_id = {str(row["id"]): row for row in endpoints}
            if source_node_id not in by_id:
                raise KeyError(source_node_id)
            if target_node_id not in by_id:
                raise KeyError(target_node_id)
            source = by_id[source_node_id]
            target = by_id[target_node_id]
            if source["lifecycle"] not in {"active", "candidate", "staged"} or target[
                "lifecycle"
            ] not in {"active", "candidate", "staged"}:
                raise ValueError("Soft-deleted graph nodes cannot receive new relations.")

            directed = str(relation["directionality"]) == "directed"
            if not directed and target_node_id < source_node_id:
                source_node_id, target_node_id = target_node_id, source_node_id
                source, target = target, source

            if source["memory_id"] is not None and target["memory_id"] is not None:
                expected_refs = {
                    f"memory-version:{source['memory_version_id']}",
                    f"memory-version:{target['memory_version_id']}",
                }
            elif (
                relation_type == "about"
                and source["memory_id"] is not None
                and target["memory_id"] is None
                and str(target["node_kind"]) in self.ENTITY_NODE_KINDS
            ):
                expected_refs = {
                    f"memory-version:{source['memory_version_id']}",
                }
            else:
                raise ValueError(
                    "Relations require two memory nodes, except for a directed "
                    "memory-to-entity ABOUT relation."
                )
            if set(normalized_source_refs) != expected_refs:
                raise ValueError(
                    "Relation source refs must match the exact current memory "
                    "version evidence required by its endpoints."
                )
            existing = connection.execute(
                """
                SELECT edge.id, edge.current_version_id,
                       version.version_no, version.source_node_version_id,
                       version.target_node_version_id
                FROM memory_graph_edges AS edge
                JOIN memory_graph_edge_versions AS version
                  ON version.id = edge.current_version_id
                WHERE source_node_id = ?
                  AND target_node_id = ?
                  AND relation_type = ?
                LIMIT 1
                """,
                (source_node_id, target_node_id, relation_type),
            ).fetchone()

            sensitivity = self._most_restrictive_sensitivity(
                str(source["sensitivity"]),
                str(target["sensitivity"]),
            )
            if existing is None:
                version_no = 1
                edge_version_id = stable_id(
                    "memory-graph-edge-version",
                    edge_id,
                    str(version_no),
                )
                connection.execute(
                    """
                    INSERT INTO memory_graph_edges(
                        id, source_node_id, target_node_id, relation_type, lifecycle,
                        sensitivity, current_version_id, created_at, updated_at,
                        soft_deleted_at
                    ) VALUES (?, ?, ?, ?, 'candidate', ?, ?, ?, ?, NULL)
                    """,
                    (
                        edge_id,
                        source_node_id,
                        target_node_id,
                        relation_type,
                        sensitivity,
                        edge_version_id,
                        now,
                        now,
                    ),
                )
                event_type = "candidate_created"
            else:
                if (
                    str(existing["source_node_version_id"])
                    == str(source["current_version_id"])
                    and str(existing["target_node_version_id"])
                    == str(target["current_version_id"])
                ):
                    raise ValueError(
                        "A relation of this type already connects these exact memory "
                        f"versions: {existing['id']}"
                    )
                edge_id = str(existing["id"])
                version_no = int(existing["version_no"]) + 1
                edge_version_id = stable_id(
                    "memory-graph-edge-version",
                    edge_id,
                    str(version_no),
                    str(source["current_version_id"]),
                    str(target["current_version_id"]),
                )
                connection.execute(
                    """
                    UPDATE memory_graph_edges
                    SET lifecycle = 'candidate', sensitivity = ?,
                        current_version_id = ?, updated_at = ?,
                        soft_deleted_at = NULL
                    WHERE id = ?
                    """,
                    (sensitivity, edge_version_id, now, edge_id),
                )
                connection.execute(
                    "DELETE FROM memory_graph_edge_consent WHERE edge_id = ?",
                    (edge_id,),
                )
                event_type = "candidate_reversioned"
            connection.execute(
                """
                INSERT INTO memory_graph_edge_versions(
                    id, edge_id, version_no, source_node_version_id,
                    target_node_version_id, assertion, confidence, confidence_basis,
                    valid_from, valid_to, time_precision, time_basis,
                    created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 'unknown',
                          'not_recorded', ?, ?)
                """,
                (
                    edge_version_id,
                    edge_id,
                    version_no,
                    source["current_version_id"],
                    target["current_version_id"],
                    normalized_rationale,
                    confidence,
                    (
                        "lead_architect_explicit_relation"
                        if actor == "lead_architect"
                        else "model_proposed_relation"
                        if actor == "maya_graph_mapper"
                        else f"{actor}_relation"
                    ),
                    actor,
                    now,
                ),
            )
            connection.executemany(
                """
                INSERT INTO memory_graph_edge_sources(
                    edge_version_id, source_ref, memory_version_id
                ) VALUES (?, ?, ?)
                """,
                [
                    (
                        edge_version_id,
                        source_ref,
                        source_ref.removeprefix("memory-version:"),
                    )
                    for source_ref in sorted(expected_refs)
                ],
            )
            source_scopes = self._node_scopes(connection, source_node_id)
            target_scopes = self._node_scopes(connection, target_node_id)
            edge_scopes = sorted(source_scopes & target_scopes)
            connection.executemany(
                """
                INSERT INTO memory_graph_edge_consent(edge_id, scope)
                VALUES (?, ?)
                """,
                [(edge_id, scope) for scope in edge_scopes],
            )
            self._edge_event(
                connection,
                edge_id,
                event_type,
                actor,
                {
                    "edgeVersionId": edge_version_id,
                    "versionNo": version_no,
                    "relationType": relation_type,
                    "sourceRefs": sorted(expected_refs),
                },
            )
        return self.get_edge(edge_id)

    def review_edge(
        self,
        edge_id: str,
        *,
        review_state: str,
        rationale: str,
        expected_version_id: str,
        actor: str = "lead_architect",
        source_ref: str = "local-control-plane",
        background_run_id: str | None = None,
    ) -> dict[str, Any]:
        with self.database.transaction() as connection:
            self._review_edge_in_transaction(
                connection,
                edge_id,
                review_state=review_state,
                rationale=rationale,
                expected_version_id=expected_version_id,
                actor=actor,
                source_ref=source_ref,
                background_run_id=background_run_id,
            )
        return self.get_edge(edge_id)

    def _review_edge_in_transaction(
        self,
        connection: Any,
        edge_id: str,
        *,
        review_state: str,
        rationale: str,
        expected_version_id: str,
        actor: str,
        source_ref: str,
        background_run_id: str | None,
        allow_unreviewed: bool = False,
    ) -> dict[str, Any]:
        allowed_states = {"accepted", "disputed", "rejected"}
        if allow_unreviewed:
            allowed_states.add("unreviewed")
        if review_state not in allowed_states:
            raise ValueError(
                "Relation review must be accepted, disputed, rejected"
                + (", or unreviewed." if allow_unreviewed else ".")
            )
        normalized_rationale = rationale.strip()
        if len(normalized_rationale) < 3:
            raise ValueError("Relation review rationale must be at least 3 characters.")

        self._require_graph_schema(connection)
        edge = connection.execute(
            """
            SELECT edge.id, edge.source_node_id, edge.target_node_id,
                   edge.current_version_id,
                   version.source_node_version_id,
                   version.target_node_version_id
            FROM memory_graph_edges AS edge
            JOIN memory_graph_edge_versions AS version
              ON version.id = edge.current_version_id
             AND version.edge_id = edge.id
            WHERE edge.id = ? AND edge.lifecycle != 'purged'
            """,
            (edge_id,),
        ).fetchone()
        if edge is None:
            raise KeyError(edge_id)
        current_version_id = str(edge["current_version_id"])
        if current_version_id != expected_version_id:
            raise StaleGraphEdgeReviewError(
                "Stale graph edge review: "
                f"{edge_id} expected version {expected_version_id}, "
                f"but current version is {current_version_id}."
            )
        if review_state == "accepted":
            for node_id, pinned_version_id in (
                (
                    str(edge["source_node_id"]),
                    str(edge["source_node_version_id"]),
                ),
                (
                    str(edge["target_node_id"]),
                    str(edge["target_node_version_id"]),
                ),
            ):
                endpoint = self._node_review_state_in_transaction(
                    connection,
                    node_id,
                )
                if (
                    endpoint is None
                    or endpoint["currentVersionId"] != pinned_version_id
                    or endpoint["lifecycle"] != "active"
                    or (
                        endpoint["memoryId"] is None
                        and endpoint["reviewState"] != "accepted"
                    )
                ):
                    raise ValueError(
                        "A relation can only be accepted for its exact currently "
                        "accepted endpoint versions."
                    )

        now = utc_now()
        review_id = new_id("memory-graph-edge-review")
        connection.execute(
            """
            INSERT INTO memory_graph_edge_reviews(
                id, edge_id, edge_version_id, review_state, rationale,
                reviewed_by, source_ref, background_run_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_id,
                edge_id,
                current_version_id,
                review_state,
                normalized_rationale,
                actor,
                source_ref,
                background_run_id,
                now,
            ),
        )
        lifecycle = "active" if review_state == "accepted" else "candidate"
        connection.execute(
            """
            UPDATE memory_graph_edges
            SET lifecycle = ?, updated_at = ?
            WHERE id = ?
            """,
            (lifecycle, now, edge_id),
        )
        self._edge_event(
            connection,
            edge_id,
            "reviewed",
            actor,
            {
                "reviewId": review_id,
                "edgeVersionId": current_version_id,
                "reviewState": review_state,
                "rationale": normalized_rationale,
                "sourceRef": source_ref,
                "backgroundRunId": background_run_id,
            },
        )
        return {
            "reviewId": review_id,
            "candidateKind": "edge",
            "candidateId": edge_id,
            "candidateVersionId": current_version_id,
            "reviewState": review_state,
            "lifecycle": lifecycle,
        }

    def get_edge(self, edge_id: str) -> dict[str, Any]:
        with self.database.connect() as connection:
            relation_types = self._relation_types(connection)
            edges = self._edges(connection, relation_types, edge_ids=[edge_id])
        if not edges:
            raise KeyError(edge_id)
        return edges[0]

    def _review_state_in_transaction(
        self,
        connection: Any,
        candidate_kind: str,
        candidate_id: str,
    ) -> dict[str, Any]:
        configuration = {
            "entity": (
                "memory_graph_nodes",
                "memory_graph_node_reviews",
                "node_id",
                "node_version_id",
            ),
            "alias": (
                "memory_graph_aliases",
                "memory_graph_alias_reviews",
                "alias_id",
                "alias_version_id",
            ),
            "edge": (
                "memory_graph_edges",
                "memory_graph_edge_reviews",
                "edge_id",
                "edge_version_id",
            ),
        }.get(candidate_kind)
        if configuration is None:
            raise ValueError(f"Unsupported graph candidate kind: {candidate_kind}")
        target_table, review_table, target_column, version_column = configuration
        target = connection.execute(
            f"""
            SELECT id, lifecycle, current_version_id
            FROM {target_table}
            WHERE id = ? AND lifecycle != 'purged'
            """,
            (candidate_id,),
        ).fetchone()
        if target is None:
            raise KeyError(candidate_id)
        version_id = str(target["current_version_id"])
        review = connection.execute(
            f"""
            SELECT id, review_state, rationale, reviewed_by, source_ref,
                   background_run_id, created_at
            FROM {review_table}
            WHERE {target_column} = ? AND {version_column} = ?
            ORDER BY created_at DESC, rowid DESC
            LIMIT 1
            """,
            (candidate_id, version_id),
        ).fetchone()
        return {
            "candidateKind": candidate_kind,
            "candidateId": candidate_id,
            "currentVersionId": version_id,
            "lifecycle": str(target["lifecycle"]),
            "reviewState": (
                str(review["review_state"]) if review is not None else "unreviewed"
            ),
            "reviewId": str(review["id"]) if review is not None else None,
            "reviewRationale": (
                str(review["rationale"]) if review is not None else None
            ),
            "reviewedBy": (
                str(review["reviewed_by"]) if review is not None else None
            ),
            "reviewSourceRef": (
                str(review["source_ref"]) if review is not None else None
            ),
            "backgroundRunId": (
                str(review["background_run_id"])
                if review is not None and review["background_run_id"] is not None
                else None
            ),
            "reviewedAt": (
                str(review["created_at"]) if review is not None else None
            ),
        }

    def _node_review_state_in_transaction(
        self,
        connection: Any,
        node_id: str,
    ) -> dict[str, Any] | None:
        return next(
            (
                {
                    "candidateId": str(node["id"]),
                    "currentVersionId": str(node["currentVersionId"]),
                    "lifecycle": str(node["lifecycle"]),
                    "reviewState": str(node["reviewState"]),
                    "memoryId": node.get("memoryId"),
                }
                for node in self._nodes(connection)
                if str(node["id"]) == node_id
            ),
            None,
        )

    @staticmethod
    def _require_no_active_entity_dependents(
        connection: Any,
        node_id: str,
        node_version_id: str,
    ) -> None:
        alias = connection.execute(
            """
            SELECT alias.id
            FROM memory_graph_aliases AS alias
            JOIN memory_graph_alias_versions AS version
              ON version.id = alias.current_version_id
             AND version.alias_id = alias.id
            WHERE alias.entity_node_id = ?
              AND alias.lifecycle = 'active'
              AND version.entity_node_version_id = ?
            LIMIT 1
            """,
            (node_id, node_version_id),
        ).fetchone()
        edge = connection.execute(
            """
            SELECT edge.id
            FROM memory_graph_edges AS edge
            JOIN memory_graph_edge_versions AS version
              ON version.id = edge.current_version_id
             AND version.edge_id = edge.id
            WHERE edge.lifecycle = 'active'
              AND (
                    (
                        edge.source_node_id = ?
                        AND version.source_node_version_id = ?
                    )
                 OR (
                        edge.target_node_id = ?
                        AND version.target_node_version_id = ?
                    )
              )
            LIMIT 1
            """,
            (node_id, node_version_id, node_id, node_version_id),
        ).fetchone()
        if alias is not None or edge is not None:
            dependent_kind = "alias" if alias is not None else "edge"
            dependent_id = str((alias or edge)["id"])
            raise ValueError(
                "An accepted graph "
                f"{dependent_kind} ({dependent_id}) depends on this entity "
                "version; review the dependent record first."
            )

    def _nodes(self, connection: Any) -> list[dict[str, Any]]:
        if not self._table_exists(connection, "memory_graph_nodes"):
            return self._fallback_memory_nodes(connection)
        review_expression = "'unreviewed'"
        if self._table_exists(connection, "memory_graph_node_reviews"):
            review_expression = """
                COALESCE(
                    (
                        SELECT review.review_state
                        FROM memory_graph_node_reviews AS review
                        WHERE review.node_id = node.id
                          AND review.node_version_id = node.current_version_id
                        ORDER BY review.created_at DESC, review.rowid DESC
                        LIMIT 1
                    ),
                    (
                        SELECT memory_review.review_state
                        FROM memory_reviews AS memory_review
                        WHERE memory_review.memory_id = node.memory_id
                          AND memory_review.memory_version_id =
                              version.memory_version_id
                        ORDER BY memory_review.created_at DESC,
                                 memory_review.rowid DESC
                        LIMIT 1
                    ),
                    'unreviewed'
                )
            """
        rows = connection.execute(
            f"""
            SELECT node.id, node.node_kind, node.memory_id, node.lifecycle,
                   node.sensitivity, node.current_version_id, node.created_at,
                   node.updated_at, version.memory_version_id, version.label,
                   version.description, version.confidence,
                   version.confidence_basis, version.occurred_at_start,
                   version.occurred_at_end, version.time_precision,
                   version.time_basis, item.importance, item.kind AS memory_kind,
                   memory_version.content AS memory_content,
                   {review_expression} AS review_state
            FROM memory_graph_nodes AS node
            JOIN memory_graph_node_versions AS version
              ON version.id = node.current_version_id
            LEFT JOIN memory_items AS item ON item.id = node.memory_id
            LEFT JOIN memory_versions AS memory_version
              ON memory_version.id = version.memory_version_id
            ORDER BY node.updated_at DESC, node.id
            """
        ).fetchall()
        result: list[dict[str, Any]] = []
        wrapped_memory_ids: set[str] = set()
        accepted_aliases = self._accepted_aliases_by_entity(connection)
        for row in rows:
            node_id = str(row["id"])
            source_refs = self._refs(
                connection,
                "memory_graph_node_sources",
                "node_version_id",
                str(row["current_version_id"]),
            )
            consent_scopes = self._scopes(
                connection,
                "memory_graph_node_consent",
                "node_id",
                node_id,
            )
            memory_id = str(row["memory_id"]) if row["memory_id"] is not None else None
            if memory_id is not None:
                wrapped_memory_ids.add(memory_id)
            result.append(
                {
                    "id": node_id,
                    "type": str(row["node_kind"]),
                    "label": str(row["label"]),
                    "description": (
                        str(row["description"])
                        if row["description"] is not None and row["description"]
                        else str(row["memory_content"])
                        if row["memory_content"] is not None
                        else None
                    ),
                    "memoryId": memory_id,
                    "memoryVersionId": (
                        str(row["memory_version_id"])
                        if row["memory_version_id"] is not None
                        else None
                    ),
                    "currentVersionId": str(row["current_version_id"]),
                    "identityFacetId": None,
                    "lifecycle": str(row["lifecycle"]),
                    "reviewState": str(row["review_state"]),
                    "importance": (
                        str(row["importance"]) if row["importance"] is not None else None
                    ),
                    "confidence": (
                        float(row["confidence"])
                        if row["confidence"] is not None
                        else None
                    ),
                    "sensitivity": str(row["sensitivity"]),
                    "sourceRefs": source_refs,
                    "consentScopes": consent_scopes,
                    "aliases": accepted_aliases.get(node_id, []),
                    "createdAt": str(row["created_at"]),
                    "updatedAt": str(row["updated_at"]),
                    "degree": 0,
                    "isolated": True,
                    "metadata": {
                        "confidenceBasis": row["confidence_basis"],
                        "occurredAtStart": row["occurred_at_start"],
                        "occurredAtEnd": row["occurred_at_end"],
                        "timePrecision": row["time_precision"],
                        "timeBasis": row["time_basis"],
                        "memoryKind": row["memory_kind"],
                    },
                }
            )
        result.extend(
            self._fallback_memory_nodes(
                connection,
                exclude_memory_ids=wrapped_memory_ids,
            )
        )
        return result

    def _fallback_memory_nodes(
        self,
        connection: Any,
        *,
        exclude_memory_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        excluded = exclude_memory_ids or set()
        review_columns = self._columns(connection, "memory_reviews")
        if "memory_version_id" in review_columns:
            review_condition = (
                "review.memory_id = item.id "
                "AND review.memory_version_id = item.current_version_id"
            )
        else:
            review_condition = "review.memory_id = item.id"
        rows = connection.execute(
            f"""
            SELECT item.id, item.kind, item.subject, item.lifecycle,
                   item.importance, item.sensitivity, item.current_version_id,
                   item.created_at, item.updated_at, version.content,
                   version.confidence, version.confidence_basis,
                   COALESCE(
                       (
                           SELECT review.review_state
                           FROM memory_reviews AS review
                           WHERE {review_condition}
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ),
                       'unreviewed'
                   ) AS review_state
            FROM memory_items AS item
            JOIN memory_versions AS version ON version.id = item.current_version_id
            ORDER BY item.updated_at DESC, item.id
            """
        ).fetchall()
        result = []
        for row in rows:
            memory_id = str(row["id"])
            if memory_id in excluded:
                continue
            source_refs = [
                str(item["source_ref"])
                for item in connection.execute(
                    """
                    SELECT source_ref
                    FROM memory_sources
                    WHERE memory_version_id = ?
                    ORDER BY source_ref
                    """,
                    (row["current_version_id"],),
                ).fetchall()
            ]
            consent_scopes = [
                str(item["scope"])
                for item in connection.execute(
                    """
                    SELECT scope
                    FROM memory_consent
                    WHERE memory_id = ?
                    ORDER BY scope
                    """,
                    (memory_id,),
                ).fetchall()
            ]
            result.append(
                {
                    "id": f"memory:{memory_id}",
                    "type": str(row["kind"]),
                    "label": str(row["subject"]),
                    "description": str(row["content"]),
                    "memoryId": memory_id,
                    "memoryVersionId": str(row["current_version_id"]),
                    "currentVersionId": (
                        f"memory-node-version:{row['current_version_id']}"
                    ),
                    "identityFacetId": None,
                    "lifecycle": str(row["lifecycle"]),
                    "reviewState": str(row["review_state"]),
                    "importance": str(row["importance"]),
                    "confidence": float(row["confidence"]),
                    "sensitivity": str(row["sensitivity"]),
                    "sourceRefs": source_refs,
                    "consentScopes": consent_scopes,
                    "aliases": [],
                    "createdAt": str(row["created_at"]),
                    "updatedAt": str(row["updated_at"]),
                    "degree": 0,
                    "isolated": True,
                    "metadata": {
                        "confidenceBasis": str(row["confidence_basis"]),
                        "projection": "isolated_memory_wrapper",
                    },
                }
            )
        return result

    def _accepted_aliases_by_entity(
        self,
        connection: Any,
    ) -> dict[str, list[dict[str, Any]]]:
        if not self._table_exists(connection, "memory_graph_aliases"):
            return {}
        rows = connection.execute(
            """
            SELECT alias.id, alias.entity_node_id, version.alias_text,
                   version.alias_kind, version.confidence
            FROM memory_graph_aliases AS alias
            JOIN memory_graph_alias_versions AS version
              ON version.id = alias.current_version_id
             AND version.alias_id = alias.id
            WHERE alias.lifecycle = 'active'
              AND (
                  SELECT review.review_state
                  FROM memory_graph_alias_reviews AS review
                  WHERE review.alias_id = alias.id
                    AND review.alias_version_id = alias.current_version_id
                  ORDER BY review.created_at DESC, review.rowid DESC
                  LIMIT 1
              ) = 'accepted'
            ORDER BY alias.entity_node_id, version.alias_text, alias.id
            """
        ).fetchall()
        aliases_by_entity: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            aliases_by_entity.setdefault(str(row["entity_node_id"]), []).append(
                {
                    "id": str(row["id"]),
                    "text": str(row["alias_text"]),
                    "kind": str(row["alias_kind"]),
                    "confidence": float(row["confidence"]),
                }
            )
        return aliases_by_entity

    def _retrieval_aliases(self, connection: Any) -> list[dict[str, Any]]:
        if not self._table_exists(connection, "memory_graph_retrieval_aliases"):
            return []
        rows = connection.execute(
            """
            SELECT alias_id, entity_node_id, alias_text, alias_kind,
                   MAX(alias_confidence) AS alias_confidence
            FROM memory_graph_retrieval_aliases
            GROUP BY alias_id, entity_node_id, alias_text, alias_kind
            ORDER BY alias_text, alias_id
            """
        ).fetchall()
        return [
            {
                "aliasId": str(row["alias_id"]),
                "entityNodeId": str(row["entity_node_id"]),
                "aliasText": str(row["alias_text"]),
                "aliasKind": str(row["alias_kind"]),
                "confidence": float(row["alias_confidence"]),
            }
            for row in rows
        ]

    def _aliases(
        self,
        connection: Any,
        *,
        alias_ids: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._table_exists(connection, "memory_graph_aliases"):
            return []
        parameters: tuple[Any, ...] = ()
        where = ""
        requested_ids = list(alias_ids or ())
        if requested_ids:
            placeholders = ", ".join("?" for _ in requested_ids)
            where = f"WHERE alias.id IN ({placeholders})"
            parameters = tuple(requested_ids)
        rows = connection.execute(
            f"""
            SELECT alias.id, alias.entity_node_id, alias.normalized_alias,
                   alias.lifecycle, alias.sensitivity,
                   alias.current_version_id, alias.created_at,
                   alias.updated_at, version.entity_node_version_id,
                   version.alias_text, version.alias_kind, version.confidence,
                   version.confidence_basis, version.created_by,
                   COALESCE(
                       (
                           SELECT review.review_state
                           FROM memory_graph_alias_reviews AS review
                           WHERE review.alias_id = alias.id
                             AND review.alias_version_id =
                                 alias.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ),
                       'unreviewed'
                   ) AS review_state
            FROM memory_graph_aliases AS alias
            JOIN memory_graph_alias_versions AS version
              ON version.id = alias.current_version_id
            {where}
            ORDER BY alias.updated_at DESC, alias.id
            """,
            parameters,
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            alias_id = str(row["id"])
            current_version_id = str(row["current_version_id"])
            result.append(
                {
                    "id": alias_id,
                    "entityNodeId": str(row["entity_node_id"]),
                    "entityNodeVersionId": str(row["entity_node_version_id"]),
                    "alias": str(row["alias_text"]),
                    "normalizedAlias": str(row["normalized_alias"]),
                    "aliasKind": str(row["alias_kind"]),
                    "lifecycle": str(row["lifecycle"]),
                    "reviewState": str(row["review_state"]),
                    "confidence": float(row["confidence"]),
                    "sensitivity": str(row["sensitivity"]),
                    "currentVersionId": current_version_id,
                    "sourceRefs": self._refs(
                        connection,
                        "memory_graph_alias_sources",
                        "alias_version_id",
                        current_version_id,
                    ),
                    "consentScopes": self._scopes(
                        connection,
                        "memory_graph_alias_consent",
                        "alias_id",
                        alias_id,
                    ),
                    "createdAt": str(row["created_at"]),
                    "updatedAt": str(row["updated_at"]),
                    "metadata": {
                        "confidenceBasis": str(row["confidence_basis"]),
                        "createdBy": str(row["created_by"]),
                    },
                }
            )
        return result

    def _edges(
        self,
        connection: Any,
        relation_types: dict[str, dict[str, Any]],
        *,
        edge_ids: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._table_exists(connection, "memory_graph_edges"):
            return []
        parameters: tuple[Any, ...] = ()
        where = ""
        requested_ids = list(edge_ids or ())
        if requested_ids:
            placeholders = ", ".join("?" for _ in requested_ids)
            where = f"WHERE edge.id IN ({placeholders})"
            parameters = tuple(requested_ids)
        rows = connection.execute(
            f"""
            SELECT edge.id, edge.source_node_id, edge.target_node_id,
                   edge.relation_type, edge.lifecycle, edge.sensitivity,
                   edge.current_version_id, edge.created_at, edge.updated_at,
                   version.assertion, version.confidence,
                   version.confidence_basis, version.valid_from, version.valid_to,
                   version.time_precision, version.time_basis,
                   COALESCE(
                       (
                           SELECT review.review_state
                           FROM memory_graph_edge_reviews AS review
                           WHERE review.edge_id = edge.id
                             AND review.edge_version_id = edge.current_version_id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ),
                       'unreviewed'
                   ) AS review_state
            FROM memory_graph_edges AS edge
            JOIN memory_graph_edge_versions AS version
              ON version.id = edge.current_version_id
            {where}
            ORDER BY edge.updated_at DESC, edge.id
            """,
            parameters,
        ).fetchall()
        retrieval_ids: set[str] = set()
        if self._table_exists(connection, "memory_graph_retrieval_edges"):
            view_columns = self._columns(connection, "memory_graph_retrieval_edges")
            if "edge_id" in view_columns:
                retrieval_ids = {
                    str(row["edge_id"])
                    for row in connection.execute(
                        "SELECT edge_id FROM memory_graph_retrieval_edges"
                    ).fetchall()
                }
        result = []
        for row in rows:
            edge_id = str(row["id"])
            relation = relation_types.get(
                str(row["relation_type"]),
                {
                    "displayName": str(row["relation_type"]),
                    "inverseLabel": None,
                    "directed": True,
                    "retrievalEligible": False,
                },
            )
            result.append(
                {
                    "id": edge_id,
                    "sourceId": str(row["source_node_id"]),
                    "targetId": str(row["target_node_id"]),
                    "relationType": str(row["relation_type"]),
                    "label": relation["displayName"],
                    "inverseLabel": relation["inverseLabel"],
                    "directed": relation["directed"],
                    "lifecycle": str(row["lifecycle"]),
                    "reviewState": str(row["review_state"]),
                    "confidence": float(row["confidence"]),
                    "sensitivity": str(row["sensitivity"]),
                    "retrievalEligible": edge_id in retrieval_ids,
                    "currentVersionId": str(row["current_version_id"]),
                    "rationale": str(row["assertion"]),
                    "sourceRefs": self._refs(
                        connection,
                        "memory_graph_edge_sources",
                        "edge_version_id",
                        str(row["current_version_id"]),
                    ),
                    "consentScopes": self._scopes(
                        connection,
                        "memory_graph_edge_consent",
                        "edge_id",
                        edge_id,
                    ),
                    "createdAt": str(row["created_at"]),
                    "updatedAt": str(row["updated_at"]),
                    "metadata": {
                        "assertion": row["assertion"],
                        "confidenceBasis": row["confidence_basis"],
                        "validFrom": row["valid_from"],
                        "validTo": row["valid_to"],
                        "timePrecision": row["time_precision"],
                        "timeBasis": row["time_basis"],
                    },
                }
            )
        return result

    def _relation_types(self, connection: Any) -> dict[str, dict[str, Any]]:
        if not self._table_exists(connection, "memory_graph_relation_types"):
            return {}
        rows = connection.execute(
            """
            SELECT key, display_name, description, directionality,
                   retrieval_eligible, lifecycle
            FROM memory_graph_relation_types
            ORDER BY display_name, key
            """
        ).fetchall()
        return {
            str(row["key"]): {
                "key": str(row["key"]),
                "displayName": str(row["display_name"]),
                "inverseLabel": (
                    str(row["display_name"])
                    if str(row["directionality"]) != "directed"
                    else None
                ),
                "description": (
                    str(row["description"])
                    if row["description"] is not None
                    else None
                ),
                "directed": str(row["directionality"]) == "directed",
                "retrievalEligible": bool(row["retrieval_eligible"]),
                "lifecycle": str(row["lifecycle"]),
            }
            for row in rows
        }

    def _node_scopes(self, connection: Any, node_id: str) -> set[str]:
        return set(
            self._scopes(
                connection,
                "memory_graph_node_consent",
                "node_id",
                node_id,
            )
        )

    @staticmethod
    def _node_matches(node: dict[str, Any], normalized_query: str) -> bool:
        values = [
            node["label"],
            node.get("description") or "",
            node["type"],
            node.get("importance") or "",
            node.get("reviewState") or "",
            *node.get("sourceRefs", []),
            *[
                alias.get("text", "")
                for alias in node.get("aliases", [])
                if isinstance(alias, dict)
            ],
        ]
        return any(normalized_query in str(value).casefold() for value in values)

    @staticmethod
    def _adjacency(edges: list[dict[str, Any]]) -> dict[str, set[str]]:
        adjacency: dict[str, set[str]] = {}
        for edge in edges:
            adjacency.setdefault(edge["sourceId"], set()).add(edge["targetId"])
            adjacency.setdefault(edge["targetId"], set()).add(edge["sourceId"])
        return adjacency

    @staticmethod
    def _degree(edges: list[dict[str, Any]]) -> dict[str, int]:
        degree: dict[str, int] = {}
        for edge in edges:
            degree[edge["sourceId"]] = degree.get(edge["sourceId"], 0) + 1
            degree[edge["targetId"]] = degree.get(edge["targetId"], 0) + 1
        return degree

    @staticmethod
    def _bounded_neighborhood(
        root_id: str,
        adjacency: dict[str, set[str]],
        depth: int,
    ) -> set[str]:
        visited = {root_id}
        queue: deque[tuple[str, int]] = deque([(root_id, 0)])
        while queue:
            node_id, current_depth = queue.popleft()
            if current_depth >= depth:
                continue
            for neighbor in adjacency.get(node_id, ()):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                queue.append((neighbor, current_depth + 1))
        return visited

    @staticmethod
    def _most_restrictive_sensitivity(*values: str) -> str:
        rank = {
            "normal": 0,
            "personal": 1,
            "relational": 2,
            "sensitive": 3,
            "restricted": 4,
        }
        return max(values, key=lambda value: rank.get(value, 2))

    def _validated_memory_evidence(
        self,
        connection: Any,
        source_refs: Iterable[str],
    ) -> list[dict[str, Any]]:
        normalized_refs = [str(item).strip() for item in source_refs]
        if (
            not normalized_refs
            or len(normalized_refs) > self.MAX_EVIDENCE_REFS
            or len(set(normalized_refs)) != len(normalized_refs)
        ):
            raise ValueError(
                "Entity and alias evidence requires 1 to "
                f"{self.MAX_EVIDENCE_REFS} distinct current memory-version refs."
            )
        version_ids: list[str] = []
        for source_ref in normalized_refs:
            if not source_ref.startswith("memory-version:"):
                raise ValueError(
                    "Entity and alias evidence refs must use "
                    "memory-version:<exact-version-id>."
                )
            version_id = source_ref.removeprefix("memory-version:")
            if not version_id:
                raise ValueError("Memory-version evidence refs cannot be empty.")
            version_ids.append(version_id)

        placeholders = ", ".join("?" for _ in version_ids)
        rows = connection.execute(
            f"""
            SELECT version.id AS memory_version_id, item.id AS memory_id,
                   item.current_version_id, item.lifecycle, item.sensitivity,
                   COALESCE(
                       (
                           SELECT review.review_state
                           FROM memory_reviews AS review
                           WHERE review.memory_id = item.id
                             AND review.memory_version_id = version.id
                           ORDER BY review.created_at DESC, review.rowid DESC
                           LIMIT 1
                       ),
                       'unreviewed'
                   ) AS review_state
            FROM memory_versions AS version
            JOIN memory_items AS item ON item.id = version.memory_id
            WHERE version.id IN ({placeholders})
            """,
            tuple(version_ids),
        ).fetchall()
        by_version = {str(row["memory_version_id"]): row for row in rows}
        evidence: list[dict[str, Any]] = []
        for source_ref, version_id in sorted(
            zip(normalized_refs, version_ids, strict=True)
        ):
            row = by_version.get(version_id)
            if row is None:
                raise ValueError(f"Unknown memory-version evidence: {version_id}")
            if (
                str(row["current_version_id"]) != version_id
                or str(row["lifecycle"]) != "active"
            ):
                raise ValueError(
                    "Entity and alias evidence must cite current active "
                    f"memory versions: {version_id}"
                )
            if str(row["review_state"]) != "accepted":
                raise ValueError(
                    "Entity and alias evidence must already be accepted: "
                    f"{version_id}"
                )
            consent_scopes = set(
                self._scopes(
                    connection,
                    "memory_consent",
                    "memory_id",
                    str(row["memory_id"]),
                )
            )
            if "store" not in consent_scopes:
                raise ValueError(
                    "Entity and alias evidence requires memory storage consent: "
                    f"{version_id}"
                )
            evidence.append(
                {
                    "source_ref": source_ref,
                    "memory_version_id": version_id,
                    "memory_id": str(row["memory_id"]),
                    "sensitivity": str(row["sensitivity"]),
                    "consent_scopes": consent_scopes,
                }
            )
        return evidence

    @staticmethod
    def _evidence_scopes(evidence: Iterable[dict[str, Any]]) -> set[str]:
        scope_sets = [
            set(item.get("consent_scopes") or ())
            for item in evidence
        ]
        if not scope_sets:
            return set()
        return set.intersection(*scope_sets)

    @staticmethod
    def _normalize_alias(value: str) -> str:
        normalized = unicodedata.normalize("NFKC", value).casefold()
        return " ".join(normalized.split())

    @staticmethod
    def _node_event(
        connection: Any,
        node_id: str,
        event_type: str,
        actor: str,
        metadata: dict[str, Any],
    ) -> None:
        connection.execute(
            """
            INSERT INTO memory_graph_node_events(
                id, node_id, event_type, actor, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                new_id("memory-graph-node-event"),
                node_id,
                event_type,
                actor,
                json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                utc_now(),
            ),
        )

    @staticmethod
    def _alias_event(
        connection: Any,
        alias_id: str,
        event_type: str,
        actor: str,
        metadata: dict[str, Any],
    ) -> None:
        connection.execute(
            """
            INSERT INTO memory_graph_alias_events(
                id, alias_id, event_type, actor, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                new_id("memory-graph-alias-event"),
                alias_id,
                event_type,
                actor,
                json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                utc_now(),
            ),
        )

    @staticmethod
    def _edge_event(
        connection: Any,
        edge_id: str,
        event_type: str,
        actor: str,
        metadata: dict[str, Any],
    ) -> None:
        connection.execute(
            """
            INSERT INTO memory_graph_edge_events(
                id, edge_id, event_type, actor, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                new_id("memory-graph-edge-event"),
                edge_id,
                event_type,
                actor,
                json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                utc_now(),
            ),
        )

    @staticmethod
    def _refs(
        connection: Any,
        table: str,
        id_column: str,
        identifier: str,
    ) -> list[str]:
        if not MemoryGraphService._table_exists(connection, table):
            return []
        return [
            str(row["source_ref"])
            for row in connection.execute(
                f"""
                SELECT source_ref
                FROM {table}
                WHERE {id_column} = ?
                ORDER BY source_ref
                """,
                (identifier,),
            ).fetchall()
        ]

    @staticmethod
    def _scopes(
        connection: Any,
        table: str,
        id_column: str,
        identifier: str,
    ) -> list[str]:
        if not MemoryGraphService._table_exists(connection, table):
            return []
        return [
            str(row["scope"])
            for row in connection.execute(
                f"""
                SELECT scope
                FROM {table}
                WHERE {id_column} = ?
                ORDER BY scope
                """,
                (identifier,),
            ).fetchall()
        ]

    @staticmethod
    def _require_graph_schema(connection: Any) -> None:
        required = {
            "memory_graph_relation_types",
            "memory_graph_nodes",
            "memory_graph_node_versions",
            "memory_graph_node_sources",
            "memory_graph_node_consent",
            "memory_graph_node_reviews",
            "memory_graph_node_events",
            "memory_graph_edges",
            "memory_graph_edge_versions",
            "memory_graph_edge_sources",
            "memory_graph_edge_consent",
            "memory_graph_edge_reviews",
            "memory_graph_edge_events",
            "memory_graph_aliases",
            "memory_graph_alias_versions",
            "memory_graph_alias_sources",
            "memory_graph_alias_consent",
            "memory_graph_alias_reviews",
            "memory_graph_alias_events",
        }
        missing = sorted(
            table
            for table in required
            if not MemoryGraphService._table_exists(connection, table)
        )
        if missing:
            raise ValueError(
                "Memory graph schema is not initialized: " + ", ".join(missing)
            )

    @staticmethod
    def _table_exists(connection: Any, name: str) -> bool:
        return (
            connection.execute(
                """
                SELECT 1
                FROM sqlite_schema
                WHERE name = ? AND type IN ('table', 'view')
                """,
                (name,),
            ).fetchone()
            is not None
        )

    @staticmethod
    def _columns(connection: Any, table: str) -> set[str]:
        if not MemoryGraphService._table_exists(connection, table):
            return set()
        return {
            str(row["name"])
            for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
