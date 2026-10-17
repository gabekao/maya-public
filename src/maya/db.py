from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from maya.util import canonical_json, new_id, sha256_text, stable_id, utc_now


def _quoted_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _without_unique_column_constraint(
    create_sql: str,
    *,
    table_name: str,
    temporary_name: str,
    column_name: str,
) -> str:
    opening = create_sql.find("(")
    closing = create_sql.rfind(")")
    if opening < 0 or closing <= opening:
        raise RuntimeError(f"Unable to parse CREATE TABLE for {table_name}")
    body = create_sql[opening + 1 : closing]
    items: list[str] = []
    start = 0
    depth = 0
    quote: str | None = None
    for index, character in enumerate(body):
        if quote is not None:
            if quote == "]":
                if character == "]":
                    quote = None
            elif character == quote:
                if index + 1 < len(body) and body[index + 1] == quote:
                    continue
                quote = None
            continue
        if character in {'"', "'", "`"}:
            quote = character
        elif character == "[":
            quote = "]"
        elif character == "(":
            depth += 1
        elif character == ")":
            depth = max(0, depth - 1)
        elif character == "," and depth == 0:
            items.append(body[start:index])
            start = index + 1
    items.append(body[start:])

    quoted_column = re.escape(column_name)
    retained: list[str] = []
    removed = False
    for item in items:
        stripped = item.strip()
        if re.match(
            rf"(?is)^(?:CONSTRAINT\s+\S+\s+)?UNIQUE\s*\(\s*"
            rf"(?:[`\"\[])?{quoted_column}(?:[`\"\]])?\s*\)$",
            stripped,
        ):
            removed = True
            continue
        if re.match(
            rf"(?is)^(?:[`\"\[])?{quoted_column}(?:[`\"\]])?\b",
            stripped,
        ) and re.search(r"(?i)\bUNIQUE\b", stripped):
            item = re.sub(r"(?i)\bUNIQUE\b", "", item, count=1)
            removed = True
        retained.append(item)
    if not removed:
        raise RuntimeError(
            f"Unable to remove legacy UNIQUE({column_name}) constraint"
        )
    rebuilt = (
        create_sql[: opening + 1]
        + ",".join(retained)
        + create_sql[closing:]
    )
    table_pattern = (
        rf"(?is)^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
        rf"(?:{re.escape(table_name)}|[`\"\[]"
        rf"{re.escape(table_name)}[`\"\]])"
    )
    return re.sub(
        table_pattern,
        f"CREATE TABLE {_quoted_identifier(temporary_name)}",
        rebuilt,
        count=1,
    )


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS app_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS main_prompt_versions (
    id TEXT PRIMARY KEY,
    version_no INTEGER NOT NULL UNIQUE,
    content TEXT NOT NULL,
    lifecycle TEXT NOT NULL CHECK (lifecycle IN ('active', 'superseded')),
    created_by TEXT NOT NULL,
    rationale TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    created_session_id TEXT REFERENCES sessions(id),
    created_at TEXT NOT NULL,
    activated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_main_prompt_one_active
ON main_prompt_versions(lifecycle) WHERE lifecycle = 'active';

CREATE TABLE IF NOT EXISTS consent_grants (
    id TEXT PRIMARY KEY,
    principal TEXT NOT NULL,
    scopes_json TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('active', 'revoked')),
    evidence TEXT NOT NULL,
    granted_at TEXT NOT NULL,
    revoked_at TEXT
);

CREATE TABLE IF NOT EXISTS identity_snapshots (
    id TEXT PRIMARY KEY,
    version TEXT NOT NULL,
    content_json TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    lifecycle TEXT NOT NULL CHECK (
        lifecycle IN ('active', 'superseded', 'rolled_back')
    ),
    parent_hash TEXT,
    rationale TEXT NOT NULL,
    created_at TEXT NOT NULL,
    activated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_identity_one_active
ON identity_snapshots(lifecycle) WHERE lifecycle = 'active';

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('active', 'closed')),
    identity_hash TEXT NOT NULL,
    continued_from_session_id TEXT REFERENCES sessions(id),
    conversation_brain TEXT NOT NULL DEFAULT 'deepseek'
        CHECK (conversation_brain IN ('glm', 'deepseek')),
    started_at TEXT NOT NULL,
    ended_at TEXT,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS transcript_turns (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    delivery_state TEXT NOT NULL DEFAULT 'complete',
    heard_through INTEGER,
    delivery_plan_json TEXT,
    delivery_plan_authored INTEGER CHECK (
        delivery_plan_authored IS NULL OR delivery_plan_authored IN (0, 1)
    ),
    delivery_plan_source TEXT CHECK (
        delivery_plan_source IS NULL OR delivery_plan_source IN (
            'deepseek', 'gemma_rescue', 'neutral_deadline', 'mixed'
        )
    ),
    author_provider TEXT,
    author_model TEXT,
    authority_role TEXT CHECK (
        authority_role IS NULL OR authority_role IN (
            'non_authoritative_preamble', 'authoritative_answer'
        )
    ),
    reasoning_content TEXT,
    authorship_cycle_id TEXT,
    voice_segment_kind TEXT CHECK (
        voice_segment_kind IS NULL OR voice_segment_kind IN (
            'bridge', 'continuation', 'repair', 'clarification'
        )
    ),
    triggering_revision_id TEXT
        REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL,
    trigger_kind TEXT,
    trigger_ref TEXT,
    initiated_at TEXT,
    retention_mode TEXT NOT NULL DEFAULT 'fixed',
    expires_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(session_id, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_sessions_status
ON sessions(status);

CREATE TABLE IF NOT EXISTS transcript_turn_revisions (
    id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL REFERENCES transcript_turns(id) ON DELETE CASCADE,
    revision_no INTEGER NOT NULL CHECK (revision_no >= 1),
    content TEXT NOT NULL,
    source_kind TEXT NOT NULL CHECK (
        source_kind IN (
            'legacy', 'typed', 'moonshine_fast', 'whisper_candidate',
            'gemma_e4', 'supervisor', 'user_edit'
        )
    ),
    lifecycle TEXT NOT NULL CHECK (
        lifecycle IN ('candidate', 'active', 'superseded', 'rejected')
    ),
    parent_revision_id TEXT
        REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL,
    provider TEXT,
    model TEXT,
    model_revision TEXT,
    change_class TEXT NOT NULL DEFAULT 'initial' CHECK (
        change_class IN ('initial', 'surface', 'lexical', 'material')
    ),
    confidence REAL CHECK (
        confidence IS NULL OR (confidence >= 0 AND confidence <= 1)
    ),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    activated_at TEXT,
    UNIQUE(turn_id, revision_no)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_transcript_revision_one_active
ON transcript_turn_revisions(turn_id)
WHERE lifecycle = 'active';

CREATE INDEX IF NOT EXISTS idx_transcript_revisions_turn_created
ON transcript_turn_revisions(turn_id, created_at);

CREATE TABLE IF NOT EXISTS transcript_refinement_jobs (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    user_turn_id TEXT NOT NULL
        REFERENCES transcript_turns(id) ON DELETE CASCADE,
    capture_id TEXT,
    fast_revision_id TEXT NOT NULL
        REFERENCES transcript_turn_revisions(id) ON DELETE CASCADE,
    whisper_revision_id TEXT
        REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL,
    supervisor_revision_id TEXT
        REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL,
    selected_revision_id TEXT
        REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'queued', 'running', 'complete', 'needs_confirmation',
            'error', 'cancelled', 'expired'
        )
    ),
    provider TEXT,
    model TEXT,
    model_revision TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_transcript_refinement_turn_created
ON transcript_refinement_jobs(user_turn_id, created_at);

CREATE TABLE IF NOT EXISTS provider_usage_events (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    turn_id TEXT REFERENCES transcript_turns(id) ON DELETE SET NULL,
    operation_id TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    purpose TEXT NOT NULL,
    provider_request_id TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    characters INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    raw_usage_json TEXT NOT NULL,
    pricing_snapshot_json TEXT NOT NULL,
    cost_usd TEXT,
    accuracy TEXT NOT NULL CHECK (
        accuracy IN ('exact', 'estimated', 'reconciled', 'unknown')
    ),
    created_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_provider_usage_request
ON provider_usage_events(provider, provider_request_id)
WHERE provider_request_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_provider_usage_session_created
ON provider_usage_events(session_id, created_at);

CREATE TABLE IF NOT EXISTS transcript_turn_tombstones (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    ordinal INTEGER NOT NULL,
    role TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    purged_at TEXT NOT NULL,
    UNIQUE(session_id, ordinal)
);

CREATE TABLE IF NOT EXISTS session_handoffs (
    id TEXT PRIMARY KEY,
    source_session_id TEXT NOT NULL UNIQUE
        REFERENCES sessions(id) ON DELETE CASCADE,
    identity_hash TEXT NOT NULL,
    summary TEXT NOT NULL,
    current_position TEXT NOT NULL,
    open_loops_json TEXT NOT NULL,
    source_turn_ids_json TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS historical_sources (
    id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    lifecycle TEXT NOT NULL CHECK (
        lifecycle IN ('quarantined', 'classified', 'active', 'soft_deleted', 'purged')
    ),
    retention_mode TEXT NOT NULL,
    expires_at TEXT,
    consent_scopes_json TEXT NOT NULL,
    raw_content TEXT,
    metadata_json TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    soft_deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS source_segments (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES historical_sources(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    UNIQUE(source_id, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_segments_content_hash ON source_segments(content_hash);

CREATE INDEX IF NOT EXISTS idx_historical_sources_imported_at
ON historical_sources(imported_at);

CREATE TABLE IF NOT EXISTS memory_items (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    subject TEXT NOT NULL,
    lifecycle TEXT NOT NULL CHECK (
        lifecycle IN ('candidate', 'staged', 'active', 'superseded', 'soft_deleted', 'purged')
    ),
    importance TEXT NOT NULL,
    sensitivity TEXT NOT NULL,
    current_version_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    soft_deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS memory_versions (
    id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
    version_no INTEGER NOT NULL,
    content TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    confidence_basis TEXT NOT NULL,
    claim_metadata_json TEXT NOT NULL DEFAULT '{}',
    legacy_json TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(memory_id, version_no)
);

CREATE INDEX IF NOT EXISTS idx_memory_items_lifecycle_updated
ON memory_items(lifecycle, updated_at);

CREATE TABLE IF NOT EXISTS memory_sources (
    memory_version_id TEXT NOT NULL REFERENCES memory_versions(id) ON DELETE CASCADE,
    source_ref TEXT NOT NULL,
    PRIMARY KEY(memory_version_id, source_ref)
);

CREATE TABLE IF NOT EXISTS memory_consent (
    memory_id TEXT NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
    scope TEXT NOT NULL,
    PRIMARY KEY(memory_id, scope)
);

CREATE TABLE IF NOT EXISTS memory_events (
    id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_reviews (
    id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
    memory_version_id TEXT NOT NULL REFERENCES memory_versions(id) ON DELETE CASCADE,
    background_run_id TEXT,
    review_state TEXT NOT NULL CHECK (
        review_state IN (
            'unreviewed', 'unsure', 'accepted', 'disputed', 'rejected'
        )
    ),
    rationale TEXT NOT NULL,
    reviewed_by TEXT NOT NULL,
    reviewed_session_id TEXT REFERENCES sessions(id),
    source_ref TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_reviews_memory_created
ON memory_reviews(memory_id, created_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    memory_id UNINDEXED,
    content,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS memory_embedding_models (
    id TEXT PRIMARY KEY,
    engine TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    artifact_hash TEXT NOT NULL,
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    dtype TEXT NOT NULL,
    normalized INTEGER NOT NULL CHECK (normalized IN (0, 1)),
    query_instruction TEXT NOT NULL DEFAULT '',
    lifecycle TEXT NOT NULL CHECK (lifecycle IN ('active', 'deprecated')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_version_embeddings (
    memory_version_id TEXT NOT NULL
        REFERENCES memory_versions(id) ON DELETE CASCADE,
    model_id TEXT NOT NULL
        REFERENCES memory_embedding_models(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    vector_blob BLOB NOT NULL,
    vector_hash TEXT NOT NULL,
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    l2_norm REAL NOT NULL CHECK (l2_norm >= 0),
    created_at TEXT NOT NULL,
    PRIMARY KEY(memory_version_id, model_id)
);

CREATE INDEX IF NOT EXISTS idx_memory_version_embeddings_model_created
ON memory_version_embeddings(model_id, created_at);

CREATE TABLE IF NOT EXISTS memory_graph_relation_types (
    key TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL,
    directionality TEXT NOT NULL CHECK (
        directionality IN ('directed', 'symmetric')
    ),
    retrieval_eligible INTEGER NOT NULL DEFAULT 0 CHECK (
        retrieval_eligible IN (0, 1)
    ),
    lifecycle TEXT NOT NULL CHECK (
        lifecycle IN ('candidate', 'active', 'deprecated')
    ),
    created_by TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_graph_nodes (
    id TEXT PRIMARY KEY,
    node_kind TEXT NOT NULL,
    memory_id TEXT UNIQUE REFERENCES memory_items(id) ON DELETE CASCADE,
    lifecycle TEXT NOT NULL CHECK (
        lifecycle IN (
            'candidate', 'staged', 'active', 'superseded',
            'soft_deleted', 'purged'
        )
    ),
    sensitivity TEXT NOT NULL,
    current_version_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    soft_deleted_at TEXT,
    CHECK (
        (node_kind = 'memory' AND memory_id IS NOT NULL)
        OR (node_kind != 'memory' AND memory_id IS NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_nodes_kind_lifecycle
ON memory_graph_nodes(node_kind, lifecycle, updated_at);

CREATE TABLE IF NOT EXISTS memory_graph_node_versions (
    id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL REFERENCES memory_graph_nodes(id) ON DELETE CASCADE,
    memory_version_id TEXT UNIQUE
        REFERENCES memory_versions(id) ON DELETE CASCADE,
    version_no INTEGER NOT NULL,
    label TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    confidence_basis TEXT NOT NULL,
    occurred_at_start TEXT,
    occurred_at_end TEXT,
    time_precision TEXT NOT NULL CHECK (
        time_precision IN (
            'unknown', 'exact', 'day', 'month', 'year',
            'approximate', 'interval'
        )
    ),
    time_basis TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(node_id, version_no),
    CHECK (occurred_at_end IS NULL OR occurred_at_start IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_node_versions_node_created
ON memory_graph_node_versions(node_id, created_at);

CREATE INDEX IF NOT EXISTS idx_memory_graph_node_versions_memory_version
ON memory_graph_node_versions(memory_version_id);

CREATE TABLE IF NOT EXISTS memory_graph_node_sources (
    node_version_id TEXT NOT NULL
        REFERENCES memory_graph_node_versions(id) ON DELETE CASCADE,
    source_ref TEXT NOT NULL,
    memory_version_id TEXT
        REFERENCES memory_versions(id) ON DELETE CASCADE,
    PRIMARY KEY(node_version_id, source_ref)
);

CREATE TABLE IF NOT EXISTS memory_graph_node_consent (
    node_id TEXT NOT NULL REFERENCES memory_graph_nodes(id) ON DELETE CASCADE,
    scope TEXT NOT NULL,
    PRIMARY KEY(node_id, scope)
);

CREATE TABLE IF NOT EXISTS memory_graph_node_reviews (
    id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL REFERENCES memory_graph_nodes(id) ON DELETE CASCADE,
    node_version_id TEXT NOT NULL
        REFERENCES memory_graph_node_versions(id) ON DELETE CASCADE,
    review_state TEXT NOT NULL CHECK (
        review_state IN ('unreviewed', 'accepted', 'disputed', 'rejected')
    ),
    rationale TEXT NOT NULL,
    reviewed_by TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    background_run_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_node_reviews_version_created
ON memory_graph_node_reviews(node_version_id, created_at);

CREATE TABLE IF NOT EXISTS memory_graph_node_events (
    id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_graph_edges (
    id TEXT PRIMARY KEY,
    source_node_id TEXT NOT NULL
        REFERENCES memory_graph_nodes(id) ON DELETE CASCADE,
    target_node_id TEXT NOT NULL
        REFERENCES memory_graph_nodes(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL
        REFERENCES memory_graph_relation_types(key) ON UPDATE CASCADE,
    lifecycle TEXT NOT NULL CHECK (
        lifecycle IN (
            'candidate', 'staged', 'active', 'superseded',
            'soft_deleted', 'purged'
        )
    ),
    sensitivity TEXT NOT NULL,
    current_version_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    soft_deleted_at TEXT,
    UNIQUE(source_node_id, target_node_id, relation_type),
    CHECK(source_node_id != target_node_id)
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_edges_source_lifecycle
ON memory_graph_edges(source_node_id, lifecycle, relation_type);

CREATE INDEX IF NOT EXISTS idx_memory_graph_edges_target_lifecycle
ON memory_graph_edges(target_node_id, lifecycle, relation_type);

CREATE TABLE IF NOT EXISTS memory_graph_edge_versions (
    id TEXT PRIMARY KEY,
    edge_id TEXT NOT NULL REFERENCES memory_graph_edges(id) ON DELETE CASCADE,
    version_no INTEGER NOT NULL,
    source_node_version_id TEXT NOT NULL
        REFERENCES memory_graph_node_versions(id) ON DELETE CASCADE,
    target_node_version_id TEXT NOT NULL
        REFERENCES memory_graph_node_versions(id) ON DELETE CASCADE,
    assertion TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    confidence_basis TEXT NOT NULL,
    valid_from TEXT,
    valid_to TEXT,
    time_precision TEXT NOT NULL CHECK (
        time_precision IN (
            'unknown', 'exact', 'day', 'month', 'year',
            'approximate', 'interval'
        )
    ),
    time_basis TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(edge_id, version_no),
    CHECK(valid_to IS NULL OR valid_from IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_edge_versions_edge_created
ON memory_graph_edge_versions(edge_id, created_at);

CREATE TABLE IF NOT EXISTS memory_graph_edge_sources (
    edge_version_id TEXT NOT NULL
        REFERENCES memory_graph_edge_versions(id) ON DELETE CASCADE,
    source_ref TEXT NOT NULL,
    memory_version_id TEXT
        REFERENCES memory_versions(id) ON DELETE SET NULL,
    PRIMARY KEY(edge_version_id, source_ref)
);

CREATE TABLE IF NOT EXISTS memory_graph_edge_consent (
    edge_id TEXT NOT NULL REFERENCES memory_graph_edges(id) ON DELETE CASCADE,
    scope TEXT NOT NULL,
    PRIMARY KEY(edge_id, scope)
);

CREATE TABLE IF NOT EXISTS memory_graph_edge_reviews (
    id TEXT PRIMARY KEY,
    edge_id TEXT NOT NULL REFERENCES memory_graph_edges(id) ON DELETE CASCADE,
    edge_version_id TEXT NOT NULL
        REFERENCES memory_graph_edge_versions(id) ON DELETE CASCADE,
    review_state TEXT NOT NULL CHECK (
        review_state IN ('unreviewed', 'accepted', 'disputed', 'rejected')
    ),
    rationale TEXT NOT NULL,
    reviewed_by TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    background_run_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_edge_reviews_version_created
ON memory_graph_edge_reviews(edge_version_id, created_at);

CREATE TABLE IF NOT EXISTS memory_graph_edge_events (
    id TEXT PRIMARY KEY,
    edge_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_graph_aliases (
    id TEXT PRIMARY KEY,
    entity_node_id TEXT NOT NULL
        REFERENCES memory_graph_nodes(id) ON DELETE CASCADE,
    normalized_alias TEXT NOT NULL,
    lifecycle TEXT NOT NULL CHECK (
        lifecycle IN (
            'candidate', 'staged', 'active', 'superseded',
            'soft_deleted', 'purged'
        )
    ),
    sensitivity TEXT NOT NULL,
    current_version_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    soft_deleted_at TEXT,
    UNIQUE(entity_node_id, normalized_alias)
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_aliases_normalized_lifecycle
ON memory_graph_aliases(normalized_alias, lifecycle, updated_at);

CREATE TABLE IF NOT EXISTS memory_graph_alias_versions (
    id TEXT PRIMARY KEY,
    alias_id TEXT NOT NULL
        REFERENCES memory_graph_aliases(id) ON DELETE CASCADE,
    version_no INTEGER NOT NULL,
    entity_node_version_id TEXT NOT NULL
        REFERENCES memory_graph_node_versions(id) ON DELETE CASCADE,
    alias_text TEXT NOT NULL,
    alias_kind TEXT NOT NULL CHECK (
        alias_kind IN (
            'name', 'nickname', 'handle', 'role', 'abbreviation',
            'former_name', 'description', 'generic', 'pronoun', 'other'
        )
    ),
    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    confidence_basis TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(alias_id, version_no)
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_alias_versions_alias_created
ON memory_graph_alias_versions(alias_id, created_at);

CREATE INDEX IF NOT EXISTS idx_memory_graph_alias_versions_entity_version
ON memory_graph_alias_versions(entity_node_version_id);

CREATE TABLE IF NOT EXISTS memory_graph_alias_sources (
    alias_version_id TEXT NOT NULL
        REFERENCES memory_graph_alias_versions(id) ON DELETE CASCADE,
    source_ref TEXT NOT NULL,
    memory_version_id TEXT NOT NULL
        REFERENCES memory_versions(id) ON DELETE CASCADE,
    PRIMARY KEY(alias_version_id, source_ref)
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_alias_sources_memory_version
ON memory_graph_alias_sources(memory_version_id);

CREATE TABLE IF NOT EXISTS memory_graph_alias_consent (
    alias_id TEXT NOT NULL
        REFERENCES memory_graph_aliases(id) ON DELETE CASCADE,
    scope TEXT NOT NULL,
    PRIMARY KEY(alias_id, scope)
);

CREATE TABLE IF NOT EXISTS memory_graph_alias_reviews (
    id TEXT PRIMARY KEY,
    alias_id TEXT NOT NULL
        REFERENCES memory_graph_aliases(id) ON DELETE CASCADE,
    alias_version_id TEXT NOT NULL
        REFERENCES memory_graph_alias_versions(id) ON DELETE CASCADE,
    review_state TEXT NOT NULL CHECK (
        review_state IN ('unreviewed', 'accepted', 'disputed', 'rejected')
    ),
    rationale TEXT NOT NULL,
    reviewed_by TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    background_run_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_alias_reviews_version_created
ON memory_graph_alias_reviews(alias_version_id, created_at);

CREATE TABLE IF NOT EXISTS memory_graph_alias_events (
    id TEXT PRIMARY KEY,
    alias_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

DROP VIEW IF EXISTS memory_graph_retrieval_edges;

CREATE VIEW memory_graph_retrieval_edges AS
SELECT
    edge.id AS edge_id,
    source_node.memory_id AS source_memory_id,
    target_node.memory_id AS target_memory_id,
    edge.relation_type AS relation_type,
    edge_version.confidence AS confidence
FROM memory_graph_edges AS edge
JOIN memory_graph_relation_types AS relation
  ON relation.key = edge.relation_type
JOIN memory_graph_edge_versions AS edge_version
  ON edge_version.id = edge.current_version_id
 AND edge_version.edge_id = edge.id
JOIN memory_graph_nodes AS source_node
  ON source_node.id = edge.source_node_id
 AND source_node.node_kind = 'memory'
JOIN memory_graph_nodes AS target_node
  ON target_node.id = edge.target_node_id
 AND target_node.node_kind = 'memory'
JOIN memory_items AS source_memory
  ON source_memory.id = source_node.memory_id
JOIN memory_items AS target_memory
  ON target_memory.id = target_node.memory_id
JOIN memory_graph_node_versions AS source_node_version
  ON source_node_version.id = source_node.current_version_id
JOIN memory_graph_node_versions AS target_node_version
  ON target_node_version.id = target_node.current_version_id
WHERE relation.lifecycle = 'active'
  AND relation.retrieval_eligible = 1
  AND edge.lifecycle = 'active'
  AND source_node.lifecycle = 'active'
  AND target_node.lifecycle = 'active'
  AND source_memory.lifecycle = 'active'
  AND target_memory.lifecycle = 'active'
  AND edge_version.source_node_version_id = source_node.current_version_id
  AND edge_version.target_node_version_id = target_node.current_version_id
  AND source_node_version.memory_version_id = source_memory.current_version_id
  AND target_node_version.memory_version_id = target_memory.current_version_id
  AND (
      SELECT review.review_state
      FROM memory_graph_edge_reviews AS review
      WHERE review.edge_id = edge.id
        AND review.edge_version_id = edge.current_version_id
      ORDER BY review.created_at DESC, review.rowid DESC
      LIMIT 1
  ) = 'accepted'
  AND EXISTS (
      SELECT 1 FROM memory_graph_edge_consent AS consent
      WHERE consent.edge_id = edge.id AND consent.scope = 'retrieve'
  )
  AND EXISTS (
      SELECT 1 FROM memory_graph_edge_consent AS consent
      WHERE consent.edge_id = edge.id AND consent.scope = 'external_prompt'
  )
  AND EXISTS (
      SELECT 1 FROM memory_consent AS consent
      WHERE consent.memory_id = source_memory.id AND consent.scope = 'retrieve'
  )
  AND EXISTS (
      SELECT 1 FROM memory_consent AS consent
      WHERE consent.memory_id = source_memory.id
        AND consent.scope = 'external_prompt'
  )
  AND EXISTS (
      SELECT 1 FROM memory_consent AS consent
      WHERE consent.memory_id = target_memory.id AND consent.scope = 'retrieve'
  )
  AND EXISTS (
      SELECT 1 FROM memory_consent AS consent
      WHERE consent.memory_id = target_memory.id
        AND consent.scope = 'external_prompt'
  );

DROP VIEW IF EXISTS memory_graph_retrieval_aliases;

CREATE VIEW memory_graph_retrieval_aliases AS
SELECT
    alias.id AS alias_id,
    entity_node.id AS entity_node_id,
    entity_node.current_version_id AS entity_node_version_id,
    alias_version.alias_text AS alias_text,
    alias.normalized_alias AS normalized_alias,
    alias_version.alias_kind AS alias_kind,
    alias_version.confidence AS alias_confidence,
    memory_node.memory_id AS memory_id,
    about_edge.id AS about_edge_id,
    about_version.confidence AS about_confidence
FROM memory_graph_aliases AS alias
JOIN memory_graph_alias_versions AS alias_version
  ON alias_version.id = alias.current_version_id
 AND alias_version.alias_id = alias.id
JOIN memory_graph_nodes AS entity_node
  ON entity_node.id = alias.entity_node_id
 AND entity_node.node_kind != 'memory'
JOIN memory_graph_node_versions AS entity_version
  ON entity_version.id = entity_node.current_version_id
JOIN memory_graph_edges AS about_edge
  ON about_edge.target_node_id = entity_node.id
 AND about_edge.relation_type = 'about'
JOIN memory_graph_relation_types AS about_relation
  ON about_relation.key = about_edge.relation_type
JOIN memory_graph_edge_versions AS about_version
  ON about_version.id = about_edge.current_version_id
 AND about_version.edge_id = about_edge.id
JOIN memory_graph_nodes AS memory_node
  ON memory_node.id = about_edge.source_node_id
 AND memory_node.node_kind = 'memory'
JOIN memory_graph_node_versions AS memory_node_version
  ON memory_node_version.id = memory_node.current_version_id
JOIN memory_items AS memory_item
  ON memory_item.id = memory_node.memory_id
JOIN memory_versions AS memory_version
  ON memory_version.id = memory_item.current_version_id
WHERE alias.lifecycle = 'active'
  AND about_relation.lifecycle = 'active'
  AND entity_node.lifecycle = 'active'
  AND about_edge.lifecycle = 'active'
  AND memory_node.lifecycle = 'active'
  AND memory_item.lifecycle = 'active'
  AND alias_version.entity_node_version_id = entity_node.current_version_id
  AND about_version.source_node_version_id = memory_node.current_version_id
  AND about_version.target_node_version_id = entity_node.current_version_id
  AND memory_node_version.memory_version_id = memory_item.current_version_id
  AND memory_version.id = memory_node_version.memory_version_id
  AND (
      SELECT review.review_state
      FROM memory_graph_alias_reviews AS review
      WHERE review.alias_id = alias.id
        AND review.alias_version_id = alias.current_version_id
      ORDER BY review.created_at DESC, review.rowid DESC
      LIMIT 1
  ) = 'accepted'
  AND (
      SELECT review.review_state
      FROM memory_graph_node_reviews AS review
      WHERE review.node_id = entity_node.id
        AND review.node_version_id = entity_node.current_version_id
      ORDER BY review.created_at DESC, review.rowid DESC
      LIMIT 1
  ) = 'accepted'
  AND (
      SELECT review.review_state
      FROM memory_graph_edge_reviews AS review
      WHERE review.edge_id = about_edge.id
        AND review.edge_version_id = about_edge.current_version_id
      ORDER BY review.created_at DESC, review.rowid DESC
      LIMIT 1
  ) = 'accepted'
  AND (
      SELECT review.review_state
      FROM memory_reviews AS review
      WHERE review.memory_id = memory_item.id
        AND review.memory_version_id = memory_item.current_version_id
      ORDER BY review.created_at DESC, review.rowid DESC
      LIMIT 1
  ) = 'accepted'
  AND EXISTS (
      SELECT 1
      FROM memory_graph_alias_sources AS source
      JOIN memory_versions AS evidence_version
        ON evidence_version.id = source.memory_version_id
      JOIN memory_items AS evidence_memory
        ON evidence_memory.id = evidence_version.memory_id
       AND evidence_memory.current_version_id = evidence_version.id
       AND evidence_memory.lifecycle = 'active'
      WHERE source.alias_version_id = alias.current_version_id
        AND (
            SELECT review.review_state
            FROM memory_reviews AS review
            WHERE review.memory_id = evidence_memory.id
              AND review.memory_version_id = evidence_version.id
            ORDER BY review.created_at DESC, review.rowid DESC
            LIMIT 1
        ) = 'accepted'
        AND EXISTS (
            SELECT 1 FROM memory_consent AS consent
            WHERE consent.memory_id = evidence_memory.id
              AND consent.scope = 'retrieve'
        )
        AND EXISTS (
            SELECT 1 FROM memory_consent AS consent
            WHERE consent.memory_id = evidence_memory.id
              AND consent.scope = 'external_prompt'
        )
  )
  AND EXISTS (
      SELECT 1
      FROM memory_graph_node_sources AS source
      JOIN memory_versions AS evidence_version
        ON evidence_version.id = source.memory_version_id
      JOIN memory_items AS evidence_memory
        ON evidence_memory.id = evidence_version.memory_id
       AND evidence_memory.current_version_id = evidence_version.id
       AND evidence_memory.lifecycle = 'active'
      WHERE source.node_version_id = entity_node.current_version_id
        AND (
            SELECT review.review_state
            FROM memory_reviews AS review
            WHERE review.memory_id = evidence_memory.id
              AND review.memory_version_id = evidence_version.id
            ORDER BY review.created_at DESC, review.rowid DESC
            LIMIT 1
        ) = 'accepted'
        AND EXISTS (
            SELECT 1 FROM memory_consent AS consent
            WHERE consent.memory_id = evidence_memory.id
              AND consent.scope = 'retrieve'
        )
        AND EXISTS (
            SELECT 1 FROM memory_consent AS consent
            WHERE consent.memory_id = evidence_memory.id
              AND consent.scope = 'external_prompt'
        )
  )
  AND EXISTS (
      SELECT 1 FROM memory_graph_alias_consent AS consent
      WHERE consent.alias_id = alias.id AND consent.scope = 'retrieve'
  )
  AND EXISTS (
      SELECT 1 FROM memory_graph_alias_consent AS consent
      WHERE consent.alias_id = alias.id AND consent.scope = 'external_prompt'
  )
  AND EXISTS (
      SELECT 1 FROM memory_graph_node_consent AS consent
      WHERE consent.node_id = entity_node.id AND consent.scope = 'retrieve'
  )
  AND EXISTS (
      SELECT 1 FROM memory_graph_node_consent AS consent
      WHERE consent.node_id = entity_node.id AND consent.scope = 'external_prompt'
  )
  AND EXISTS (
      SELECT 1 FROM memory_graph_edge_consent AS consent
      WHERE consent.edge_id = about_edge.id AND consent.scope = 'retrieve'
  )
  AND EXISTS (
      SELECT 1 FROM memory_graph_edge_consent AS consent
      WHERE consent.edge_id = about_edge.id AND consent.scope = 'external_prompt'
  )
  AND EXISTS (
      SELECT 1 FROM memory_consent AS consent
      WHERE consent.memory_id = memory_item.id AND consent.scope = 'retrieve'
  )
  AND EXISTS (
      SELECT 1 FROM memory_consent AS consent
      WHERE consent.memory_id = memory_item.id
        AND consent.scope = 'external_prompt'
  );

CREATE TABLE IF NOT EXISTS memory_graph_mapping_runs (
    id TEXT PRIMARY KEY,
    trigger TEXT NOT NULL CHECK (trigger IN ('manual', 'background')),
    background_run_id TEXT REFERENCES background_runs(id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK (
        status IN ('queued', 'running', 'completed', 'failed')
    ),
    phase TEXT NOT NULL,
    phase_detail TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    eligible_memory_count INTEGER NOT NULL DEFAULT 0,
    selected_memory_count INTEGER NOT NULL DEFAULT 0,
    evidence_version_count INTEGER NOT NULL DEFAULT 0,
    prompt_input_chars INTEGER NOT NULL DEFAULT 0,
    existing_entity_count INTEGER NOT NULL DEFAULT 0,
    existing_alias_count INTEGER NOT NULL DEFAULT 0,
    provider_proposal_count INTEGER NOT NULL DEFAULT 0,
    created_candidate_count INTEGER NOT NULL DEFAULT 0,
    skipped_count INTEGER NOT NULL DEFAULT 0,
    proposal_counts_json TEXT NOT NULL DEFAULT '{}',
    created_counts_json TEXT NOT NULL DEFAULT '{}',
    timeout_seconds INTEGER NOT NULL,
    result_json TEXT,
    error TEXT,
    error_code TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_mapping_runs_created
ON memory_graph_mapping_runs(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_memory_graph_mapping_runs_status_created
ON memory_graph_mapping_runs(status, created_at);

CREATE TABLE IF NOT EXISTS memory_graph_mapping_events (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL
        REFERENCES memory_graph_mapping_runs(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    phase TEXT NOT NULL,
    detail TEXT NOT NULL,
    data_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(run_id, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_mapping_events_run_ordinal
ON memory_graph_mapping_events(run_id, ordinal);

CREATE TABLE IF NOT EXISTS memory_graph_mapping_run_evidence (
    run_id TEXT NOT NULL
        REFERENCES memory_graph_mapping_runs(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    memory_id TEXT NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
    memory_version_id TEXT NOT NULL
        REFERENCES memory_versions(id) ON DELETE CASCADE,
    PRIMARY KEY(run_id, memory_version_id),
    UNIQUE(run_id, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_mapping_evidence_version
ON memory_graph_mapping_run_evidence(memory_version_id, run_id);

CREATE TABLE IF NOT EXISTS memory_graph_mapping_coverage (
    memory_version_id TEXT PRIMARY KEY
        REFERENCES memory_versions(id) ON DELETE CASCADE,
    memory_id TEXT NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
    selected_count INTEGER NOT NULL DEFAULT 0,
    first_selected_at TEXT NOT NULL,
    last_selected_at TEXT NOT NULL,
    last_run_id TEXT
        REFERENCES memory_graph_mapping_runs(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_graph_mapping_coverage_fairness
ON memory_graph_mapping_coverage(selected_count, last_selected_at);

CREATE TRIGGER IF NOT EXISTS trg_memory_graph_memory_item_insert
AFTER INSERT ON memory_items
BEGIN
    INSERT OR IGNORE INTO memory_graph_nodes(
        id, node_kind, memory_id, lifecycle, sensitivity,
        current_version_id, created_at, updated_at, soft_deleted_at
    ) VALUES (
        'memory:' || NEW.id,
        'memory',
        NEW.id,
        NEW.lifecycle,
        NEW.sensitivity,
        CASE
            WHEN NEW.current_version_id IS NULL THEN NULL
            ELSE 'memory-node-version:' || NEW.current_version_id
        END,
        NEW.created_at,
        NEW.updated_at,
        NEW.soft_deleted_at
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_memory_graph_memory_version_insert
AFTER INSERT ON memory_versions
BEGIN
    INSERT OR IGNORE INTO memory_graph_node_versions(
        id, node_id, memory_version_id, version_no, label, description,
        confidence, confidence_basis, occurred_at_start, occurred_at_end,
        time_precision, time_basis, created_by, created_at
    )
    SELECT
        'memory-node-version:' || NEW.id,
        'memory:' || NEW.memory_id,
        NEW.id,
        NEW.version_no,
        item.subject,
        '',
        NEW.confidence,
        NEW.confidence_basis,
        NULL,
        NULL,
        'unknown',
        'not_recorded',
        NEW.created_by,
        NEW.created_at
    FROM memory_items AS item
    WHERE item.id = NEW.memory_id;

    UPDATE memory_graph_nodes
    SET current_version_id = 'memory-node-version:' || NEW.id,
        updated_at = (
            SELECT item.updated_at
            FROM memory_items AS item
            WHERE item.id = NEW.memory_id
        )
    WHERE memory_id = NEW.memory_id
      AND (
          SELECT item.current_version_id
          FROM memory_items AS item
          WHERE item.id = NEW.memory_id
      ) = NEW.id;
END;

CREATE TRIGGER IF NOT EXISTS trg_memory_graph_memory_item_update
AFTER UPDATE OF subject, lifecycle, sensitivity, current_version_id,
                updated_at, soft_deleted_at
ON memory_items
BEGIN
    UPDATE memory_graph_nodes
    SET lifecycle = NEW.lifecycle,
        sensitivity = NEW.sensitivity,
        current_version_id = CASE
            WHEN NEW.current_version_id IS NULL THEN NULL
            ELSE 'memory-node-version:' || NEW.current_version_id
        END,
        updated_at = NEW.updated_at,
        soft_deleted_at = NEW.soft_deleted_at
    WHERE memory_id = NEW.id;

    UPDATE memory_graph_node_versions
    SET label = NEW.subject
    WHERE id = 'memory-node-version:' || NEW.current_version_id;
END;

CREATE TRIGGER IF NOT EXISTS trg_memory_graph_memory_source_insert
AFTER INSERT ON memory_sources
BEGIN
    INSERT OR IGNORE INTO memory_graph_node_sources(node_version_id, source_ref)
    VALUES (
        'memory-node-version:' || NEW.memory_version_id,
        NEW.source_ref
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_memory_graph_memory_source_delete
AFTER DELETE ON memory_sources
BEGIN
    DELETE FROM memory_graph_node_sources
    WHERE node_version_id = 'memory-node-version:' || OLD.memory_version_id
      AND source_ref = OLD.source_ref;
END;

CREATE TRIGGER IF NOT EXISTS trg_memory_graph_memory_consent_insert
AFTER INSERT ON memory_consent
BEGIN
    INSERT OR IGNORE INTO memory_graph_node_consent(node_id, scope)
    VALUES ('memory:' || NEW.memory_id, NEW.scope);
END;

CREATE TRIGGER IF NOT EXISTS trg_memory_graph_memory_consent_delete
AFTER DELETE ON memory_consent
BEGIN
    DELETE FROM memory_graph_node_consent
    WHERE node_id = 'memory:' || OLD.memory_id
      AND scope = OLD.scope;
END;

CREATE TABLE IF NOT EXISTS revisions (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    base_identity_hash TEXT NOT NULL,
    state TEXT NOT NULL CHECK (
        state IN ('draft', 'validated', 'evaluated', 'staged', 'active',
                  'rejected', 'stale', 'rolled_back')
    ),
    patch_json TEXT NOT NULL,
    rationale TEXT NOT NULL,
    source_refs_json TEXT NOT NULL,
    created_session_id TEXT REFERENCES sessions(id),
    activate_after_session_id TEXT REFERENCES sessions(id),
    previous_identity_hash TEXT,
    result_identity_hash TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    activated_at TEXT
);

CREATE TABLE IF NOT EXISTS behavioral_examples (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('sft', 'preference')),
    messages_json TEXT NOT NULL,
    rejected_response TEXT,
    labels_json TEXT NOT NULL,
    source_refs_json TEXT NOT NULL,
    consent_scopes_json TEXT NOT NULL,
    identity_version TEXT NOT NULL,
    lifecycle TEXT NOT NULL CHECK (lifecycle IN ('candidate', 'active', 'soft_deleted')),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_revisions_state_activation
ON revisions(state, activate_after_session_id, created_at);

CREATE INDEX IF NOT EXISTS idx_behavioral_examples_lifecycle_created
ON behavioral_examples(lifecycle, created_at);

CREATE TABLE IF NOT EXISTS dataset_releases (
    id TEXT PRIMARY KEY,
    version TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS voice_candidates (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    provider_generation_id TEXT NOT NULL UNIQUE,
    batch_id TEXT NOT NULL,
    parent_candidate_id TEXT REFERENCES voice_candidates(id),
    design_source_candidate_id TEXT REFERENCES voice_candidates(id),
    generation_mode TEXT NOT NULL CHECK (
        generation_mode IN (
            'initial_design',
            'performance_refinement',
            'design_revision'
        )
    ),
    round_no INTEGER NOT NULL CHECK (round_no >= 0),
    profile_id TEXT NOT NULL,
    profile_version TEXT NOT NULL,
    description TEXT NOT NULL,
    audition_text TEXT NOT NULL,
    refinement_notes TEXT NOT NULL,
    media_type TEXT NOT NULL,
    audio_blob BLOB NOT NULL,
    audio_sha256 TEXT NOT NULL,
    rating INTEGER CHECK (rating IS NULL OR (rating >= 1 AND rating <= 5)),
    notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('shortlisted', 'locked', 'archived')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_voice_candidates_parent_created
ON voice_candidates(parent_candidate_id, created_at);

CREATE INDEX IF NOT EXISTS idx_voice_candidates_batch_status
ON voice_candidates(batch_id, status);

CREATE TABLE IF NOT EXISTS voice_bindings (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    provider_voice_id TEXT NOT NULL,
    provider_voice_name TEXT NOT NULL,
    candidate_id TEXT NOT NULL REFERENCES voice_candidates(id),
    profile_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'retired')),
    created_at TEXT NOT NULL,
    retired_at TEXT,
    UNIQUE(provider, provider_voice_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_voice_bindings_one_active
ON voice_bindings(status) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS external_disclosures (
    id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES sessions(id),
    provider TEXT NOT NULL,
    purpose TEXT NOT NULL,
    identity_hash TEXT,
    memory_ids_json TEXT NOT NULL,
    source_ids_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evi_configurations (
    preset TEXT PRIMARY KEY CHECK (preset IN ('responsive', 'balanced', 'patient')),
    config_id TEXT NOT NULL,
    config_version INTEGER NOT NULL,
    voice_binding_id TEXT NOT NULL REFERENCES voice_bindings(id),
    endpoint_url TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evi_sessions (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    preset TEXT NOT NULL,
    config_id TEXT NOT NULL,
    config_version INTEGER,
    voice_binding_id TEXT REFERENCES voice_bindings(id),
    hume_chat_id TEXT,
    hume_chat_group_id TEXT,
    status TEXT NOT NULL CHECK (status IN ('connecting', 'active', 'closed', 'error')),
    started_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS evi_events (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    provider_message_id TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_evi_events_session_created
ON evi_events(session_id, created_at);

CREATE TABLE IF NOT EXISTS evi_clm_calls (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    request_fingerprint TEXT NOT NULL,
    user_turn_id TEXT REFERENCES transcript_turns(id),
    assistant_turn_id TEXT REFERENCES transcript_turns(id),
    provider_message_id TEXT,
    status TEXT NOT NULL CHECK (status IN ('streaming', 'complete', 'error')),
    phase TEXT NOT NULL DEFAULT 'received',
    prosody_json TEXT NOT NULL,
    prompt_tokens_estimate INTEGER,
    response_shape_json TEXT,
    context_completed_at TEXT,
    reasoning_started_at TEXT,
    reasoning_completed_at TEXT,
    superseded_by_call_id TEXT,
    superseded_at TEXT,
    first_token_at TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE(session_id, request_fingerprint)
);

CREATE INDEX IF NOT EXISTS idx_evi_clm_calls_pending
ON evi_clm_calls(session_id, status, created_at);

CREATE TABLE IF NOT EXISTS voice_runtime_bindings (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    endpoint_url TEXT,
    voice_mode TEXT NOT NULL,
    voice_ref TEXT,
    voice_name TEXT,
    profile_id TEXT NOT NULL,
    profile_version TEXT NOT NULL,
    artifact_path TEXT,
    artifact_sha256 TEXT,
    source_ref TEXT NOT NULL,
    consent_ref TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL CHECK (
        status IN ('active', 'retired', 'unavailable')
    ),
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    retired_at TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_voice_runtime_bindings_one_active
ON voice_runtime_bindings(status) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS voice_sessions (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    runtime_binding_id TEXT
        REFERENCES voice_runtime_bindings(id) ON DELETE SET NULL,
    transport TEXT NOT NULL DEFAULT 'local',
    preset TEXT NOT NULL DEFAULT 'balanced',
    gemma_input_mode TEXT NOT NULL DEFAULT 'stable_text' CHECK (
        gemma_input_mode IN ('stable_text', 'audio_preview', 'endpoint_audio')
    ),
    authoritative_brain TEXT NOT NULL DEFAULT 'deepseek' CHECK (
        authoritative_brain = 'deepseek'
    ),
    runtime_session_ref TEXT,
    status TEXT NOT NULL CHECK (
        status IN ('connecting', 'active', 'closed', 'error')
    ),
    generation_epoch INTEGER NOT NULL DEFAULT 0
        CHECK (generation_epoch >= 0),
    capture_state TEXT NOT NULL DEFAULT 'idle',
    response_state TEXT NOT NULL DEFAULT 'idle',
    error TEXT,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_voice_sessions_one_live_per_session
ON voice_sessions(session_id)
WHERE status IN ('connecting', 'active');

CREATE INDEX IF NOT EXISTS idx_voice_sessions_status_started
ON voice_sessions(status, started_at);

CREATE TABLE IF NOT EXISTS voice_calls (
    id TEXT PRIMARY KEY,
    voice_session_id TEXT NOT NULL
        REFERENCES voice_sessions(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    request_fingerprint TEXT NOT NULL,
    user_turn_id TEXT REFERENCES transcript_turns(id),
    assistant_turn_id TEXT REFERENCES transcript_turns(id),
    epoch INTEGER NOT NULL CHECK (epoch >= 0),
    status TEXT NOT NULL CHECK (
        status IN (
            'queued', 'running', 'synthesizing', 'playing',
            'complete', 'cancelled', 'superseded', 'error'
        )
    ),
    phase TEXT NOT NULL DEFAULT 'received',
    delivery_plan_json TEXT,
    response_shape_json TEXT,
    prosody_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    superseded_by_call_id TEXT REFERENCES voice_calls(id) ON DELETE SET NULL,
    superseded_at TEXT,
    first_token_at TEXT,
    first_audio_at TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE(voice_session_id, request_fingerprint)
);

CREATE INDEX IF NOT EXISTS idx_voice_calls_session_status_created
ON voice_calls(session_id, status, created_at);

CREATE INDEX IF NOT EXISTS idx_voice_calls_voice_session_epoch
ON voice_calls(voice_session_id, epoch);

CREATE TABLE IF NOT EXISTS voice_events (
    id TEXT PRIMARY KEY,
    voice_session_id TEXT NOT NULL
        REFERENCES voice_sessions(id) ON DELETE CASCADE,
    voice_call_id TEXT REFERENCES voice_calls(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    epoch INTEGER CHECK (epoch IS NULL OR epoch >= 0),
    fragment_id TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_voice_events_session_created
ON voice_events(voice_session_id, created_at);

CREATE INDEX IF NOT EXISTS idx_voice_events_call_created
ON voice_events(voice_call_id, created_at);

CREATE TABLE IF NOT EXISTS voice_audio_spans (
    id TEXT PRIMARY KEY,
    voice_call_id TEXT NOT NULL
        REFERENCES voice_calls(id) ON DELETE CASCADE,
    assistant_turn_id TEXT
        REFERENCES transcript_turns(id) ON DELETE SET NULL,
    epoch INTEGER NOT NULL CHECK (epoch >= 0),
    fragment_id TEXT NOT NULL,
    sequence_no INTEGER NOT NULL CHECK (sequence_no >= 0),
    text TEXT NOT NULL,
    text_start INTEGER NOT NULL CHECK (text_start >= 0),
    text_end INTEGER NOT NULL CHECK (text_end >= text_start),
    sample_start INTEGER NOT NULL DEFAULT 0 CHECK (sample_start >= 0),
    sample_end INTEGER CHECK (
        sample_end IS NULL OR sample_end >= sample_start
    ),
    sample_rate_hz INTEGER NOT NULL CHECK (sample_rate_hz > 0),
    played_samples INTEGER NOT NULL DEFAULT 0 CHECK (played_samples >= 0),
    delivery_state TEXT NOT NULL DEFAULT 'pending' CHECK (
        delivery_state IN (
            'pending', 'playing', 'complete', 'interrupted', 'dropped'
        )
    ),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(voice_call_id, epoch, fragment_id)
);

CREATE INDEX IF NOT EXISTS idx_voice_audio_spans_call_sequence
ON voice_audio_spans(voice_call_id, sequence_no);

CREATE TABLE IF NOT EXISTS voice_performance_events (
    id TEXT PRIMARY KEY,
    assistant_turn_id TEXT NOT NULL
        REFERENCES transcript_turns(id) ON DELETE CASCADE,
    voice_call_id TEXT REFERENCES voice_calls(id) ON DELETE SET NULL,
    audio_span_id TEXT REFERENCES voice_audio_spans(id) ON DELETE SET NULL,
    sequence_no INTEGER NOT NULL CHECK (sequence_no >= 0),
    kind TEXT NOT NULL CHECK (
        kind IN ('micro', 'beat', 'held', 'restart')
    ),
    source TEXT NOT NULL CHECK (source IN ('explicit', 'ellipsis')),
    text_anchor INTEGER NOT NULL CHECK (text_anchor >= 0),
    duration_ms INTEGER NOT NULL CHECK (duration_ms >= 0),
    sample_start INTEGER CHECK (sample_start IS NULL OR sample_start >= 0),
    sample_end INTEGER CHECK (
        sample_end IS NULL OR sample_start IS NULL OR sample_end >= sample_start
    ),
    created_at TEXT NOT NULL,
    UNIQUE(assistant_turn_id, sequence_no)
);

CREATE INDEX IF NOT EXISTS idx_voice_performance_turn_sequence
ON voice_performance_events(assistant_turn_id, sequence_no);

CREATE TABLE IF NOT EXISTS cognitive_turns (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    user_turn_id TEXT UNIQUE REFERENCES transcript_turns(id) ON DELETE CASCADE,
    evi_call_id TEXT REFERENCES evi_clm_calls(id) ON DELETE CASCADE,
    voice_session_id TEXT REFERENCES voice_sessions(id) ON DELETE CASCADE,
    voice_call_id TEXT REFERENCES voice_calls(id) ON DELETE CASCADE,
    response_mode TEXT NOT NULL CHECK (response_mode IN ('text', 'spoken')),
    production_plan_json TEXT NOT NULL,
    effective_plan_json TEXT NOT NULL,
    planner_provider TEXT NOT NULL,
    planner_model TEXT NOT NULL,
    planner_authoritative INTEGER NOT NULL CHECK (planner_authoritative IN (0, 1)),
    planner_status TEXT NOT NULL CHECK (
        planner_status IN ('disabled', 'skipped', 'running', 'complete', 'error')
    ),
    planner_plan_json TEXT,
    planner_latency_ms INTEGER,
    planner_error TEXT,
    created_at TEXT NOT NULL,
    planner_completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_cognitive_turns_session_created
ON cognitive_turns(session_id, created_at);

CREATE TABLE IF NOT EXISTS turn_routes (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    user_turn_id TEXT NOT NULL UNIQUE REFERENCES transcript_turns(id) ON DELETE CASCADE,
    evi_call_id TEXT UNIQUE REFERENCES evi_clm_calls(id) ON DELETE CASCADE,
    voice_session_id TEXT REFERENCES voice_sessions(id) ON DELETE CASCADE,
    voice_call_id TEXT UNIQUE REFERENCES voice_calls(id) ON DELETE CASCADE,
    response_mode TEXT NOT NULL CHECK (response_mode IN ('text', 'spoken')),
    local_plan_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('disabled', 'bypassed', 'routing', 'complete', 'error')
    ),
    gateway_provider TEXT NOT NULL,
    gateway_model TEXT NOT NULL,
    gateway_decision_json TEXT,
    gateway_latency_ms INTEGER,
    gateway_error TEXT,
    selected_provider TEXT,
    selected_model TEXT,
    response_tier TEXT NOT NULL,
    thinking_type TEXT NOT NULL,
    reasoning_effort TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_turn_routes_session_created
ON turn_routes(session_id, created_at);

CREATE TABLE IF NOT EXISTS text_generation_jobs (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    user_turn_id TEXT NOT NULL
        REFERENCES transcript_turns(id) ON DELETE CASCADE,
    assistant_turn_id TEXT REFERENCES transcript_turns(id) ON DELETE SET NULL,
    conversation_brain TEXT NOT NULL DEFAULT 'deepseek'
        CHECK (conversation_brain IN ('glm', 'deepseek')),
    response_mode TEXT NOT NULL DEFAULT 'text'
        CHECK (response_mode IN ('text', 'spoken')),
    generation_kind TEXT NOT NULL DEFAULT 'primary'
        CHECK (generation_kind IN ('primary', 'transcript_repair')),
    cause_revision_id TEXT
        REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL,
    committed_bridge_text TEXT,
    nonbinding_preamble_text TEXT,
    delivery_plan_json TEXT,
    delivery_plan_source TEXT CHECK (
        delivery_plan_source IS NULL OR delivery_plan_source IN (
            'deepseek', 'gemma_rescue', 'neutral_deadline', 'mixed'
        )
    ),
    deepseek_header_valid INTEGER CHECK (
        deepseek_header_valid IS NULL OR deepseek_header_valid IN (0, 1)
    ),
    performance_events_json TEXT NOT NULL DEFAULT '[]',
    voice_session_id TEXT REFERENCES voice_sessions(id) ON DELETE SET NULL,
    voice_call_id TEXT REFERENCES voice_calls(id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'queued', 'running', 'cancel_requested',
            'complete', 'error', 'cancelled'
        )
    ),
    phase TEXT NOT NULL DEFAULT 'queued',
    author_provider TEXT,
    author_model TEXT,
    turn_plan_json TEXT,
    partial_text TEXT NOT NULL DEFAULT '',
    reasoning_text TEXT NOT NULL DEFAULT '',
    finish_reason TEXT,
    error TEXT,
    attempt_no INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_text_generation_jobs_session_status
ON text_generation_jobs(session_id, status, created_at);

CREATE INDEX IF NOT EXISTS idx_text_generation_jobs_user_created
ON text_generation_jobs(user_turn_id, created_at);

CREATE TABLE IF NOT EXISTS generation_context_turns (
    id TEXT PRIMARY KEY,
    generation_job_id TEXT NOT NULL
        REFERENCES text_generation_jobs(id) ON DELETE CASCADE,
    sequence_no INTEGER NOT NULL CHECK (sequence_no >= 0),
    turn_id TEXT REFERENCES transcript_turns(id) ON DELETE SET NULL,
    revision_id TEXT
        REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content_hash TEXT NOT NULL,
    heard_through INTEGER,
    created_at TEXT NOT NULL,
    UNIQUE(generation_job_id, sequence_no)
);

CREATE INDEX IF NOT EXISTS idx_generation_context_job_sequence
ON generation_context_turns(generation_job_id, sequence_no);

CREATE TABLE IF NOT EXISTS temporal_session_presence (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    state TEXT NOT NULL CHECK (state IN ('active', 'dormant')),
    causal_generation INTEGER NOT NULL DEFAULT 0,
    lease_expires_at TEXT,
    last_user_turn_id TEXT REFERENCES transcript_turns(id) ON DELETE SET NULL,
    last_assistant_turn_id TEXT REFERENCES transcript_turns(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_temporal_presence_state_lease
ON temporal_session_presence(state, lease_expires_at);

CREATE TABLE IF NOT EXISTS temporal_activations (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    causal_generation INTEGER NOT NULL,
    trigger_kind TEXT NOT NULL CHECK (
        trigger_kind IN (
            'presence_open',
            'assistant_completed',
            'timer',
            'reflection'
        )
    ),
    trigger_ref TEXT,
    status TEXT NOT NULL CHECK (
        status IN (
            'queued', 'running', 'complete', 'superseded',
            'cancelled', 'error'
        )
    ),
    due_at TEXT NOT NULL,
    input_json TEXT NOT NULL DEFAULT '{}',
    decision_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_temporal_activations_due
ON temporal_activations(status, due_at, created_at);

CREATE TABLE IF NOT EXISTS temporal_working_notes (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    activation_id TEXT NOT NULL
        REFERENCES temporal_activations(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    lifecycle TEXT NOT NULL CHECK (lifecycle IN ('provisional', 'expired')),
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_temporal_notes_session_lifecycle
ON temporal_working_notes(session_id, lifecycle, created_at);

CREATE TABLE IF NOT EXISTS web_retrieval_sources (
    id TEXT PRIMARY KEY,
    generation_job_id TEXT NOT NULL
        REFERENCES text_generation_jobs(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    source_ref TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    media TEXT NOT NULL,
    publish_date TEXT NOT NULL,
    content TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(generation_job_id, source_ref, url)
);

CREATE INDEX IF NOT EXISTS idx_web_retrieval_sources_job_ordinal
ON web_retrieval_sources(generation_job_id, ordinal);

CREATE TABLE IF NOT EXISTS tool_invocations (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    generation_job_id TEXT REFERENCES text_generation_jobs(id) ON DELETE SET NULL,
    evi_call_id TEXT REFERENCES evi_clm_calls(id) ON DELETE SET NULL,
    voice_session_id TEXT REFERENCES voice_sessions(id) ON DELETE SET NULL,
    voice_call_id TEXT REFERENCES voice_calls(id) ON DELETE SET NULL,
    user_turn_id TEXT REFERENCES transcript_turns(id) ON DELETE SET NULL,
    assistant_turn_id TEXT REFERENCES transcript_turns(id) ON DELETE SET NULL,
    provider_call_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    result_json TEXT,
    side_effect INTEGER NOT NULL CHECK (side_effect IN (0, 1)),
    status TEXT NOT NULL CHECK (status IN ('running', 'complete', 'error')),
    error TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_tool_invocations_session_created
ON tool_invocations(session_id, created_at);

CREATE TABLE IF NOT EXISTS action_receipts (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    generation_job_id TEXT REFERENCES text_generation_jobs(id) ON DELETE SET NULL,
    evi_call_id TEXT REFERENCES evi_clm_calls(id) ON DELETE SET NULL,
    voice_session_id TEXT REFERENCES voice_sessions(id) ON DELETE SET NULL,
    voice_call_id TEXT REFERENCES voice_calls(id) ON DELETE SET NULL,
    user_turn_id TEXT REFERENCES transcript_turns(id) ON DELETE SET NULL,
    assistant_turn_id TEXT REFERENCES transcript_turns(id) ON DELETE SET NULL,
    tool_invocation_id TEXT NOT NULL
        REFERENCES tool_invocations(id) ON DELETE CASCADE,
    action_kind TEXT NOT NULL,
    status TEXT NOT NULL,
    summary TEXT NOT NULL,
    object_refs_json TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_action_receipts_session_created
ON action_receipts(session_id, created_at);

CREATE INDEX IF NOT EXISTS idx_action_receipts_generation_job
ON action_receipts(generation_job_id, created_at);

CREATE INDEX IF NOT EXISTS idx_action_receipts_assistant_turn
ON action_receipts(assistant_turn_id, created_at);

CREATE TABLE IF NOT EXISTS background_runs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    slot_key TEXT NOT NULL,
    status TEXT NOT NULL,
    scheduled_for TEXT NOT NULL,
    input_snapshot_hash TEXT,
    input_json TEXT NOT NULL,
    result_json TEXT,
    error TEXT,
    attempt_no INTEGER NOT NULL DEFAULT 0,
    lease_expires_at TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE(kind, slot_key)
);

CREATE INDEX IF NOT EXISTS idx_background_runs_status_scheduled
ON background_runs(status, scheduled_for);

CREATE TABLE IF NOT EXISTS reflection_queue (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    rationale TEXT NOT NULL,
    source_refs_json TEXT NOT NULL,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    created_by TEXT NOT NULL,
    created_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    not_before TEXT,
    created_at TEXT NOT NULL,
    completed_run_id TEXT REFERENCES background_runs(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_reflection_queue_status_priority
ON reflection_queue(status, priority DESC, created_at);

CREATE TABLE IF NOT EXISTS reflection_notes (
    id TEXT PRIMARY KEY,
    background_run_id TEXT NOT NULL
        REFERENCES background_runs(id) ON DELETE CASCADE,
    queue_item_id TEXT REFERENCES reflection_queue(id) ON DELETE SET NULL,
    topic TEXT NOT NULL,
    content TEXT NOT NULL,
    counterargument TEXT NOT NULL,
    evidence_refs_json TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    open_question TEXT NOT NULL,
    lifecycle TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reflection_notes_lifecycle_created
ON reflection_notes(lifecycle, created_at);

CREATE TABLE IF NOT EXISTS session_finalizations (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL UNIQUE
        REFERENCES sessions(id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK (
        status IN ('requested', 'draining', 'complete', 'retry_pending', 'error')
    ),
    frozen_turn_ordinal INTEGER NOT NULL CHECK (frozen_turn_ordinal >= 0),
    frozen_revision_ids_json TEXT NOT NULL,
    boundary_hash TEXT NOT NULL,
    intake_status TEXT NOT NULL,
    handoff_status TEXT NOT NULL,
    receipt_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    requested_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_session_finalizations_boundary
ON session_finalizations(session_id, boundary_hash);

CREATE TABLE IF NOT EXISTS memory_intake_jobs (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    -- Deliberately not a foreign key: provenance outlives transcript retention.
    user_turn_id TEXT NOT NULL,
    transcript_revision_id TEXT
        REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL,
    finalization_id TEXT
        REFERENCES session_finalizations(id) ON DELETE SET NULL,
    job_kind TEXT NOT NULL DEFAULT 'exchange' CHECK (
        job_kind IN ('exchange', 'reconciliation', 'finalization_backfill')
    ),
    exchange_fingerprint TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL CHECK (
        status IN (
            'queued', 'running', 'retry_pending', 'complete',
            'stale', 'cancelled', 'error'
        )
    ),
    input_snapshot_json TEXT NOT NULL,
    page_cursor_json TEXT,
    result_summary_json TEXT,
    attempt_no INTEGER NOT NULL DEFAULT 0 CHECK (attempt_no >= 0),
    not_before TEXT NOT NULL,
    lease_expires_at TEXT,
    error_code TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_memory_intake_jobs_ready
ON memory_intake_jobs(status, not_before, created_at);

CREATE INDEX IF NOT EXISTS idx_memory_intake_jobs_revision
ON memory_intake_jobs(transcript_revision_id, created_at);

CREATE TRIGGER IF NOT EXISTS trg_memory_intake_snapshot_immutable
BEFORE UPDATE OF input_snapshot_json ON memory_intake_jobs
WHEN NEW.input_snapshot_json IS NOT OLD.input_snapshot_json
BEGIN
    SELECT RAISE(ABORT, 'memory intake input snapshot is immutable');
END;

CREATE TABLE IF NOT EXISTS memory_intake_boundaries (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    -- Durable provenance identifiers intentionally outlive transcript retention.
    user_turn_id TEXT NOT NULL,
    transcript_revision_id TEXT NOT NULL,
    response_cycle_id TEXT NOT NULL,
    exchange_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL CHECK (
        status IN ('sealed', 'checkpointed', 'stale')
    ),
    snapshot_json TEXT NOT NULL,
    snapshot_hash TEXT NOT NULL UNIQUE,
    checkpoint_job_id TEXT
        REFERENCES memory_intake_jobs(id) ON DELETE SET NULL,
    finalization_id TEXT
        REFERENCES session_finalizations(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    sealed_at TEXT NOT NULL,
    checkpointed_at TEXT,
    stale_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_memory_intake_boundaries_session_status
ON memory_intake_boundaries(session_id, status, sealed_at);

CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_intake_boundaries_checkpoint_member
ON memory_intake_boundaries(checkpoint_job_id, id)
WHERE checkpoint_job_id IS NOT NULL;

CREATE TRIGGER IF NOT EXISTS trg_memory_intake_boundary_snapshot_immutable
BEFORE UPDATE OF snapshot_json, snapshot_hash, exchange_key,
                 user_turn_id, transcript_revision_id, response_cycle_id
ON memory_intake_boundaries
BEGIN
    SELECT RAISE(ABORT, 'memory intake boundary evidence is immutable');
END;

CREATE TABLE IF NOT EXISTS memory_intake_candidates (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL
        REFERENCES memory_intake_jobs(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    candidate_fingerprint TEXT NOT NULL,
    candidate_type TEXT NOT NULL CHECK (
        candidate_type IN (
            'direct_fact', 'attributed_belief', 'episodic_event',
            'time_bounded_state', 'commitment', 'self_relational_observation',
            'inference', 'synthesis'
        )
    ),
    subject TEXT NOT NULL,
    content TEXT NOT NULL,
    importance TEXT NOT NULL,
    sensitivity TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    confidence_basis TEXT NOT NULL,
    claim_metadata_json TEXT NOT NULL,
    source_refs_json TEXT NOT NULL,
    consent_scopes_json TEXT NOT NULL,
    explicitly_requested INTEGER NOT NULL DEFAULT 0 CHECK (
        explicitly_requested IN (0, 1)
    ),
    proposed_action TEXT NOT NULL CHECK (
        proposed_action IN ('create', 'update', 'merge', 'no_op')
    ),
    disposition TEXT NOT NULL CHECK (
        disposition IN ('apply', 'apply_and_flag', 'hold', 'no_op')
    ),
    target_memory_ids_json TEXT NOT NULL DEFAULT '[]',
    target_version_ids_json TEXT NOT NULL DEFAULT '[]',
    rationale TEXT NOT NULL,
    raw_candidate_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'proposed', 'held', 'applied', 'applied_flagged',
            'no_op', 'stale', 'failed'
        )
    ),
    result_memory_id TEXT REFERENCES memory_items(id) ON DELETE SET NULL,
    result_memory_version_id TEXT
        REFERENCES memory_versions(id) ON DELETE SET NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    applied_at TEXT,
    UNIQUE(job_id, ordinal),
    UNIQUE(job_id, candidate_fingerprint)
);

CREATE INDEX IF NOT EXISTS idx_memory_intake_candidates_status
ON memory_intake_candidates(status, created_at);

CREATE INDEX IF NOT EXISTS idx_memory_intake_candidates_result
ON memory_intake_candidates(result_memory_id, created_at);

CREATE TABLE IF NOT EXISTS memory_tread_events (
    id TEXT PRIMARY KEY,
    memory_version_id TEXT NOT NULL
        REFERENCES memory_versions(id) ON DELETE CASCADE,
    tread_kind TEXT NOT NULL CHECK (
        tread_kind IN ('hygiene', 'conversation', 'tool_read')
    ),
    operation_id TEXT NOT NULL,
    disposition TEXT,
    source_ref TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(memory_version_id, tread_kind, operation_id)
);

CREATE INDEX IF NOT EXISTS idx_memory_tread_events_version_kind
ON memory_tread_events(memory_version_id, tread_kind, created_at);

CREATE TABLE IF NOT EXISTS meditation_reports (
    id TEXT PRIMARY KEY,
    background_run_id TEXT UNIQUE
        REFERENCES background_runs(id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK (
        status IN ('draft', 'applying', 'complete', 'partial', 'error')
    ),
    focal_snapshot_json TEXT NOT NULL,
    reflection TEXT NOT NULL,
    change_digest_json TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_meditation_reports_created
ON meditation_reports(created_at);

CREATE TABLE IF NOT EXISTS meditation_change_sets (
    id TEXT PRIMARY KEY,
    report_id TEXT NOT NULL
        REFERENCES meditation_reports(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    disposition TEXT NOT NULL CHECK (
        disposition IN ('apply', 'apply_and_flag', 'hold')
    ),
    urgency TEXT NOT NULL,
    rationale TEXT NOT NULL,
    base_state_json TEXT NOT NULL,
    dependency_group TEXT NOT NULL,
    inverse_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'proposed', 'held', 'applied', 'applied_flagged',
            'rejected', 'rolled_back', 'stale', 'failed'
        )
    ),
    created_at TEXT NOT NULL,
    applied_at TEXT,
    rolled_back_at TEXT,
    UNIQUE(report_id, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_meditation_change_sets_status
ON meditation_change_sets(status, created_at);

CREATE TABLE IF NOT EXISTS meditation_operations (
    id TEXT PRIMARY KEY,
    change_set_id TEXT NOT NULL
        REFERENCES meditation_change_sets(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    operation_type TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT,
    expected_version_id TEXT,
    payload_json TEXT NOT NULL,
    inverse_json TEXT NOT NULL,
    dependencies_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL CHECK (
        status IN (
            'proposed', 'held', 'applied', 'rejected',
            'rolled_back', 'stale', 'failed'
        )
    ),
    error TEXT,
    created_at TEXT NOT NULL,
    applied_at TEXT,
    UNIQUE(change_set_id, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_meditation_operations_target
ON meditation_operations(target_type, target_id, created_at);

CREATE TABLE IF NOT EXISTS meditation_review_items (
    id TEXT PRIMARY KEY,
    change_set_id TEXT NOT NULL
        REFERENCES meditation_change_sets(id) ON DELETE CASCADE,
    operation_id TEXT
        REFERENCES meditation_operations(id) ON DELETE CASCADE,
    activation_policy TEXT NOT NULL CHECK (
        activation_policy IN ('apply_and_flag', 'hold')
    ),
    urgency TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'pending', 'approved', 'rejected', 'rolled_back',
            'reconsider_requested', 'stale'
        )
    ),
    summary TEXT NOT NULL,
    rationale TEXT NOT NULL,
    created_at TEXT NOT NULL,
    decided_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_meditation_review_items_status
ON meditation_review_items(status, urgency, created_at);

CREATE TABLE IF NOT EXISTS meditation_events (
    id TEXT PRIMARY KEY,
    report_id TEXT REFERENCES meditation_reports(id) ON DELETE SET NULL,
    change_set_id TEXT
        REFERENCES meditation_change_sets(id) ON DELETE SET NULL,
    review_item_id TEXT
        REFERENCES meditation_review_items(id) ON DELETE SET NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_meditation_events_change_created
ON meditation_events(change_set_id, created_at);

CREATE TABLE IF NOT EXISTS meditation_followups (
    id TEXT PRIMARY KEY,
    report_id TEXT NOT NULL
        REFERENCES meditation_reports(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    rationale TEXT NOT NULL,
    source_refs_json TEXT NOT NULL,
    lifecycle TEXT NOT NULL CHECK (
        lifecycle IN (
            'queued', 'presented', 'resolved', 'dismissed', 'reconsider'
        )
    ),
    target_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    presented_at TEXT,
    resolved_at TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_meditation_one_queued_followup
ON meditation_followups(lifecycle) WHERE lifecycle = 'queued';

CREATE TABLE IF NOT EXISTS maintenance_provider_usage (
    id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    intake_job_id TEXT
        REFERENCES memory_intake_jobs(id) ON DELETE SET NULL,
    background_run_id TEXT
        REFERENCES background_runs(id) ON DELETE SET NULL,
    operation_id TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    purpose TEXT NOT NULL,
    provider_request_id TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    characters INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    raw_usage_json TEXT NOT NULL,
    cost_usd TEXT,
    accuracy TEXT NOT NULL CHECK (
        accuracy IN ('exact', 'estimated', 'reconciled', 'unknown')
    ),
    created_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_maintenance_usage_request
ON maintenance_provider_usage(provider, provider_request_id)
WHERE provider_request_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_maintenance_usage_created
ON maintenance_provider_usage(created_at);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        initialization_started_at = utc_now()
        with self.connect() as connection:
            connection.executescript(SCHEMA_SQL)
            self._ensure_transcript_revisions_allow_gemma_e4(connection)
            self._ensure_memory_intake_jobs_retain_deleted_turn_ids(connection)
            self._initialize_hybrid_intake_cutover(
                connection,
                initialization_started_at,
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO app_meta(key, value)
                VALUES ('memory_intake_cutover_at', ?)
                """,
                (initialization_started_at,),
            )
            self._initialize_memory_graph(connection)
            columns = {
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA table_info(voice_candidates)"
                ).fetchall()
            }
            if "design_source_candidate_id" not in columns:
                connection.execute(
                    """
                    ALTER TABLE voice_candidates
                    ADD COLUMN design_source_candidate_id TEXT
                    REFERENCES voice_candidates(id)
                    """
                )
            if "generation_mode" not in columns:
                connection.execute(
                    """
                    ALTER TABLE voice_candidates
                    ADD COLUMN generation_mode TEXT NOT NULL
                    DEFAULT 'initial_design'
                    CHECK (
                        generation_mode IN (
                            'initial_design',
                            'performance_refinement',
                            'design_revision'
                        )
                    )
                    """
                )
            evi_call_columns = {
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA table_info(evi_clm_calls)"
                ).fetchall()
            }
            if "phase" not in evi_call_columns:
                connection.execute(
                    """
                    ALTER TABLE evi_clm_calls
                    ADD COLUMN phase TEXT NOT NULL DEFAULT 'received'
                    """
                )
            if "prompt_tokens_estimate" not in evi_call_columns:
                connection.execute(
                    """
                    ALTER TABLE evi_clm_calls
                    ADD COLUMN prompt_tokens_estimate INTEGER
                    """
                )
            if "first_token_at" not in evi_call_columns:
                connection.execute(
                    """
                    ALTER TABLE evi_clm_calls
                    ADD COLUMN first_token_at TEXT
                    """
                )
            if "response_shape_json" not in evi_call_columns:
                connection.execute(
                    """
                    ALTER TABLE evi_clm_calls
                    ADD COLUMN response_shape_json TEXT
                    """
                )
            if "context_completed_at" not in evi_call_columns:
                connection.execute(
                    """
                    ALTER TABLE evi_clm_calls
                    ADD COLUMN context_completed_at TEXT
                    """
                )
            if "reasoning_started_at" not in evi_call_columns:
                connection.execute(
                    """
                    ALTER TABLE evi_clm_calls
                    ADD COLUMN reasoning_started_at TEXT
                    """
                )
            if "reasoning_completed_at" not in evi_call_columns:
                connection.execute(
                    """
                    ALTER TABLE evi_clm_calls
                    ADD COLUMN reasoning_completed_at TEXT
                    """
                )
            if "superseded_by_call_id" not in evi_call_columns:
                connection.execute(
                    """
                    ALTER TABLE evi_clm_calls
                    ADD COLUMN superseded_by_call_id TEXT
                    """
                )
            if "superseded_at" not in evi_call_columns:
                connection.execute(
                    """
                    ALTER TABLE evi_clm_calls
                    ADD COLUMN superseded_at TEXT
                    """
                )
            transcript_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(transcript_turns)"
                ).fetchall()
            }
            if "author_provider" not in transcript_columns:
                connection.execute(
                    "ALTER TABLE transcript_turns ADD COLUMN author_provider TEXT"
                )
            if "author_model" not in transcript_columns:
                connection.execute(
                    "ALTER TABLE transcript_turns ADD COLUMN author_model TEXT"
                )
            if "reasoning_content" not in transcript_columns:
                connection.execute(
                    "ALTER TABLE transcript_turns ADD COLUMN reasoning_content TEXT"
                )
            if "authorship_cycle_id" not in transcript_columns:
                connection.execute(
                    "ALTER TABLE transcript_turns ADD COLUMN authorship_cycle_id TEXT"
                )
            if "voice_segment_kind" not in transcript_columns:
                connection.execute(
                    """
                    ALTER TABLE transcript_turns
                    ADD COLUMN voice_segment_kind TEXT CHECK (
                        voice_segment_kind IS NULL OR voice_segment_kind IN (
                            'bridge', 'continuation', 'repair', 'clarification'
                        )
                    )
                    """
                )
            if "triggering_revision_id" not in transcript_columns:
                connection.execute(
                    """
                    ALTER TABLE transcript_turns
                    ADD COLUMN triggering_revision_id TEXT
                    REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL
                    """
                )
            if "trigger_kind" not in transcript_columns:
                connection.execute(
                    "ALTER TABLE transcript_turns ADD COLUMN trigger_kind TEXT"
                )
            if "trigger_ref" not in transcript_columns:
                connection.execute(
                    "ALTER TABLE transcript_turns ADD COLUMN trigger_ref TEXT"
                )
            if "initiated_at" not in transcript_columns:
                connection.execute(
                    "ALTER TABLE transcript_turns ADD COLUMN initiated_at TEXT"
                )
            if "delivery_plan_json" not in transcript_columns:
                connection.execute(
                    """
                    ALTER TABLE transcript_turns
                    ADD COLUMN delivery_plan_json TEXT
                    """
                )
            if "delivery_plan_authored" not in transcript_columns:
                connection.execute(
                    """
                    ALTER TABLE transcript_turns
                    ADD COLUMN delivery_plan_authored INTEGER
                    CHECK (
                        delivery_plan_authored IS NULL
                        OR delivery_plan_authored IN (0, 1)
                    )
                    """
                )
            if "delivery_plan_source" not in transcript_columns:
                connection.execute(
                    """
                    ALTER TABLE transcript_turns
                    ADD COLUMN delivery_plan_source TEXT CHECK (
                        delivery_plan_source IS NULL
                        OR delivery_plan_source IN (
                            'deepseek', 'gemma_rescue', 'neutral_deadline',
                            'mixed'
                        )
                    )
                    """
                )
            if "authority_role" not in transcript_columns:
                connection.execute(
                    """
                    ALTER TABLE transcript_turns
                    ADD COLUMN authority_role TEXT CHECK (
                        authority_role IS NULL
                        OR authority_role IN (
                            'non_authoritative_preamble',
                            'authoritative_answer'
                        )
                    )
                    """
                )
            session_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(sessions)"
                ).fetchall()
            }
            if "continued_from_session_id" not in session_columns:
                connection.execute(
                    """
                    ALTER TABLE sessions
                    ADD COLUMN continued_from_session_id TEXT REFERENCES sessions(id)
                    """
                )
            if "deleted_at" not in session_columns:
                connection.execute(
                    "ALTER TABLE sessions ADD COLUMN deleted_at TEXT"
                )
            if "conversation_brain" not in session_columns:
                connection.execute(
                    """
                    ALTER TABLE sessions
                    ADD COLUMN conversation_brain TEXT NOT NULL DEFAULT 'deepseek'
                    """
                )
            generation_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(text_generation_jobs)"
                ).fetchall()
            }
            if "conversation_brain" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN conversation_brain TEXT NOT NULL DEFAULT 'deepseek'
                    """
                )
            if "response_mode" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN response_mode TEXT NOT NULL DEFAULT 'text'
                    CHECK (response_mode IN ('text', 'spoken'))
                    """
                )
            if "delivery_plan_json" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN delivery_plan_json TEXT
                    """
                )
            if "generation_kind" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN generation_kind TEXT NOT NULL DEFAULT 'primary'
                    """
                )
            if "cause_revision_id" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN cause_revision_id TEXT
                    REFERENCES transcript_turn_revisions(id) ON DELETE SET NULL
                    """
                )
            if "committed_bridge_text" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN committed_bridge_text TEXT
                    """
                )
            # Historical completed rows retain their provenance, but an
            # unfinished job from the retired binding bridge must never resume
            # that obsolete route after upgrade.
            connection.execute(
                """
                UPDATE text_generation_jobs
                SET committed_bridge_text = NULL
                WHERE status IN ('queued', 'running', 'cancel_requested')
                  AND committed_bridge_text IS NOT NULL
                """
            )
            if "nonbinding_preamble_text" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN nonbinding_preamble_text TEXT
                    """
                )
            # Pending Gemma preambles are non-authoritative and may never be
            # heard. Keep the compatibility column, but remove any value written
            # by older builds; the active runtime carries it only in RAM.
            connection.execute(
                """
                UPDATE text_generation_jobs
                SET nonbinding_preamble_text = NULL
                WHERE nonbinding_preamble_text IS NOT NULL
                """
            )
            if "delivery_plan_source" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN delivery_plan_source TEXT CHECK (
                        delivery_plan_source IS NULL
                        OR delivery_plan_source IN (
                            'deepseek', 'gemma_rescue', 'neutral_deadline',
                            'mixed'
                        )
                    )
                    """
                )
            if "deepseek_header_valid" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN deepseek_header_valid INTEGER CHECK (
                        deepseek_header_valid IS NULL
                        OR deepseek_header_valid IN (0, 1)
                    )
                    """
                )
            if "performance_events_json" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN performance_events_json TEXT NOT NULL DEFAULT '[]'
                    """
                )
            if "voice_session_id" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN voice_session_id TEXT
                    REFERENCES voice_sessions(id) ON DELETE SET NULL
                    """
                )
            if "voice_call_id" not in generation_columns:
                connection.execute(
                    """
                    ALTER TABLE text_generation_jobs
                    ADD COLUMN voice_call_id TEXT
                    REFERENCES voice_calls(id) ON DELETE SET NULL
                    """
                )
            for table_name in ("cognitive_turns", "turn_routes"):
                table_columns = {
                    str(row["name"])
                    for row in connection.execute(
                        f"PRAGMA table_info({table_name})"
                    ).fetchall()
                }
                for column_name, on_delete in (
                    ("voice_session_id", "CASCADE"),
                    ("voice_call_id", "CASCADE"),
                ):
                    if column_name not in table_columns:
                        referenced_table = (
                            "voice_sessions"
                            if column_name == "voice_session_id"
                            else "voice_calls"
                        )
                        connection.execute(
                            f"ALTER TABLE {table_name} "
                            f"ADD COLUMN {column_name} TEXT "
                            f"REFERENCES {referenced_table}(id) "
                            f"ON DELETE {on_delete}"
                        )
            voice_session_columns = {
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA table_info(voice_sessions)"
                ).fetchall()
            }
            if "gemma_input_mode" not in voice_session_columns:
                connection.execute(
                    """
                    ALTER TABLE voice_sessions
                    ADD COLUMN gemma_input_mode TEXT
                    CHECK (
                        gemma_input_mode IS NULL
                        OR gemma_input_mode IN (
                            'stable_text', 'audio_preview', 'endpoint_audio'
                        )
                    )
                    """
                )
            if "authoritative_brain" not in voice_session_columns:
                connection.execute(
                    """
                    ALTER TABLE voice_sessions
                    ADD COLUMN authoritative_brain TEXT
                    CHECK (
                        authoritative_brain IS NULL
                        OR authoritative_brain = 'deepseek'
                    )
                    """
                )
            self._scrub_legacy_voice_privacy(connection)
            self._ensure_generation_jobs_allow_repair(connection)
            self._backfill_transcript_revisions(connection)
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_text_generation_jobs_session_status
                ON text_generation_jobs(session_id, status, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_text_generation_jobs_user_created
                ON text_generation_jobs(user_turn_id, created_at)
                """
            )
            memory_review_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(memory_reviews)"
                ).fetchall()
            }
            if "memory_version_id" not in memory_review_columns:
                connection.execute(
                    "ALTER TABLE memory_reviews ADD COLUMN memory_version_id TEXT"
                )
            if "background_run_id" not in memory_review_columns:
                connection.execute(
                    "ALTER TABLE memory_reviews ADD COLUMN background_run_id TEXT"
                )
            graph_node_source_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(memory_graph_node_sources)"
                ).fetchall()
            }
            if "memory_version_id" not in graph_node_source_columns:
                connection.execute(
                    """
                    ALTER TABLE memory_graph_node_sources
                    ADD COLUMN memory_version_id TEXT
                    REFERENCES memory_versions(id) ON DELETE CASCADE
                    """
                )
            for review_table in (
                "memory_graph_node_reviews",
                "memory_graph_edge_reviews",
            ):
                review_columns = {
                    row["name"]
                    for row in connection.execute(
                        f"PRAGMA table_info({review_table})"
                    ).fetchall()
                }
                if "background_run_id" not in review_columns:
                    connection.execute(
                        f"ALTER TABLE {review_table} "
                        "ADD COLUMN background_run_id TEXT"
                    )
            connection.execute(
                """
                UPDATE memory_reviews
                SET memory_version_id = (
                    SELECT memory_versions.id
                    FROM memory_versions
                    WHERE memory_versions.memory_id = memory_reviews.memory_id
                      AND memory_versions.created_at <= memory_reviews.created_at
                    ORDER BY memory_versions.version_no DESC
                    LIMIT 1
                )
                WHERE memory_version_id IS NULL
                """
            )
            connection.execute(
                """
                UPDATE memory_graph_node_sources
                SET memory_version_id = (
                    SELECT version.memory_version_id
                    FROM memory_graph_node_versions AS version
                    WHERE version.id =
                          memory_graph_node_sources.node_version_id
                )
                WHERE memory_version_id IS NULL
                  AND EXISTS (
                      SELECT 1
                      FROM memory_graph_node_versions AS version
                      WHERE version.id =
                            memory_graph_node_sources.node_version_id
                        AND version.memory_version_id IS NOT NULL
                  )
                """
            )
            connection.execute(
                """
                UPDATE memory_reviews
                SET memory_version_id = (
                    SELECT memory_items.current_version_id
                    FROM memory_items
                    WHERE memory_items.id = memory_reviews.memory_id
                )
                WHERE memory_version_id IS NULL
                """
            )
            self._ensure_memory_reviews_support_unsure(connection)
            memory_version_columns = {
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA table_info(memory_versions)"
                ).fetchall()
            }
            if "claim_metadata_json" not in memory_version_columns:
                connection.execute(
                    """
                    ALTER TABLE memory_versions
                    ADD COLUMN claim_metadata_json TEXT NOT NULL DEFAULT '{}'
                    """
                )
            tool_invocation_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(tool_invocations)"
                ).fetchall()
            }
            for column_name, column_type in (
                ("generation_job_id", "TEXT"),
                ("evi_call_id", "TEXT"),
                (
                    "voice_session_id",
                    "TEXT REFERENCES voice_sessions(id) ON DELETE SET NULL",
                ),
                (
                    "voice_call_id",
                    "TEXT REFERENCES voice_calls(id) ON DELETE SET NULL",
                ),
                ("user_turn_id", "TEXT"),
                ("assistant_turn_id", "TEXT"),
            ):
                if column_name not in tool_invocation_columns:
                    connection.execute(
                        f"ALTER TABLE tool_invocations "
                        f"ADD COLUMN {column_name} {column_type}"
                    )
            action_receipt_columns = {
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA table_info(action_receipts)"
                ).fetchall()
            }
            for column_name, column_type in (
                (
                    "voice_session_id",
                    "TEXT REFERENCES voice_sessions(id) ON DELETE SET NULL",
                ),
                (
                    "voice_call_id",
                    "TEXT REFERENCES voice_calls(id) ON DELETE SET NULL",
                ),
            ):
                if column_name not in action_receipt_columns:
                    connection.execute(
                        f"ALTER TABLE action_receipts "
                        f"ADD COLUMN {column_name} {column_type}"
                    )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_reviews_version_created
                ON memory_reviews(memory_version_id, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tool_invocations_generation_job
                ON tool_invocations(generation_job_id, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_text_generation_jobs_voice_session
                ON text_generation_jobs(voice_session_id, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_text_generation_jobs_voice_call
                ON text_generation_jobs(voice_call_id, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tool_invocations_evi_call
                ON tool_invocations(evi_call_id, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tool_invocations_voice_call
                ON tool_invocations(voice_call_id, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_action_receipts_voice_call
                ON action_receipts(voice_call_id, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_cognitive_turns_voice_call
                ON cognitive_turns(voice_call_id)
                """
            )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_turn_routes_voice_call
                ON turn_routes(voice_call_id)
                WHERE voice_call_id IS NOT NULL
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_voice_candidates_design_source_created
                ON voice_candidates(design_source_candidate_id, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                    idx_memory_graph_node_sources_memory_version
                ON memory_graph_node_sources(memory_version_id)
                """
            )
            connection.execute(
                """
                INSERT INTO app_meta(key, value) VALUES('schema_version', '14')
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """
            )
            connection.execute("PRAGMA optimize")
            connection.commit()

    @staticmethod
    def _initialize_hybrid_intake_cutover(
        connection: sqlite3.Connection,
        initialization_started_at: str,
    ) -> None:
        """Cut over once without replaying unfinished mutable-snapshot jobs."""

        existing = connection.execute(
            """
            SELECT value
            FROM app_meta
            WHERE key = 'memory_hybrid_cutover_at'
            """
        ).fetchone()
        if existing is not None:
            return
        connection.execute(
            """
            INSERT INTO app_meta(key, value)
            VALUES ('memory_hybrid_cutover_at', ?)
            """,
            (initialization_started_at,),
        )
        connection.execute(
            """
            UPDATE memory_intake_jobs
            SET status = 'cancelled',
                lease_expires_at = NULL,
                error_code = 'hybrid_intake_cutover',
                error = (
                    'Cancelled at the hybrid intake cutover before semantic '
                    || 'processing; the immutable legacy receipt is retained.'
                ),
                updated_at = ?,
                completed_at = COALESCE(completed_at, ?)
            WHERE status IN ('queued', 'running', 'retry_pending')
              AND COALESCE(
                    json_extract(input_snapshot_json, '$.checkpointVersion'),
                    0
                  ) != 1
            """,
            (initialization_started_at, initialization_started_at),
        )

    @staticmethod
    def _ensure_memory_intake_jobs_retain_deleted_turn_ids(
        connection: sqlite3.Connection,
    ) -> None:
        """Remove the legacy turn FK without changing the immutable intake ledger."""

        turn_foreign_key = next(
            (
                row
                for row in connection.execute(
                    "PRAGMA foreign_key_list(memory_intake_jobs)"
                ).fetchall()
                if str(row["from"]) == "user_turn_id"
                and str(row["table"]) == "transcript_turns"
            ),
            None,
        )
        if turn_foreign_key is None:
            return

        schema = connection.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table' AND name = 'memory_intake_jobs'
            """
        ).fetchone()
        if schema is None or not schema["sql"]:
            raise RuntimeError("memory_intake_jobs CREATE TABLE SQL is unavailable")
        create_sql = str(schema["sql"])
        retained_sql, replacement_count = re.subn(
            r"""
            (?P<column>
                \buser_turn_id\s+TEXT\s+NOT\s+NULL
            )
            \s+REFERENCES\s+transcript_turns\s*\(\s*id\s*\)
            \s+ON\s+DELETE\s+CASCADE
            """,
            r"\g<column>",
            create_sql,
            count=1,
            flags=re.IGNORECASE | re.DOTALL | re.VERBOSE,
        )
        if replacement_count != 1:
            raise RuntimeError(
                "Unable to remove the memory intake user-turn foreign key"
            )

        temporary_name = "__maya_migrate_memory_intake_jobs_retention"
        temporary_table = connection.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = ?
            """,
            (temporary_name,),
        ).fetchone()
        if temporary_table is not None:
            raise RuntimeError("Memory intake retention migration table already exists")
        table_pattern = (
            r"(?is)^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
            r"(?:memory_intake_jobs|[`\"\[]memory_intake_jobs[`\"\]])"
        )
        temporary_sql = re.sub(
            table_pattern,
            f"CREATE TABLE {_quoted_identifier(temporary_name)}",
            retained_sql,
            count=1,
        )
        if temporary_sql == retained_sql:
            raise RuntimeError("Unable to prepare memory intake retention migration")

        dependent_objects = connection.execute(
            """
            SELECT type, name, sql
            FROM sqlite_master
            WHERE tbl_name = 'memory_intake_jobs'
              AND type IN ('index', 'trigger')
              AND sql IS NOT NULL
            ORDER BY type, name
            """
        ).fetchall()
        ordinary_columns = [
            str(row["name"])
            for row in connection.execute(
                "PRAGMA table_xinfo(memory_intake_jobs)"
            ).fetchall()
            if int(row["hidden"] or 0) == 0
        ]
        expected_row_count = int(
            connection.execute(
                "SELECT COUNT(*) FROM memory_intake_jobs"
            ).fetchone()[0]
        )
        foreign_key_state = {
            tuple(row)
            for row in connection.execute("PRAGMA foreign_key_check").fetchall()
        }
        foreign_keys_enabled = bool(
            connection.execute("PRAGMA foreign_keys").fetchone()[0]
        )

        connection.commit()
        connection.execute("PRAGMA foreign_keys = OFF")
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(temporary_sql)
            column_list = ", ".join(
                _quoted_identifier(name) for name in ordinary_columns
            )
            connection.execute(
                "INSERT INTO "
                + _quoted_identifier(temporary_name)
                + f" ({column_list}) SELECT {column_list} "
                "FROM memory_intake_jobs"
            )
            copied_row_count = int(
                connection.execute(
                    "SELECT COUNT(*) FROM "
                    + _quoted_identifier(temporary_name)
                ).fetchone()[0]
            )
            if copied_row_count != expected_row_count:
                raise RuntimeError(
                    "Memory intake retention migration did not preserve every job"
                )
            connection.execute("DROP TABLE memory_intake_jobs")
            connection.execute(
                "ALTER TABLE "
                + _quoted_identifier(temporary_name)
                + " RENAME TO memory_intake_jobs"
            )
            for object_row in dependent_objects:
                connection.execute(str(object_row["sql"]))
            migrated_foreign_key_state = {
                tuple(row)
                for row in connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()
            }
            if migrated_foreign_key_state != foreign_key_state:
                raise RuntimeError(
                    "Memory intake retention migration changed foreign-key integrity"
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.execute(
                "PRAGMA foreign_keys = "
                + ("ON" if foreign_keys_enabled else "OFF")
            )

    @staticmethod
    def _ensure_transcript_revisions_allow_gemma_e4(
        connection: sqlite3.Connection,
    ) -> None:
        """Expand the transcript source constraint without rewriting provenance."""

        schema = connection.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table' AND name = 'transcript_turn_revisions'
            """
        ).fetchone()
        if schema is None or not schema["sql"]:
            raise RuntimeError(
                "transcript_turn_revisions CREATE TABLE SQL is unavailable"
            )
        create_sql = str(schema["sql"])
        source_check = re.compile(
            r"""
            (?P<prefix>
                \bsource_kind\s+TEXT\s+NOT\s+NULL\s+CHECK\s*\(\s*
                source_kind\s+IN\s*\(
            )
            (?P<values>[^)]*)
            (?P<suffix>\)\s*\))
            """,
            re.IGNORECASE | re.DOTALL | re.VERBOSE,
        )
        match = source_check.search(create_sql)
        if match is None:
            raise RuntimeError(
                "Unable to locate transcript source_kind constraint"
            )
        values = str(match.group("values"))
        if re.search(r"(?i)(?<![\w])['\"]gemma_e4['\"](?![\w])", values):
            return
        expanded_sql = (
            create_sql[: match.start()]
            + str(match.group("prefix"))
            + values.rstrip()
            + ", 'gemma_e4'"
            + values[len(values.rstrip()) :]
            + str(match.group("suffix"))
            + create_sql[match.end() :]
        )

        table_pattern = (
            r"(?is)^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
            r"(?:transcript_turn_revisions|[`\"\[]"
            r"transcript_turn_revisions[`\"\]])"
        )
        temporary_name = "__maya_migrate_transcript_revisions_gemma_e4"
        temporary_table = connection.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = ?
            """,
            (temporary_name,),
        ).fetchone()
        if temporary_table is not None:
            raise RuntimeError(
                "Transcript source_kind migration table already exists"
            )
        create_temporary_sql = re.sub(
            table_pattern,
            f"CREATE TABLE {_quoted_identifier(temporary_name)}",
            expanded_sql,
            count=1,
        )
        if create_temporary_sql == expanded_sql:
            raise RuntimeError(
                "Unable to prepare transcript source_kind migration"
            )

        dependent_objects = connection.execute(
            """
            SELECT type, name, sql
            FROM sqlite_master
            WHERE tbl_name = 'transcript_turn_revisions'
              AND type IN ('index', 'trigger')
              AND sql IS NOT NULL
            ORDER BY type, name
            """
        ).fetchall()
        ordinary_columns = [
            str(row["name"])
            for row in connection.execute(
                "PRAGMA table_xinfo(transcript_turn_revisions)"
            ).fetchall()
            if int(row["hidden"] or 0) == 0
        ]
        expected_row_count = int(
            connection.execute(
                "SELECT COUNT(*) FROM transcript_turn_revisions"
            ).fetchone()[0]
        )
        foreign_key_state = {
            tuple(row)
            for row in connection.execute("PRAGMA foreign_key_check").fetchall()
        }
        foreign_keys_enabled = bool(
            connection.execute("PRAGMA foreign_keys").fetchone()[0]
        )

        connection.commit()
        connection.execute("PRAGMA foreign_keys = OFF")
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(create_temporary_sql)
            column_list = ", ".join(
                _quoted_identifier(name) for name in ordinary_columns
            )
            connection.execute(
                "INSERT INTO "
                + _quoted_identifier(temporary_name)
                + f" ({column_list}) SELECT {column_list} "
                "FROM transcript_turn_revisions"
            )
            copied_row_count = int(
                connection.execute(
                    "SELECT COUNT(*) FROM "
                    + _quoted_identifier(temporary_name)
                ).fetchone()[0]
            )
            if copied_row_count != expected_row_count:
                raise RuntimeError(
                    "Transcript source_kind migration did not preserve every row"
                )
            connection.execute("DROP TABLE transcript_turn_revisions")
            connection.execute(
                "ALTER TABLE "
                + _quoted_identifier(temporary_name)
                + " RENAME TO transcript_turn_revisions"
            )
            for object_row in dependent_objects:
                connection.execute(str(object_row["sql"]))
            migrated_foreign_key_state = {
                tuple(row)
                for row in connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()
            }
            if migrated_foreign_key_state != foreign_key_state:
                raise RuntimeError(
                    "Transcript source_kind migration changed foreign-key integrity"
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.execute(
                "PRAGMA foreign_keys = "
                + ("ON" if foreign_keys_enabled else "OFF")
            )

    @staticmethod
    def _scrub_legacy_voice_privacy(
        connection: sqlite3.Connection,
    ) -> None:
        """Remove volatile voice text written by pre-privacy builds."""

        linked_preamble_fragment_refs = {
            (
                str(row["voice_call_id"] or ""),
                str(row["fragment_id"] or ""),
            )
            for row in connection.execute(
                """
                SELECT span.voice_call_id, span.fragment_id
                FROM voice_audio_spans AS span
                JOIN transcript_turns AS turn
                  ON turn.id = span.assistant_turn_id
                WHERE turn.authority_role = 'non_authoritative_preamble'
                """
            ).fetchall()
        }
        linked_preamble_fragment_ids = {
            fragment_id
            for _voice_call_id, fragment_id in linked_preamble_fragment_refs
            if fragment_id
        }
        preamble_fragment_refs = set(linked_preamble_fragment_refs)
        event_rows = connection.execute(
            """
            SELECT id, voice_call_id, event_type, fragment_id, payload_json
            FROM voice_events
            WHERE event_type IN (
                    'transcript.delta',
                    'transcript.stable',
                    'assistant.preamble.clause_ready',
                    'audio.start'
                )
               OR fragment_id IS NOT NULL
            """
        ).fetchall()
        for row in event_rows:
            event_type = str(row["event_type"] or "")
            raw_payload = str(row["payload_json"] or "")
            try:
                decoded = json.loads(raw_payload)
            except (TypeError, ValueError, json.JSONDecodeError):
                decoded = None
            payload = decoded if isinstance(decoded, dict) else None
            authority_role = (
                str(
                    payload.get("authorityRole")
                    or payload.get("authority_role")
                    or ""
                )
                if payload is not None
                else ""
            )
            fragment_id = str(
                row["fragment_id"]
                or (
                    payload.get("fragmentId")
                    or payload.get("fragment_id")
                    or ""
                    if payload is not None
                    else ""
                )
            )
            voice_call_id = str(row["voice_call_id"] or "")
            if (
                not authority_role
                and fragment_id
                and (
                    (voice_call_id, fragment_id)
                    in linked_preamble_fragment_refs
                    or (
                        not voice_call_id
                        and fragment_id in linked_preamble_fragment_ids
                    )
                )
            ):
                authority_role = "non_authoritative_preamble"
            if (
                fragment_id
                and authority_role == "non_authoritative_preamble"
                and (
                    event_type == "audio.start"
                    or event_type.startswith("assistant.preamble.")
                )
            ):
                preamble_fragment_refs.add(
                    (voice_call_id, fragment_id)
                )

            redact_fields: set[str] = set()
            if event_type in {"transcript.delta", "transcript.stable"}:
                redact_fields.update(
                    {
                        "alternatives",
                        "phraseText",
                        "stableText",
                        "text",
                        "transcript",
                    }
                )
            if event_type == "assistant.preamble.clause_ready":
                redact_fields.add("text")
            if (
                event_type == "audio.start"
                and authority_role == "non_authoritative_preamble"
            ):
                redact_fields.add("text")
            if not redact_fields:
                continue
            if payload is None:
                sanitized: dict[str, Any] = {
                    "legacyPayloadRedacted": True,
                    "redactedFields": ["legacyPayload"],
                }
            else:
                sanitized = dict(payload)
                existing_redactions = sanitized.get("redactedFields")
                redacted = (
                    [str(field) for field in existing_redactions]
                    if isinstance(existing_redactions, list)
                    else (
                        [str(existing_redactions)]
                        if existing_redactions
                        else []
                    )
                )
                for field in sorted(redact_fields):
                    if field not in sanitized:
                        continue
                    value = sanitized.pop(field)
                    if field not in redacted:
                        redacted.append(field)
                    character_field = f"{field}Characters"
                    if (
                        isinstance(value, str)
                        and character_field not in sanitized
                    ):
                        sanitized[character_field] = len(value)
                if redacted:
                    sanitized["redactedFields"] = sorted(set(redacted))
            encoded = canonical_json(sanitized)
            if encoded != raw_payload:
                connection.execute(
                    """
                    UPDATE voice_events
                    SET payload_json = ?
                    WHERE id = ?
                    """,
                    (encoded, row["id"]),
                )

        span_rows = connection.execute(
            """
            SELECT span.id, span.voice_call_id, span.assistant_turn_id,
                   span.fragment_id, span.sequence_no, span.text,
                   span.text_start, span.text_end, span.sample_start,
                   span.sample_end, span.played_samples,
                   turn.authority_role
            FROM voice_audio_spans AS span
            LEFT JOIN transcript_turns AS turn
              ON turn.id = span.assistant_turn_id
            ORDER BY span.voice_call_id, span.sequence_no, span.id
            """
        ).fetchall()
        turn_evidence: dict[str, list[tuple[int, int, bool]]] = {}
        for row in span_rows:
            voice_call_id = str(row["voice_call_id"] or "")
            fragment_id = str(row["fragment_id"] or "")
            event_attributed = bool(
                (voice_call_id, fragment_id) in preamble_fragment_refs
                or ("", fragment_id) in preamble_fragment_refs
            )
            is_preamble = bool(
                row["authority_role"] == "non_authoritative_preamble"
                or event_attributed
            )
            if not is_preamble:
                continue
            sample_start = max(0, int(row["sample_start"] or 0))
            sample_end = (
                int(row["sample_end"])
                if row["sample_end"] is not None
                else None
            )
            total_samples = (
                max(0, sample_end - sample_start)
                if sample_end is not None
                else 0
            )
            fully_acknowledged = bool(
                total_samples > 0
                and int(row["played_samples"] or 0) >= total_samples
            )
            text_start = max(0, int(row["text_start"] or 0))
            text_end = max(text_start, int(row["text_end"] or text_start))
            if not fully_acknowledged and (
                str(row["text"] or "") or text_end != text_start
            ):
                connection.execute(
                    """
                    UPDATE voice_audio_spans
                    SET text = '', text_end = text_start
                    WHERE id = ?
                    """,
                    (row["id"],),
                )
                text_end = text_start
            if (
                row["assistant_turn_id"]
                and row["authority_role"] == "non_authoritative_preamble"
            ):
                turn_evidence.setdefault(
                    str(row["assistant_turn_id"]),
                    [],
                ).append((text_start, text_end, fully_acknowledged))

        preamble_turns = connection.execute(
            """
            SELECT id, content, delivery_state, heard_through
            FROM transcript_turns
            WHERE authority_role = 'non_authoritative_preamble'
            """
        ).fetchall()
        for turn in preamble_turns:
            content = str(turn["content"] or "")
            evidence = turn_evidence.get(str(turn["id"]), [])
            if evidence:
                safe_boundary = max(
                    (
                        text_end
                        for _text_start, text_end, complete in evidence
                        if complete
                    ),
                    default=0,
                )
                incomplete_starts = [
                    text_start
                    for text_start, _text_end, complete in evidence
                    if not complete
                ]
                if incomplete_starts:
                    safe_boundary = min(
                        safe_boundary,
                        min(incomplete_starts),
                    )
            elif (
                str(turn["delivery_state"] or "") == "complete"
                and int(turn["heard_through"] or 0) >= len(content)
            ):
                safe_boundary = len(content)
            else:
                safe_boundary = 0
            safe_boundary = min(len(content), max(0, safe_boundary))
            if (
                len(content) != safe_boundary
                or int(turn["heard_through"] or 0) != safe_boundary
            ):
                connection.execute(
                    """
                    UPDATE transcript_turns
                    SET content = SUBSTR(content, 1, ?),
                        heard_through = ?
                    WHERE id = ?
                    """,
                    (safe_boundary, safe_boundary, turn["id"]),
                )

    @staticmethod
    def _ensure_generation_jobs_allow_repair(
        connection: sqlite3.Connection,
    ) -> None:
        """Remove the legacy one-generation-per-user-turn constraint in place."""

        unique_user_turn_indexes: list[tuple[str, str]] = []
        for index in connection.execute(
            "PRAGMA index_list(text_generation_jobs)"
        ).fetchall():
            if not bool(index["unique"]):
                continue
            index_name = str(index["name"])
            columns = [
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA index_info("
                    + _quoted_identifier(index_name)
                    + ")"
                ).fetchall()
            ]
            if columns == ["user_turn_id"]:
                unique_user_turn_indexes.append(
                    (index_name, str(index["origin"] or ""))
                )
        if not unique_user_turn_indexes:
            return
        if all(
            origin == "c"
            for _name, origin in unique_user_turn_indexes
        ):
            for index_name, _origin in unique_user_turn_indexes:
                connection.execute(
                    "DROP INDEX " + _quoted_identifier(index_name)
                )
            return

        schema = connection.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table' AND name = 'text_generation_jobs'
            """
        ).fetchone()
        if schema is None or not schema["sql"]:
            raise RuntimeError(
                "text_generation_jobs CREATE TABLE SQL is unavailable"
            )
        legacy_index_names = {
            name for name, _origin in unique_user_turn_indexes
        }
        dependent_objects = connection.execute(
            """
            SELECT type, name, sql
            FROM sqlite_master
            WHERE tbl_name = 'text_generation_jobs'
              AND type IN ('index', 'trigger')
              AND sql IS NOT NULL
            ORDER BY type, name
            """
        ).fetchall()
        ordinary_columns = [
            str(row["name"])
            for row in connection.execute(
                "PRAGMA table_xinfo(text_generation_jobs)"
            ).fetchall()
            if int(row["hidden"] or 0) == 0
        ]
        temporary_name = "text_generation_jobs_repair"
        create_temporary_sql = _without_unique_column_constraint(
            str(schema["sql"]),
            table_name="text_generation_jobs",
            temporary_name=temporary_name,
            column_name="user_turn_id",
        )

        connection.commit()
        connection.execute("PRAGMA foreign_keys = OFF")
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DROP TABLE IF EXISTS "
                + _quoted_identifier(temporary_name)
            )
            connection.execute(create_temporary_sql)
            column_list = ", ".join(
                _quoted_identifier(name) for name in ordinary_columns
            )
            connection.execute(
                "INSERT INTO "
                + _quoted_identifier(temporary_name)
                + f" ({column_list}) SELECT {column_list} "
                "FROM text_generation_jobs"
            )
            connection.execute("DROP TABLE text_generation_jobs")
            connection.execute(
                "ALTER TABLE "
                + _quoted_identifier(temporary_name)
                + " RENAME TO text_generation_jobs"
            )
            for object_row in dependent_objects:
                if str(object_row["name"]) in legacy_index_names:
                    continue
                connection.execute(str(object_row["sql"]))
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.execute("PRAGMA foreign_keys = ON")

    @staticmethod
    def _backfill_transcript_revisions(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            """
            SELECT turn.id, turn.content, turn.trigger_kind,
                   EXISTS(
                       SELECT 1 FROM voice_calls
                       WHERE voice_calls.user_turn_id = turn.id
                   ) AS is_voice
            FROM transcript_turns AS turn
            WHERE turn.role = 'user'
              AND NOT EXISTS(
                  SELECT 1 FROM transcript_turn_revisions AS revision
                  WHERE revision.turn_id = turn.id
              )
            ORDER BY turn.created_at, turn.ordinal
            """
        ).fetchall()
        now = utc_now()
        for row in rows:
            source_kind = (
                "moonshine_fast"
                if bool(row["is_voice"])
                else "typed"
                if str(row["trigger_kind"] or "") == "user_input"
                else "legacy"
            )
            connection.execute(
                """
                INSERT INTO transcript_turn_revisions(
                    id, turn_id, revision_no, content, source_kind,
                    lifecycle, change_class, metadata_json,
                    created_at, activated_at
                ) VALUES (?, ?, 1, ?, ?, 'active', 'initial', ?, ?, ?)
                """,
                (
                    new_id("transcript-revision"),
                    str(row["id"]),
                    str(row["content"]),
                    source_kind,
                    json.dumps({"backfilled": True}),
                    now,
                    now,
                ),
            )

    def reconcile_interrupted_voice_runtime(
        self,
        *,
        started_before: str,
    ) -> dict[str, int]:
        """Terminalize provider-neutral voice work that cannot survive a restart."""
        reason = "Interrupted by a Maya service restart."
        live_call_statuses = (
            "'queued', 'running', 'synthesizing', 'playing'"
        )
        with self.transaction() as connection:
            interrupted_turns = connection.execute(
                f"""
                UPDATE transcript_turns
                SET delivery_state = 'interrupted',
                    heard_through = COALESCE(heard_through, 0)
                WHERE delivery_state = 'pending'
                  AND role = 'assistant'
                  AND (
                      session_id IN (
                          SELECT session_id
                          FROM voice_sessions
                          WHERE status IN ('connecting', 'active')
                            AND started_at < ?
                      )
                      OR id IN (
                          SELECT assistant_turn_id
                          FROM voice_calls
                          WHERE assistant_turn_id IS NOT NULL
                            AND status IN ({live_call_statuses})
                            AND created_at < ?
                      )
                  )
                """,
                (started_before, started_before),
            ).rowcount
            connection.execute(
                """
                UPDATE transcript_turns
                SET content = SUBSTR(
                    content,
                    1,
                    MAX(0, COALESCE(heard_through, 0))
                )
                WHERE authority_role = 'non_authoritative_preamble'
                  AND delivery_state = 'interrupted'
                  AND LENGTH(content) > MAX(0, COALESCE(heard_through, 0))
                """
            )
            connection.execute(
                """
                UPDATE voice_calls
                SET assistant_turn_id = NULL
                WHERE assistant_turn_id IN (
                    SELECT id
                    FROM transcript_turns
                    WHERE authority_role = 'non_authoritative_preamble'
                      AND delivery_state = 'interrupted'
                      AND content = ''
                )
                """
            )
            connection.execute(
                """
                UPDATE evi_clm_calls
                SET assistant_turn_id = NULL
                WHERE assistant_turn_id IN (
                    SELECT id
                    FROM transcript_turns
                    WHERE authority_role = 'non_authoritative_preamble'
                      AND delivery_state = 'interrupted'
                      AND content = ''
                )
                """
            )
            connection.execute(
                """
                DELETE FROM transcript_turns
                WHERE authority_role = 'non_authoritative_preamble'
                  AND delivery_state = 'interrupted'
                  AND content = ''
                """
            )
            interrupted_spans = connection.execute(
                f"""
                UPDATE voice_audio_spans
                SET delivery_state = 'interrupted', updated_at = ?
                WHERE delivery_state IN ('pending', 'playing')
                  AND voice_call_id IN (
                      SELECT id
                      FROM voice_calls
                      WHERE status IN ({live_call_statuses})
                        AND created_at < ?
                  )
                """,
                (started_before, started_before),
            ).rowcount
            interrupted_jobs = connection.execute(
                f"""
                UPDATE text_generation_jobs
                SET status = 'error',
                    phase = 'error',
                    finish_reason = 'voice_runtime_restart',
                    error = COALESCE(error, ?),
                    updated_at = ?,
                    completed_at = COALESCE(completed_at, ?)
                WHERE status IN ('queued', 'running', 'cancel_requested')
                  AND voice_call_id IN (
                      SELECT id
                      FROM voice_calls
                      WHERE status IN ({live_call_statuses})
                        AND created_at < ?
                  )
                """,
                (reason, started_before, started_before, started_before),
            ).rowcount
            interrupted_calls = connection.execute(
                f"""
                UPDATE voice_calls
                SET status = 'error',
                    phase = 'error',
                    error = COALESCE(error, ?),
                    updated_at = ?,
                    completed_at = COALESCE(completed_at, ?)
                WHERE status IN ({live_call_statuses})
                  AND created_at < ?
                """,
                (reason, started_before, started_before, started_before),
            ).rowcount
            interrupted_sessions = connection.execute(
                """
                UPDATE voice_sessions
                SET status = 'error',
                    error = COALESCE(error, ?),
                    updated_at = ?,
                    ended_at = COALESCE(ended_at, ?)
                WHERE status IN ('connecting', 'active')
                  AND started_at < ?
                """,
                (
                    reason,
                    started_before,
                    started_before,
                    started_before,
                ),
            ).rowcount
        return {
            "sessions": interrupted_sessions,
            "calls": interrupted_calls,
            "jobs": interrupted_jobs,
            "turns": interrupted_turns,
            "spans": interrupted_spans,
            "audioSpans": interrupted_spans,
        }

    def ensure_qwen_runtime_binding(
        self,
        *,
        model_id: str,
        model_revision: str,
        voice_mode: str,
        profile_id: str,
        profile_version: str,
        source_ref: str,
        consent_ref: str,
        config: dict[str, Any] | None = None,
        endpoint_url: str | None = None,
        voice_ref: str | None = None,
        voice_name: str | None = None,
        artifact_path: str | Path | None = None,
        artifact_sha256: str | None = None,
        created_by: str = "systems_engineer",
    ) -> dict[str, Any]:
        """Idempotently activate one provenance-bearing Qwen runtime binding."""
        binding_id = stable_id(
            "voice-runtime-binding",
            "qwen3_tts",
            model_id,
            model_revision,
            voice_mode,
            profile_id,
            profile_version,
            voice_ref or "",
            source_ref,
            consent_ref,
        )
        now = utc_now()
        config_json = canonical_json(config or {})
        normalized_artifact_path = (
            str(artifact_path) if artifact_path is not None else None
        )
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE voice_runtime_bindings
                SET status = 'retired',
                    updated_at = ?,
                    retired_at = COALESCE(retired_at, ?)
                WHERE status = 'active' AND id <> ?
                """,
                (now, now, binding_id),
            )
            connection.execute(
                """
                INSERT INTO voice_runtime_bindings(
                    id, provider, model_id, model_revision, endpoint_url,
                    voice_mode, voice_ref, voice_name, profile_id,
                    profile_version, artifact_path, artifact_sha256,
                    source_ref, consent_ref, config_json, status, created_by,
                    created_at, updated_at, retired_at
                ) VALUES (
                    ?, 'qwen3_tts', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    'active', ?, ?, ?, NULL
                )
                ON CONFLICT(id) DO UPDATE SET
                    endpoint_url = excluded.endpoint_url,
                    voice_ref = excluded.voice_ref,
                    voice_name = excluded.voice_name,
                    artifact_path = excluded.artifact_path,
                    artifact_sha256 = excluded.artifact_sha256,
                    config_json = excluded.config_json,
                    status = 'active',
                    updated_at = excluded.updated_at,
                    retired_at = NULL
                """,
                (
                    binding_id,
                    model_id,
                    model_revision,
                    endpoint_url,
                    voice_mode,
                    voice_ref,
                    voice_name,
                    profile_id,
                    profile_version,
                    normalized_artifact_path,
                    artifact_sha256,
                    source_ref,
                    consent_ref,
                    config_json,
                    created_by,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM voice_runtime_bindings WHERE id = ?",
                (binding_id,),
            ).fetchone()
        if row is None:
            raise RuntimeError("Qwen runtime binding was not persisted")
        return dict(row)

    def open_voice_session(
        self,
        *,
        session_id: str,
        runtime_binding_id: str,
        preset: str = "balanced",
        gemma_input_mode: str = "stable_text",
        transport: str = "local",
        runtime_session_ref: str | None = None,
        voice_session_id: str | None = None,
        status: str = "connecting",
    ) -> dict[str, Any]:
        """Create one provider-neutral voice transport session."""
        if gemma_input_mode not in {
            "stable_text",
            "audio_preview",
            "endpoint_audio",
        }:
            raise ValueError("Unsupported Gemma input mode")
        resolved_id = voice_session_id or new_id("voice-session")
        now = utc_now()
        with self.transaction() as connection:
            session = connection.execute(
                """
                SELECT status, deleted_at
                FROM sessions
                WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
            if (
                session is None
                or session["status"] != "active"
                or session["deleted_at"] is not None
            ):
                raise KeyError(session_id)
            binding = connection.execute(
                """
                SELECT id
                FROM voice_runtime_bindings
                WHERE id = ? AND status = 'active'
                """,
                (runtime_binding_id,),
            ).fetchone()
            if binding is None:
                raise ValueError("Voice runtime binding is not active")
            connection.execute(
                """
                INSERT INTO voice_sessions(
                    id, session_id, runtime_binding_id, transport, preset,
                    gemma_input_mode, authoritative_brain,
                    runtime_session_ref, status, generation_epoch,
                    capture_state, response_state, error, started_at,
                    updated_at, ended_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, 'deepseek', ?, ?, 0,
                    'idle', 'idle', NULL, ?, ?, NULL
                )
                """,
                (
                    resolved_id,
                    session_id,
                    runtime_binding_id,
                    transport,
                    preset,
                    gemma_input_mode,
                    runtime_session_ref,
                    status,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM voice_sessions WHERE id = ?",
                (resolved_id,),
            ).fetchone()
        if row is None:
            raise RuntimeError("Voice session was not persisted")
        return dict(row)

    def update_voice_session(
        self,
        voice_session_id: str,
        **changes: Any,
    ) -> dict[str, Any]:
        """Update mutable voice-session state using a narrow column allowlist."""
        allowed = {
            "runtime_session_ref",
            "status",
            "gemma_input_mode",
            "generation_epoch",
            "capture_state",
            "response_state",
            "error",
            "ended_at",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(
                "Unsupported voice session fields: " + ", ".join(sorted(unknown))
            )
        now = utc_now()
        if changes.get("status") in {"closed", "error"}:
            changes.setdefault("ended_at", now)
        assignments = [f"{column} = ?" for column in changes]
        values = list(changes.values())
        assignments.append("updated_at = ?")
        values.extend((now, voice_session_id))
        with self.transaction() as connection:
            updated = connection.execute(
                f"""
                UPDATE voice_sessions
                SET {", ".join(assignments)}
                WHERE id = ?
                """,
                values,
            ).rowcount
            if not updated:
                raise KeyError(voice_session_id)
            row = connection.execute(
                "SELECT * FROM voice_sessions WHERE id = ?",
                (voice_session_id,),
            ).fetchone()
        if row is None:
            raise KeyError(voice_session_id)
        return dict(row)

    def close_voice_session(
        self,
        voice_session_id: str,
        *,
        error: str | None = None,
    ) -> dict[str, Any]:
        return self.update_voice_session(
            voice_session_id,
            status="error" if error else "closed",
            capture_state="idle",
            response_state="idle",
            error=error,
        )

    def open_voice_call(
        self,
        *,
        voice_session_id: str,
        request_fingerprint: str,
        epoch: int,
        session_id: str | None = None,
        voice_call_id: str | None = None,
        user_turn_id: str | None = None,
        assistant_turn_id: str | None = None,
        status: str = "queued",
        phase: str = "received",
        delivery_plan: dict[str, Any] | None = None,
        response_shape: dict[str, Any] | None = None,
        prosody: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Open an idempotent, epoch-scoped voice call."""
        resolved_id = voice_call_id or new_id("voice-call")
        now = utc_now()
        with self.transaction() as connection:
            voice_session = connection.execute(
                """
                SELECT session_id, status
                FROM voice_sessions
                WHERE id = ?
                """,
                (voice_session_id,),
            ).fetchone()
            if voice_session is None:
                raise KeyError(voice_session_id)
            if voice_session["status"] not in {"connecting", "active"}:
                raise ValueError("Voice session is not live")
            resolved_session_id = str(voice_session["session_id"])
            if session_id is not None and session_id != resolved_session_id:
                raise ValueError("Voice call does not belong to the Maya session")
            existing = connection.execute(
                """
                SELECT *
                FROM voice_calls
                WHERE voice_session_id = ? AND request_fingerprint = ?
                """,
                (voice_session_id, request_fingerprint),
            ).fetchone()
            if existing is not None:
                return dict(existing)
            connection.execute(
                """
                INSERT INTO voice_calls(
                    id, voice_session_id, session_id, request_fingerprint,
                    user_turn_id, assistant_turn_id, epoch, status, phase,
                    delivery_plan_json, response_shape_json, prosody_json,
                    metrics_json, superseded_by_call_id, superseded_at,
                    first_token_at, first_audio_at, error, created_at,
                    updated_at, completed_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL,
                    NULL, NULL, NULL, ?, ?, NULL
                )
                """,
                (
                    resolved_id,
                    voice_session_id,
                    resolved_session_id,
                    request_fingerprint,
                    user_turn_id,
                    assistant_turn_id,
                    int(epoch),
                    status,
                    phase,
                    (
                        canonical_json(delivery_plan)
                        if delivery_plan is not None
                        else None
                    ),
                    (
                        canonical_json(response_shape)
                        if response_shape is not None
                        else None
                    ),
                    canonical_json(prosody or {}),
                    canonical_json(metrics or {}),
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                UPDATE voice_sessions
                SET generation_epoch = MAX(generation_epoch, ?),
                    response_state = 'responding',
                    updated_at = ?
                WHERE id = ?
                """,
                (int(epoch), now, voice_session_id),
            )
            row = connection.execute(
                "SELECT * FROM voice_calls WHERE id = ?",
                (resolved_id,),
            ).fetchone()
        if row is None:
            raise RuntimeError("Voice call was not persisted")
        return dict(row)

    def link_voice_generation_job(
        self,
        *,
        generation_job_id: str,
        voice_session_id: str,
        voice_call_id: str,
    ) -> dict[str, Any]:
        """Attach an existing TextGenerationService job to local voice state."""
        with self.transaction() as connection:
            call = connection.execute(
                """
                SELECT session_id, voice_session_id
                FROM voice_calls
                WHERE id = ?
                """,
                (voice_call_id,),
            ).fetchone()
            job = connection.execute(
                """
                SELECT session_id, user_turn_id
                FROM text_generation_jobs
                WHERE id = ?
                """,
                (generation_job_id,),
            ).fetchone()
            if call is None:
                raise KeyError(voice_call_id)
            if job is None:
                raise KeyError(generation_job_id)
            if (
                str(call["voice_session_id"]) != voice_session_id
                or str(call["session_id"]) != str(job["session_id"])
            ):
                raise ValueError("Voice call and generation job do not share a session")
            connection.execute(
                """
                UPDATE text_generation_jobs
                SET response_mode = 'spoken',
                    voice_session_id = ?,
                    voice_call_id = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (voice_session_id, voice_call_id, utc_now(), generation_job_id),
            )
            connection.execute(
                """
                UPDATE voice_calls
                SET user_turn_id = COALESCE(user_turn_id, ?),
                    updated_at = ?
                WHERE id = ?
                """,
                (job["user_turn_id"], utc_now(), voice_call_id),
            )
            row = connection.execute(
                "SELECT * FROM text_generation_jobs WHERE id = ?",
                (generation_job_id,),
            ).fetchone()
        if row is None:
            raise KeyError(generation_job_id)
        return dict(row)

    def update_voice_call(
        self,
        voice_call_id: str,
        **changes: Any,
    ) -> dict[str, Any]:
        """Update mutable call state and interrupt any undelivered stale audio."""
        for alias, column in (
            ("delivery_plan", "delivery_plan_json"),
            ("response_shape", "response_shape_json"),
            ("prosody", "prosody_json"),
            ("metrics", "metrics_json"),
        ):
            if alias not in changes:
                continue
            if column in changes:
                raise ValueError(f"Supply either {alias} or {column}, not both")
            changes[column] = changes.pop(alias)
        allowed = {
            "user_turn_id",
            "assistant_turn_id",
            "status",
            "phase",
            "delivery_plan_json",
            "response_shape_json",
            "prosody_json",
            "metrics_json",
            "superseded_by_call_id",
            "superseded_at",
            "first_token_at",
            "first_audio_at",
            "error",
            "completed_at",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(
                "Unsupported voice call fields: " + ", ".join(sorted(unknown))
            )
        for column in (
            "delivery_plan_json",
            "response_shape_json",
            "prosody_json",
            "metrics_json",
        ):
            value = changes.get(column)
            if isinstance(value, dict | list):
                changes[column] = canonical_json(value)
        now = utc_now()
        requested_status = changes.get("status")
        if requested_status in {"complete", "cancelled", "superseded", "error"}:
            changes.setdefault("completed_at", now)
        if requested_status == "superseded":
            changes.setdefault("superseded_at", now)
        assignments = [f"{column} = ?" for column in changes]
        values = list(changes.values())
        assignments.append("updated_at = ?")
        values.extend((now, voice_call_id))
        with self.transaction() as connection:
            updated = connection.execute(
                f"""
                UPDATE voice_calls
                SET {", ".join(assignments)}
                WHERE id = ?
                """,
                values,
            ).rowcount
            if not updated:
                raise KeyError(voice_call_id)
            row = connection.execute(
                "SELECT * FROM voice_calls WHERE id = ?",
                (voice_call_id,),
            ).fetchone()
            if row is None:
                raise KeyError(voice_call_id)
            if requested_status in {"cancelled", "superseded", "error"}:
                connection.execute(
                    """
                    UPDATE voice_audio_spans
                    SET delivery_state = CASE
                            WHEN played_samples > 0 THEN 'interrupted'
                            ELSE 'dropped'
                        END,
                        updated_at = ?
                    WHERE voice_call_id = ?
                      AND delivery_state IN ('pending', 'playing')
                    """,
                    (now, voice_call_id),
                )
                if row["assistant_turn_id"]:
                    connection.execute(
                        """
                        UPDATE transcript_turns
                        SET delivery_state = 'interrupted',
                            heard_through = COALESCE(heard_through, 0)
                        WHERE id = ? AND delivery_state = 'pending'
                        """,
                        (row["assistant_turn_id"],),
                    )
            elif requested_status == "complete" and row["assistant_turn_id"]:
                incomplete_span = connection.execute(
                    """
                    SELECT 1
                    FROM voice_audio_spans
                    WHERE voice_call_id = ?
                      AND delivery_state <> 'complete'
                    LIMIT 1
                    """,
                    (voice_call_id,),
                ).fetchone()
                if incomplete_span is None:
                    final_text_end = connection.execute(
                        """
                        SELECT MAX(text_end)
                        FROM voice_audio_spans
                        WHERE voice_call_id = ?
                        """,
                        (voice_call_id,),
                    ).fetchone()[0]
                    connection.execute(
                        """
                        UPDATE transcript_turns
                        SET delivery_state = 'complete',
                            heard_through = MAX(
                                COALESCE(heard_through, 0),
                                COALESCE(?, heard_through, 0)
                            )
                        WHERE id = ? AND delivery_state = 'pending'
                        """,
                        (final_text_end, row["assistant_turn_id"]),
                    )
            if requested_status in {
                "complete",
                "cancelled",
                "superseded",
                "error",
            }:
                remaining = connection.execute(
                    """
                    SELECT 1
                    FROM voice_calls
                    WHERE voice_session_id = ?
                      AND id <> ?
                      AND status IN (
                          'queued', 'running', 'synthesizing', 'playing'
                      )
                    LIMIT 1
                    """,
                    (row["voice_session_id"], voice_call_id),
                ).fetchone()
                if remaining is None:
                    connection.execute(
                        """
                        UPDATE voice_sessions
                        SET response_state = 'idle', updated_at = ?
                        WHERE id = ?
                        """,
                        (now, row["voice_session_id"]),
                    )
        return dict(row)

    def record_voice_event(
        self,
        *,
        voice_session_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
        voice_call_id: str | None = None,
        epoch: int | None = None,
        fragment_id: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_id = event_id or new_id("voice-event")
        with self.transaction() as connection:
            if voice_call_id is not None:
                call = connection.execute(
                    "SELECT voice_session_id FROM voice_calls WHERE id = ?",
                    (voice_call_id,),
                ).fetchone()
                if call is None:
                    raise KeyError(voice_call_id)
                if str(call["voice_session_id"]) != voice_session_id:
                    raise ValueError("Voice event call/session mismatch")
            connection.execute(
                """
                INSERT INTO voice_events(
                    id, voice_session_id, voice_call_id, event_type,
                    epoch, fragment_id, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_id,
                    voice_session_id,
                    voice_call_id,
                    event_type,
                    epoch,
                    fragment_id,
                    canonical_json(payload or {}),
                    utc_now(),
                ),
            )
            row = connection.execute(
                "SELECT * FROM voice_events WHERE id = ?",
                (resolved_id,),
            ).fetchone()
        if row is None:
            raise RuntimeError("Voice event was not persisted")
        return dict(row)

    def upsert_voice_audio_span(
        self,
        *,
        voice_call_id: str,
        epoch: int,
        fragment_id: str,
        sequence_no: int,
        text: str,
        text_start: int,
        text_end: int,
        sample_rate_hz: int,
        sample_start: int = 0,
        sample_end: int | None = None,
        assistant_turn_id: str | None = None,
        delivery_state: str = "pending",
        span_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist delivery metadata only; raw waveform bytes remain ephemeral."""
        resolved_id = span_id or stable_id(
            "voice-audio-span",
            voice_call_id,
            str(epoch),
            fragment_id,
        )
        now = utc_now()
        with self.transaction() as connection:
            call = connection.execute(
                """
                SELECT epoch, assistant_turn_id, status
                FROM voice_calls
                WHERE id = ?
                """,
                (voice_call_id,),
            ).fetchone()
            if call is None:
                raise KeyError(voice_call_id)
            if int(call["epoch"]) != int(epoch):
                raise ValueError("Audio span epoch does not match its voice call")
            if call["status"] in {"cancelled", "superseded", "error"}:
                delivery_state = "dropped"
            resolved_turn_id = assistant_turn_id or call["assistant_turn_id"]
            connection.execute(
                """
                INSERT INTO voice_audio_spans(
                    id, voice_call_id, assistant_turn_id, epoch, fragment_id,
                    sequence_no, text, text_start, text_end, sample_start,
                    sample_end, sample_rate_hz, played_samples, delivery_state,
                    created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?
                )
                ON CONFLICT(voice_call_id, epoch, fragment_id) DO UPDATE SET
                    assistant_turn_id = COALESCE(
                        excluded.assistant_turn_id,
                        voice_audio_spans.assistant_turn_id
                    ),
                    sequence_no = excluded.sequence_no,
                    text = excluded.text,
                    text_start = excluded.text_start,
                    text_end = excluded.text_end,
                    sample_start = excluded.sample_start,
                    sample_end = excluded.sample_end,
                    sample_rate_hz = excluded.sample_rate_hz,
                    delivery_state = CASE
                        WHEN voice_audio_spans.delivery_state IN (
                            'complete', 'interrupted', 'dropped'
                        ) THEN voice_audio_spans.delivery_state
                        ELSE excluded.delivery_state
                    END,
                    updated_at = excluded.updated_at
                """,
                (
                    resolved_id,
                    voice_call_id,
                    resolved_turn_id,
                    int(epoch),
                    fragment_id,
                    int(sequence_no),
                    text,
                    int(text_start),
                    int(text_end),
                    int(sample_start),
                    int(sample_end) if sample_end is not None else None,
                    int(sample_rate_hz),
                    delivery_state,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                """
                SELECT *
                FROM voice_audio_spans
                WHERE voice_call_id = ? AND epoch = ? AND fragment_id = ?
                """,
                (voice_call_id, int(epoch), fragment_id),
            ).fetchone()
        if row is None:
            raise RuntimeError("Voice audio span was not persisted")
        return dict(row)

    def acknowledge_voice_audio_span(
        self,
        *,
        voice_call_id: str,
        epoch: int,
        fragment_id: str,
        played_samples: int,
        complete: bool = False,
    ) -> dict[str, Any]:
        """Apply a monotonic playback acknowledgement to one epoch fragment."""
        if played_samples < 0:
            raise ValueError("played_samples must be non-negative")
        now = utc_now()
        with self.transaction() as connection:
            row = connection.execute(
                """
                SELECT span.*, call.status AS call_status,
                       call.epoch AS call_epoch
                FROM voice_audio_spans AS span
                JOIN voice_calls AS call ON call.id = span.voice_call_id
                WHERE span.voice_call_id = ? AND span.fragment_id = ?
                """,
                (voice_call_id, fragment_id),
            ).fetchone()
            if row is None:
                raise KeyError(fragment_id)
            if int(row["epoch"]) != int(epoch) or int(row["call_epoch"]) != int(epoch):
                raise ValueError("Playback acknowledgement epoch mismatch")
            if row["call_status"] in {"cancelled", "superseded", "error"}:
                acknowledged = max(
                    int(row["played_samples"]),
                    int(played_samples),
                )
                terminal_state = (
                    "interrupted" if acknowledged > 0 else "dropped"
                )
                connection.execute(
                    """
                    UPDATE voice_audio_spans
                    SET played_samples = ?, delivery_state = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (acknowledged, terminal_state, now, row["id"]),
                )
                if row["assistant_turn_id"]:
                    sample_end = row["sample_end"]
                    total_samples = (
                        max(0, int(sample_end) - int(row["sample_start"]))
                        if sample_end is not None
                        else 0
                    )
                    heard_through = int(row["text_start"])
                    if total_samples > 0:
                        heard_through += round(
                            (
                                int(row["text_end"])
                                - int(row["text_start"])
                            )
                            * min(1.0, acknowledged / total_samples)
                        )
                    connection.execute(
                        """
                        UPDATE transcript_turns
                        SET delivery_state = 'interrupted',
                            heard_through = MAX(
                                COALESCE(heard_through, 0),
                                ?
                            )
                        WHERE id = ? AND delivery_state <> 'complete'
                        """,
                        (heard_through, row["assistant_turn_id"]),
                    )
                terminal = connection.execute(
                    "SELECT * FROM voice_audio_spans WHERE id = ?",
                    (row["id"],),
                ).fetchone()
                result = dict(terminal) if terminal is not None else dict(row)
                result["accepted"] = False
                return result

            acknowledged = max(int(row["played_samples"]), int(played_samples))
            sample_end = row["sample_end"]
            total_samples = (
                max(0, int(sample_end) - int(row["sample_start"]))
                if sample_end is not None
                else None
            )
            is_complete = bool(
                complete
                or (
                    total_samples is not None
                    and acknowledged >= total_samples
                )
            )
            connection.execute(
                """
                UPDATE voice_audio_spans
                SET played_samples = ?,
                    delivery_state = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    acknowledged,
                    "complete" if is_complete else "playing",
                    now,
                    row["id"],
                ),
            )

            assistant_turn_id = row["assistant_turn_id"]
            if assistant_turn_id:
                text_start = int(row["text_start"])
                text_end = int(row["text_end"])
                if is_complete:
                    heard_through = text_end
                elif total_samples:
                    fraction = min(1.0, acknowledged / total_samples)
                    heard_through = text_start + round(
                        (text_end - text_start) * fraction
                    )
                else:
                    heard_through = text_start
                remaining = connection.execute(
                    """
                    SELECT 1
                    FROM voice_audio_spans
                    WHERE voice_call_id = ?
                      AND assistant_turn_id = ?
                      AND delivery_state <> 'complete'
                    LIMIT 1
                    """,
                    (voice_call_id, assistant_turn_id),
                ).fetchone()
                connection.execute(
                    """
                    UPDATE transcript_turns
                    SET heard_through = MAX(
                            COALESCE(heard_through, 0),
                            ?
                        ),
                        delivery_state = CASE
                            WHEN ? THEN 'complete'
                            ELSE delivery_state
                        END
                    WHERE id = ?
                      AND delivery_state NOT IN ('interrupted', 'complete')
                    """,
                    (
                        heard_through,
                        int(
                            row["call_status"] == "complete"
                            and remaining is None
                            and is_complete
                        ),
                        assistant_turn_id,
                    ),
                )
            acknowledged_row = connection.execute(
                "SELECT * FROM voice_audio_spans WHERE id = ?",
                (row["id"],),
            ).fetchone()
        if acknowledged_row is None:
            raise KeyError(fragment_id)
        result = dict(acknowledged_row)
        result["accepted"] = True
        return result

    @staticmethod
    def _ensure_memory_reviews_support_unsure(
        connection: sqlite3.Connection,
    ) -> None:
        table_sql = connection.execute(
            """
            SELECT sql FROM sqlite_master
            WHERE type = 'table' AND name = 'memory_reviews'
            """
        ).fetchone()
        if table_sql is None or "'unsure'" in str(table_sql["sql"]):
            return
        connection.executescript(
            """
            ALTER TABLE memory_reviews RENAME TO memory_reviews_before_unsure;

            CREATE TABLE memory_reviews (
                id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL
                    REFERENCES memory_items(id) ON DELETE CASCADE,
                memory_version_id TEXT NOT NULL
                    REFERENCES memory_versions(id) ON DELETE CASCADE,
                background_run_id TEXT,
                review_state TEXT NOT NULL CHECK (
                    review_state IN (
                        'unreviewed', 'unsure', 'accepted',
                        'disputed', 'rejected'
                    )
                ),
                rationale TEXT NOT NULL,
                reviewed_by TEXT NOT NULL,
                reviewed_session_id TEXT REFERENCES sessions(id),
                source_ref TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            INSERT INTO memory_reviews(
                id, memory_id, memory_version_id, background_run_id,
                review_state, rationale, reviewed_by, reviewed_session_id,
                source_ref, created_at
            )
            SELECT
                id, memory_id, memory_version_id, background_run_id,
                review_state, rationale, reviewed_by, reviewed_session_id,
                source_ref, created_at
            FROM memory_reviews_before_unsure;

            DROP TABLE memory_reviews_before_unsure;

            CREATE INDEX idx_memory_reviews_memory_created
            ON memory_reviews(memory_id, created_at);

            CREATE INDEX idx_memory_reviews_version_created
            ON memory_reviews(memory_version_id, created_at);
            """
        )

    @staticmethod
    def _initialize_memory_graph(connection: sqlite3.Connection) -> None:
        now = utc_now()
        relation_types = [
            (
                "about",
                "About",
                "Organizational link from a memory to its subject or topic.",
                "directed",
                0,
            ),
            (
                "supports",
                "Supports",
                "The source supplies evidence for the target.",
                "directed",
                1,
            ),
            (
                "contradicts",
                "Contradicts",
                "The connected records express materially incompatible claims.",
                "symmetric",
                1,
            ),
            (
                "refines",
                "Refines",
                "The source narrows or corrects the target without wholly replacing it.",
                "directed",
                1,
            ),
            (
                "elaborates",
                "Elaborates",
                "The source adds detail or context to the target.",
                "directed",
                1,
            ),
            (
                "same_episode",
                "Same episode",
                "The connected records describe the same bounded episode.",
                "symmetric",
                1,
            ),
        ]
        connection.executemany(
            """
            INSERT OR IGNORE INTO memory_graph_relation_types(
                key, display_name, description, directionality,
                retrieval_eligible, lifecycle, created_by, source_ref, created_at
            ) VALUES (?, ?, ?, ?, ?, 'active', 'systems_engineer',
                      'runtime:graph-schema', ?)
            """,
            [(*relation_type, now) for relation_type in relation_types],
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_graph_nodes(
                id, node_kind, memory_id, lifecycle, sensitivity,
                current_version_id, created_at, updated_at, soft_deleted_at
            )
            SELECT
                'memory:' || item.id,
                'memory',
                item.id,
                item.lifecycle,
                item.sensitivity,
                CASE
                    WHEN item.current_version_id IS NULL THEN NULL
                    ELSE 'memory-node-version:' || item.current_version_id
                END,
                item.created_at,
                item.updated_at,
                item.soft_deleted_at
            FROM memory_items AS item
            """
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_graph_node_versions(
                id, node_id, memory_version_id, version_no, label, description,
                confidence, confidence_basis, occurred_at_start, occurred_at_end,
                time_precision, time_basis, created_by, created_at
            )
            SELECT
                'memory-node-version:' || version.id,
                'memory:' || version.memory_id,
                version.id,
                version.version_no,
                item.subject,
                '',
                version.confidence,
                version.confidence_basis,
                NULL,
                NULL,
                'unknown',
                'not_recorded',
                version.created_by,
                version.created_at
            FROM memory_versions AS version
            JOIN memory_items AS item ON item.id = version.memory_id
            """
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_graph_node_sources(node_version_id, source_ref)
            SELECT
                'memory-node-version:' || source.memory_version_id,
                source.source_ref
            FROM memory_sources AS source
            JOIN memory_versions AS version
              ON version.id = source.memory_version_id
            """
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_graph_node_consent(node_id, scope)
            SELECT 'memory:' || consent.memory_id, consent.scope
            FROM memory_consent AS consent
            JOIN memory_items AS item ON item.id = consent.memory_id
            """
        )
        connection.execute(
            """
            UPDATE memory_graph_nodes
            SET lifecycle = (
                    SELECT item.lifecycle
                    FROM memory_items AS item
                    WHERE item.id = memory_graph_nodes.memory_id
                ),
                sensitivity = (
                    SELECT item.sensitivity
                    FROM memory_items AS item
                    WHERE item.id = memory_graph_nodes.memory_id
                ),
                current_version_id = (
                    SELECT
                        CASE
                            WHEN item.current_version_id IS NULL THEN NULL
                            ELSE 'memory-node-version:' || item.current_version_id
                        END
                    FROM memory_items AS item
                    WHERE item.id = memory_graph_nodes.memory_id
                ),
                updated_at = (
                    SELECT item.updated_at
                    FROM memory_items AS item
                    WHERE item.id = memory_graph_nodes.memory_id
                ),
                soft_deleted_at = (
                    SELECT item.soft_deleted_at
                    FROM memory_items AS item
                    WHERE item.id = memory_graph_nodes.memory_id
                )
            WHERE node_kind = 'memory'
              AND EXISTS (
                  SELECT 1
                  FROM memory_items AS item
                  WHERE item.id = memory_graph_nodes.memory_id
              )
            """
        )

    def seed_identity(self, identity: dict[str, Any]) -> str:
        content_json = canonical_json(identity)
        content_hash = sha256_text(content_json)
        now = utc_now()
        snapshot_id = stable_id("identity", content_hash)
        with self.transaction() as connection:
            existing = connection.execute(
                "SELECT content_hash FROM identity_snapshots WHERE lifecycle = 'active'"
            ).fetchone()
            if existing:
                return str(existing["content_hash"])
            connection.execute(
                """
                INSERT INTO identity_snapshots(
                    id, version, content_json, content_hash, lifecycle, parent_hash,
                    rationale, created_at, activated_at
                ) VALUES (?, ?, ?, ?, 'active', NULL, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    identity["version"],
                    content_json,
                    content_hash,
                    identity.get("changeRationale", "Genesis seed"),
                    now,
                    now,
                ),
            )
            scopes = [
                "store",
                "retrieve",
                "external_prompt",
                "self_revision_evidence",
                "relational_behavior",
                "behavioral_dataset",
            ]
            connection.execute(
                """
                INSERT OR IGNORE INTO consent_grants(
                    id, principal, scopes_json, state, evidence, granted_at
                ) VALUES (?, 'user', ?, 'active', ?, ?)
                """,
                (
                    "consent_genesis_user",
                    json.dumps(scopes),
                    "Synthetic demo initialization; not evidence of consent from a real person.",
                    now,
                ),
            )
        return content_hash

    def scalar(self, query: str, parameters: tuple[Any, ...] = ()) -> Any:
        with self.connect() as connection:
            row = connection.execute(query, parameters).fetchone()
            return None if row is None else row[0]
