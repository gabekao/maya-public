from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from maya.db import Database
from maya.runtime import Runtime
from maya.util import sha256_bytes

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_all_checked_in_schemas_and_instances_validate() -> None:
    schema_paths = [
        *sorted((ROOT / "schemas").glob("*.schema.json")),
        *sorted((ROOT / "protocol").glob("*.schema.json")),
    ]
    assert schema_paths
    for schema_path in schema_paths:
        Draft202012Validator.check_schema(load_json(schema_path))

    instances = [
        (
            ROOT / "data" / "identity.genesis.json",
            ROOT / "schemas" / "identity.schema.json",
        ),
        (
            ROOT / "data" / "voice-profile.json",
            ROOT / "schemas" / "voice-profile.schema.json",
        ),
    ]
    for instance_path, schema_path in instances:
        Draft202012Validator(load_json(schema_path)).validate(load_json(instance_path))


def test_legacy_import_is_lossless_and_idempotent(runtime: Runtime) -> None:
    source_path = ROOT / "tests" / "fixtures" / "synthetic-memories.json"
    source = load_json(source_path)["memoryLogs"]

    assert runtime.legacy_import == {
        "sourceId": runtime.legacy_import["sourceId"],
        "sourceSha256": sha256_bytes(source_path.read_bytes()),
        "records": 9,
        "inserted": 9,
    }
    imported = runtime.memories.list("active")
    assert len(imported) == 9
    assert sorted(
        (memory["legacy"] for memory in imported),
        key=lambda item: json.dumps(item, sort_keys=True),
    ) == sorted(source, key=lambda item: json.dumps(item, sort_keys=True))

    second = runtime.memories.import_legacy(source_path)
    assert second["inserted"] == 0
    assert second["sourceSha256"] == runtime.legacy_import["sourceSha256"]
    assert len(runtime.memories.list("active")) == 9

    with runtime.database.connect() as connection:
        raw_content = connection.execute(
            """
            SELECT raw_content
            FROM historical_sources
            WHERE id = ?
            """,
            (runtime.legacy_import["sourceId"],),
        ).fetchone()[0]
    assert raw_content.encode("utf-8") == source_path.read_bytes()


def test_memory_purge_requires_soft_delete(runtime: Runtime) -> None:
    memory = runtime.memories.list("active")[0]
    with pytest.raises(KeyError):
        runtime.memories.purge(memory["id"])

    runtime.memories.soft_delete(memory["id"], actor="test")
    runtime.memories.purge(memory["id"], actor="test")

    assert all(item["id"] != memory["id"] for item in runtime.memories.list())

    another = runtime.memories.list("active")[0]
    runtime.memories.soft_delete(another["id"], actor="test")
    assert runtime.memories.purge_all_soft_deleted(actor="test") == 1
    assert all(item["id"] != another["id"] for item in runtime.memories.list())


def test_voice_lab_schema_migrates_existing_candidate_table(tmp_path: Path) -> None:
    database_path = tmp_path / "pre-voice-modes.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE voice_candidates (
                id TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                provider_generation_id TEXT NOT NULL UNIQUE,
                batch_id TEXT NOT NULL,
                parent_candidate_id TEXT REFERENCES voice_candidates(id),
                round_no INTEGER NOT NULL,
                profile_id TEXT NOT NULL,
                profile_version TEXT NOT NULL,
                description TEXT NOT NULL,
                audition_text TEXT NOT NULL,
                refinement_notes TEXT NOT NULL,
                media_type TEXT NOT NULL,
                audio_blob BLOB NOT NULL,
                audio_sha256 TEXT NOT NULL,
                rating INTEGER,
                notes TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO voice_candidates VALUES (
                'candidate-old', 'hume', 'generation-old', 'batch-old',
                NULL, 0, 'profile', '0.1.0', 'Original design',
                'A sufficiently descriptive legacy audition passage.',
                '', 'audio/mpeg', X'01', 'hash', NULL, '', 'shortlisted',
                '2026-08-03T00:00:00Z', '2026-08-03T00:00:00Z'
            )
            """
        )
        connection.commit()

    database = Database(database_path)
    database.initialize()

    with database.connect() as connection:
        columns = {
            str(row["name"])
            for row in connection.execute(
                "PRAGMA table_info(voice_candidates)"
            ).fetchall()
        }
        migrated = connection.execute(
            """
            SELECT generation_mode, design_source_candidate_id
            FROM voice_candidates
            WHERE id = 'candidate-old'
            """
        ).fetchone()
        usage_table = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name = 'provider_usage_events'
            """
        ).fetchone()
    assert {"generation_mode", "design_source_candidate_id"} <= columns
    assert migrated["generation_mode"] == "initial_design"
    assert migrated["design_source_candidate_id"] is None
    assert usage_table["name"] == "provider_usage_events"


def test_delivery_authorship_migration_preserves_historical_unknown(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "pre-delivery-authorship.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                identity_hash TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                deleted_at TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE transcript_turns (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                ordinal INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                delivery_state TEXT NOT NULL DEFAULT 'complete',
                heard_through INTEGER,
                delivery_plan_json TEXT,
                retention_mode TEXT NOT NULL DEFAULT 'fixed',
                expires_at TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(session_id, ordinal)
            )
            """
        )
        connection.execute(
            """
            INSERT INTO sessions(
                id, status, identity_hash, started_at
            ) VALUES (
                'session-old', 'closed', 'identity-old', '2026-08-01T00:00:00Z'
            )
            """
        )
        connection.execute(
            """
            INSERT INTO transcript_turns(
                id, session_id, ordinal, role, content, delivery_plan_json,
                created_at
            ) VALUES (
                'turn-old', 'session-old', 0, 'assistant', 'Historical speech.',
                '{"stance":"neutral"}', '2026-08-01T00:00:01Z'
            )
            """
        )
        connection.commit()

    database = Database(database_path)
    database.initialize()

    with database.connect() as connection:
        row = connection.execute(
            """
            SELECT delivery_plan_authored
            FROM transcript_turns
            WHERE id = 'turn-old'
            """
        ).fetchone()
    assert row["delivery_plan_authored"] is None
