from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from maya.api import create_app
from maya.db import SCHEMA_SQL, Database
from maya.generation import TextGenerationService
from maya.runtime import Runtime
from maya.util import new_id, sha256_text, utc_now


def _mark_turn_as_voice(
    runtime: Runtime,
    session_id: str,
    turn_id: str,
) -> None:
    voice_session_id = new_id("voice-session")
    now = utc_now()
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            INSERT INTO voice_sessions(
                id, session_id, runtime_binding_id, transport, preset,
                runtime_session_ref, status, generation_epoch, capture_state,
                response_state, error, started_at, updated_at, ended_at
            ) VALUES (
                ?, ?, NULL, 'local', 'balanced', NULL, 'active', 0,
                'idle', 'idle', NULL, ?, ?, NULL
            )
            """,
            (voice_session_id, session_id, now, now),
        )
    runtime.database.open_voice_call(
        voice_session_id=voice_session_id,
        request_fingerprint=new_id("fingerprint"),
        epoch=0,
        user_turn_id=turn_id,
        status="complete",
        phase="complete",
    )


def _new_voice_turn(runtime: Runtime) -> tuple[dict[str, Any], dict[str, Any]]:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "I think its probably Tuesday",
        trigger_kind="voice_input",
        transcript_source_kind="moonshine_fast",
    )
    _mark_turn_as_voice(runtime, session["id"], turn["id"])
    return session, turn


def test_voice_transcript_revisions_activate_and_preserve_provenance(
    runtime: Runtime,
) -> None:
    session, turn = _new_voice_turn(runtime)
    initial = runtime.sessions.active_transcript_revision(turn["id"])
    assert initial is not None
    assert initial["revisionNo"] == 1
    assert initial["source"] == "moonshine_fast"
    assert initial["lifecycle"] == "active"

    candidate = runtime.sessions.add_transcript_revision(
        turn["id"],
        "I think it's probably Tuesday.",
        source_kind="whisper_candidate",
        change_class="surface",
        confidence=0.97,
        provider="faster-whisper",
        model="large-v3-turbo",
        model_revision="pinned-test",
        metadata={"localFilesOnly": True},
    )
    assert candidate["parentRevisionId"] == initial["id"]
    assert candidate["lifecycle"] == "candidate"

    activated = runtime.sessions.activate_transcript_revision(
        turn["id"],
        candidate["id"],
    )
    assert activated["lifecycle"] == "active"
    assert activated["provider"] == "faster-whisper"
    assert activated["confidence"] == pytest.approx(0.97)

    with runtime.database.connect() as connection:
        mirror = connection.execute(
            "SELECT content FROM transcript_turns WHERE id = ?",
            (turn["id"],),
        ).fetchone()
        old = connection.execute(
            "SELECT lifecycle FROM transcript_turn_revisions WHERE id = ?",
            (initial["id"],),
        ).fetchone()
    assert mirror["content"] == "I think it's probably Tuesday."
    assert old["lifecycle"] == "superseded"

    visible = runtime.sessions.turns(session["id"])[0]
    assert visible["transcription"] == {
        "state": "refined",
        "activeRevisionId": candidate["id"],
        "activeRevisionNo": 2,
        "source": "whisper_candidate",
        "changed": True,
        "editable": True,
    }


def test_gemma_e4_is_a_refined_editable_transcript_source(
    runtime: Runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "There is a deliberate pause before this phrase.",
        trigger_kind="voice_input",
        transcript_source_kind="gemma_e4",
    )
    assert turn["transcription"] == {
        "state": "refined",
        "activeRevisionId": turn["transcription"]["activeRevisionId"],
        "activeRevisionNo": 1,
        "source": "gemma_e4",
        "changed": False,
        "editable": True,
    }

    _mark_turn_as_voice(runtime, session["id"], turn["id"])
    stored = runtime.sessions.active_transcript_revision(turn["id"])
    assert stored is not None
    assert stored["source"] == "gemma_e4"
    visible = runtime.sessions.turns(session["id"])[0]["transcription"]
    assert visible["state"] == "refined"
    assert visible["source"] == "gemma_e4"
    assert visible["editable"] is True

    candidate = runtime.sessions.add_transcript_revision(
        turn["id"],
        "There is a longer deliberate pause before this phrase.",
        source_kind="gemma_e4",
        change_class="material",
        provider="google",
        model="google/gemma-3n-E4B-it",
    )
    assert candidate["source"] == "gemma_e4"
    assert candidate["provider"] == "google"


def test_refinement_jobs_are_voice_scoped_and_store_no_audio(
    runtime: Runtime,
) -> None:
    session, turn = _new_voice_turn(runtime)
    job = runtime.sessions.create_refinement_job(
        session["id"],
        turn["id"],
        capture_id="capture-1",
    )
    assert job["status"] == "queued"

    running = runtime.sessions.update_refinement_job(
        job["id"],
        status="running",
        provider="faster-whisper",
        model="large-v3-turbo",
        metrics={"beamSize": 5},
    )
    assert running["started_at"] is not None

    other = runtime.sessions.start(runtime.identity.active()["contentHash"])
    with pytest.raises(KeyError):
        runtime.sessions.create_refinement_job(
            other["id"],
            turn["id"],
            capture_id="wrong-session",
        )

    for table in ("transcript_refinement_jobs", "generation_context_turns"):
        with runtime.database.connect() as connection:
            columns = connection.execute(
                f"PRAGMA table_info({table})"
            ).fetchall()
        assert all(str(column["type"]).upper() != "BLOB" for column in columns)
        assert not {
            str(column["name"])
            for column in columns
            if any(
                token in str(column["name"]).casefold()
                for token in ("pcm", "audio")
            )
        }


def test_spoken_generation_can_commit_gpu_whisper_as_the_initial_revision(
    runtime: Runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "The authoritative GPU transcript.",
        response_mode="spoken",
        transcript_source_kind="whisper_candidate",
        transcript_provenance={
            "provider": "faster-whisper",
            "model": "dropbox-dash/faster-whisper-large-v3-turbo",
            "modelRevision": "pinned-revision",
            "metadata": {
                "transcriptSource": "faster_whisper_gpu",
                "captureId": "capture-1",
                "timing": {
                    "endpointToFinalMs": 281,
                    "remoteInferenceMs": 210,
                },
            },
        },
    )

    revision = runtime.sessions.active_transcript_revision(job["userTurnId"])
    assert revision is not None
    assert revision["source"] == "whisper_candidate"
    assert revision["lifecycle"] == "active"
    assert revision["provider"] == "faster-whisper"
    assert revision["model"] == (
        "dropbox-dash/faster-whisper-large-v3-turbo"
    )
    assert revision["modelRevision"] == "pinned-revision"
    assert revision["metadata"]["transcriptSource"] == "faster_whisper_gpu"
    assert revision["metadata"]["timing"]["endpointToFinalMs"] == 281


def test_spoken_generation_can_commit_gemma_e4_as_the_initial_revision(
    runtime: Runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "A nuanced Gemma transcript.",
        response_mode="spoken",
        transcript_source_kind="gemma_e4",
        transcript_provenance={
            "provider": "local-gemma",
            "model": "google/gemma-3n-E4B-it",
            "modelRevision": "local-checkpoint",
            "metadata": {
                "transcriptSource": "gemma_e4",
                "acousticObservations": {
                    "tone": "reflective",
                    "pauses": ["brief pause before nuanced"],
                },
            },
        },
    )

    revision = runtime.sessions.active_transcript_revision(job["userTurnId"])
    assert revision is not None
    assert revision["source"] == "gemma_e4"
    assert revision["provider"] == "local-gemma"
    assert revision["model"] == "google/gemma-3n-E4B-it"
    assert revision["modelRevision"] == "local-checkpoint"
    assert revision["metadata"]["transcriptSource"] == "gemma_e4"
    assert "acousticObservations" not in revision["metadata"]


def test_transcript_edit_api_uses_optimistic_revision_ids(
    settings: Any,
) -> None:
    with TestClient(create_app(settings)) as client:
        started = client.post("/api/sessions", json={})
        assert started.status_code == 200
        session_id = started.json()["id"]
        runtime: Runtime = client.app.state.runtime
        turn = runtime.sessions.add_turn(
            session_id,
            "user",
            "No I said fifteen",
            trigger_kind="voice_input",
            transcript_source_kind="moonshine_fast",
        )
        _mark_turn_as_voice(runtime, session_id, turn["id"])
        base_revision_id = runtime.sessions.active_transcript_revision(
            turn["id"]
        )["id"]

        edited = client.patch(
            f"/api/sessions/{session_id}/turns/{turn['id']}/transcript",
            json={
                "content": "No, I said fifty.",
                "baseRevisionId": base_revision_id,
            },
        )
        assert edited.status_code == 200
        assert edited.json()["content"] == "No, I said fifty."
        assert edited.json()["transcription"]["state"] == "user_corrected"
        assert edited.json()["transcription"]["changed"] is True

        stale = client.patch(
            f"/api/sessions/{session_id}/turns/{turn['id']}/transcript",
            json={
                "content": "No, I said fifteen.",
                "baseRevisionId": base_revision_id,
            },
        )
        assert stale.status_code == 409


@pytest.mark.asyncio
async def test_spoken_generation_records_triggering_revision_and_preserves_heard_prefix(
    runtime: Runtime,
) -> None:
    class Cognition:
        seen_user_text: str | None = None

        async def route_turn(self, *, compiled, **_kwargs):
            self.seen_user_text = str(compiled["messages"][-1]["content"])
            return {
                "authorProvider": "test",
                "authorModel": "test-author",
                "answer": "A streamed answer.",
                "turnPlan": compiled["turnPlan"],
            }

    cognition = Cognition()
    runtime.cognition = cognition
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "A fast spoken transcript.",
        response_mode="spoken",
    )
    active_revision = runtime.sessions.active_transcript_revision(
        job["userTurnId"]
    )

    assert active_revision is not None
    assert job["causeRevisionId"] == active_revision["id"]
    later_revision = runtime.sessions.add_transcript_revision(
        job["userTurnId"],
        "A later refined transcript.",
        source_kind="whisper_candidate",
        change_class="material",
        confidence=0.99,
        activate=True,
    )
    assert later_revision["id"] != active_revision["id"]

    await service.run(job["id"])
    completed = service.get(job["id"])
    assistant = next(
        turn
        for turn in runtime.sessions.turns(session["id"])
        if turn["id"] == completed["assistantTurnId"]
    )
    assert assistant["triggeringRevisionId"] == active_revision["id"]
    assert cognition.seen_user_text == "A fast spoken transcript."
    with runtime.database.connect() as connection:
        snapshot = connection.execute(
            """
            SELECT revision_id, content_hash
            FROM generation_context_turns
            WHERE generation_job_id = ? AND turn_id = ?
            """,
            (job["id"], job["userTurnId"]),
        ).fetchone()
    assert snapshot["revision_id"] == active_revision["id"]
    assert snapshot["content_hash"] == sha256_text("A fast spoken transcript.")

    runtime.sessions.update_delivery(
        assistant["id"],
        delivery_state="pending",
        heard_through=7,
    )
    service._finalize_streaming_turn(
        job["id"],
        assistant["id"],
        "A streamed answer with a later suffix.",
        delivery_parser=None,
        reasoning_text="",
        interrupted=True,
    )
    refreshed = next(
        turn
        for turn in runtime.sessions.turns(session["id"])
        if turn["id"] == assistant["id"]
    )
    assert refreshed["deliveryState"] == "interrupted"
    assert refreshed["heardThrough"] == 7


@pytest.mark.asyncio
async def test_generation_snapshot_excludes_unheard_gemma_placeholder(
    runtime: Runtime,
) -> None:
    class Cognition:
        async def route_turn(self, *, compiled, **_kwargs):
            return {
                "authorProvider": "deepseek",
                "authorModel": "deepseek-test",
                "answer": "The authoritative answer.",
                "turnPlan": compiled["turnPlan"],
            }

    runtime.cognition = Cognition()
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "A finalized user turn.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    placeholder = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "",
        delivery_state="pending",
        heard_through=0,
        author_provider="gemma_local",
        authority_role="non_authoritative_preamble",
        authorship_cycle_id=str(job["id"]),
        voice_segment_kind="bridge",
    )

    await service.run(str(job["id"]))

    with runtime.database.connect() as connection:
        snapshotted_ids = {
            str(row["turn_id"])
            for row in connection.execute(
                """
                SELECT turn_id
                FROM generation_context_turns
                WHERE generation_job_id = ?
                """,
                (job["id"],),
            ).fetchall()
            if row["turn_id"] is not None
        }
    assert str(job["userTurnId"]) in snapshotted_ids
    assert str(placeholder["id"]) not in snapshotted_ids


@pytest.mark.asyncio
async def test_generation_cancellation_wins_before_route_selection(
    runtime: Runtime,
    monkeypatch,
) -> None:
    class Cognition:
        called = False

        async def route_turn(self, **_kwargs):
            self.called = True
            raise AssertionError("A cancelled generation must not be routed")

    cognition = Cognition()
    runtime.cognition = cognition
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(session["id"], "Cancel during startup.")
    original_get = service.get
    first = True

    def racing_get(job_id: str) -> dict[str, Any]:
        nonlocal first
        result = original_get(job_id)
        if first:
            first = False
            with runtime.database.transaction() as connection:
                connection.execute(
                    """
                    UPDATE text_generation_jobs
                    SET status = 'cancel_requested', phase = 'cancelling'
                    WHERE id = ?
                    """,
                    (job_id,),
                )
        return result

    monkeypatch.setattr(service, "get", racing_get)
    await service.run(job["id"])

    assert original_get(job["id"])["status"] == "cancelled"
    assert cognition.called is False


def test_legacy_generation_jobs_migrate_to_multiple_kinds(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "pre-transcript-revisions.db"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                identity_hash TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT
            );
            CREATE TABLE transcript_turns (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL
                    REFERENCES sessions(id) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                delivery_state TEXT NOT NULL DEFAULT 'complete',
                heard_through INTEGER,
                retention_mode TEXT NOT NULL DEFAULT 'fixed',
                expires_at TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(session_id, ordinal)
            );
            CREATE TABLE text_generation_jobs (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL
                    REFERENCES sessions(id) ON DELETE CASCADE,
                user_turn_id TEXT NOT NULL UNIQUE
                    REFERENCES transcript_turns(id) ON DELETE CASCADE,
                assistant_turn_id TEXT
                    REFERENCES transcript_turns(id) ON DELETE SET NULL,
                status TEXT NOT NULL,
                phase TEXT NOT NULL DEFAULT 'queued',
                author_provider TEXT,
                author_model TEXT,
                turn_plan_json TEXT,
                partial_text TEXT NOT NULL DEFAULT '',
                reasoning_text TEXT NOT NULL DEFAULT '',
                finish_reason TEXT,
                error TEXT,
                attempt_no INTEGER NOT NULL DEFAULT 0,
                sentinel_extension TEXT NOT NULL DEFAULT 'sentinel-default',
                created_at TEXT NOT NULL,
                started_at TEXT,
                updated_at TEXT NOT NULL,
                completed_at TEXT
            );
            CREATE TABLE extension_audit (
                generation_job_id TEXT NOT NULL,
                sentinel_value TEXT NOT NULL
            );
            CREATE INDEX idx_generation_sentinel_extension
            ON text_generation_jobs(sentinel_extension);
            CREATE TRIGGER trg_generation_sentinel_extension
            AFTER UPDATE OF sentinel_extension ON text_generation_jobs
            BEGIN
                INSERT INTO extension_audit(
                    generation_job_id, sentinel_value
                ) VALUES (NEW.id, NEW.sentinel_extension);
            END;
            INSERT INTO sessions(
                id, status, identity_hash, started_at, ended_at
            ) VALUES (
                'session-old', 'active', 'identity-hash',
                '2026-08-01T00:00:00Z', NULL
            );
            INSERT INTO transcript_turns(
                id, session_id, ordinal, role, content, delivery_state,
                heard_through, retention_mode, expires_at, created_at
            ) VALUES (
                'turn-old', 'session-old', 0, 'user', 'Legacy words',
                'complete', NULL, 'fixed', NULL, '2026-08-01T00:00:01Z'
            );
            INSERT INTO text_generation_jobs(
                id, session_id, user_turn_id, assistant_turn_id, status,
                phase, partial_text, reasoning_text, attempt_no,
                sentinel_extension, created_at, updated_at
            ) VALUES (
                'generation-primary', 'session-old', 'turn-old', NULL,
                'complete', 'complete', 'Original response', '', 1,
                'preserve-me',
                '2026-08-01T00:00:02Z', '2026-08-01T00:00:03Z'
            );
            """
        )

    database = Database(database_path)
    database.initialize()
    database.initialize()

    with database.connect() as connection:
        revision = connection.execute(
            """
            SELECT * FROM transcript_turn_revisions
            WHERE turn_id = 'turn-old'
            """
        ).fetchone()
        primary = connection.execute(
            """
            SELECT generation_kind, partial_text, sentinel_extension
            FROM text_generation_jobs
            WHERE id = 'generation-primary'
            """
        ).fetchone()
        connection.execute(
            """
            INSERT INTO text_generation_jobs(
                id, session_id, user_turn_id, response_mode,
                generation_kind, cause_revision_id, status, phase,
                partial_text, reasoning_text, attempt_no,
                created_at, updated_at
            ) VALUES (
                'generation-repair', 'session-old', 'turn-old', 'spoken',
                'transcript_repair', ?, 'queued', 'queued', '', '', 0,
                '2026-08-01T00:00:04Z', '2026-08-01T00:00:04Z'
            )
            """,
            (revision["id"],),
        )
        connection.commit()
        preserved_objects = {
            str(row["name"])
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type IN ('index', 'trigger')
                  AND name IN (
                      'idx_generation_sentinel_extension',
                      'trg_generation_sentinel_extension'
                  )
                """
            ).fetchall()
        }
        connection.execute(
            """
            UPDATE text_generation_jobs
            SET sentinel_extension = 'trigger-still-live'
            WHERE id = 'generation-primary'
            """
        )
        audit = connection.execute(
            """
            SELECT sentinel_value
            FROM extension_audit
            WHERE generation_job_id = 'generation-primary'
            ORDER BY rowid DESC
            LIMIT 1
            """
        ).fetchone()
        job_count = connection.execute(
            """
            SELECT COUNT(*) FROM text_generation_jobs
            WHERE user_turn_id = 'turn-old'
            """
        ).fetchone()[0]
        foreign_key_issues = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

    assert revision["revision_no"] == 1
    assert revision["content"] == "Legacy words"
    assert revision["lifecycle"] == "active"
    assert primary["generation_kind"] == "primary"
    assert primary["partial_text"] == "Original response"
    assert primary["sentinel_extension"] == "preserve-me"
    assert preserved_objects == {
        "idx_generation_sentinel_extension",
        "trg_generation_sentinel_extension",
    }
    assert audit["sentinel_value"] == "trigger-still-live"
    assert job_count == 2
    assert foreign_key_issues == []


def test_gemma_e4_source_migration_preserves_provenance_and_foreign_keys(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "pre-gemma-e4-source.db"
    legacy_schema = SCHEMA_SQL.replace(
        "'gemma_e4', 'supervisor', 'user_edit'",
        "'supervisor', 'user_edit'",
        1,
    )
    assert legacy_schema != SCHEMA_SQL
    with sqlite3.connect(database_path) as connection:
        connection.executescript(legacy_schema)
        connection.executescript(
            """
            ALTER TABLE transcript_turn_revisions
            ADD COLUMN extension_note TEXT;

            CREATE TABLE transcript_revision_audit (
                revision_id TEXT NOT NULL
                    REFERENCES transcript_turn_revisions(id) ON DELETE CASCADE,
                source_kind TEXT NOT NULL
            );

            CREATE INDEX idx_transcript_revision_extension_note
            ON transcript_turn_revisions(extension_note);

            CREATE TRIGGER trg_transcript_revision_audit
            AFTER INSERT ON transcript_turn_revisions
            BEGIN
                INSERT INTO transcript_revision_audit(revision_id, source_kind)
                VALUES (NEW.id, NEW.source_kind);
            END;

            INSERT INTO sessions(
                id, status, identity_hash, conversation_brain, started_at
            ) VALUES (
                'session-provenance', 'active', 'identity-hash', 'deepseek',
                '2026-08-06T00:00:00Z'
            );

            INSERT INTO transcript_turns(
                id, session_id, ordinal, role, content, created_at
            ) VALUES (
                'turn-user', 'session-provenance', 0, 'user',
                'Historical Moonshine text', '2026-08-06T00:00:01Z'
            );

            INSERT INTO transcript_turn_revisions(
                id, turn_id, revision_no, content, source_kind, lifecycle,
                provider, model, change_class, metadata_json, extension_note,
                created_at, activated_at
            ) VALUES (
                'revision-moonshine', 'turn-user', 1,
                'Historical Moonshine text', 'moonshine_fast', 'active',
                'moonshine', 'moonshine-medium', 'initial',
                '{"historical":true}', 'preserve-extension',
                '2026-08-06T00:00:01Z', '2026-08-06T00:00:01Z'
            );

            INSERT INTO transcript_turn_revisions(
                id, turn_id, revision_no, content, source_kind, lifecycle,
                parent_revision_id, provider, model, change_class,
                metadata_json, created_at
            ) VALUES (
                'revision-whisper', 'turn-user', 2,
                'Historical Whisper text', 'whisper_candidate', 'candidate',
                'revision-moonshine', 'faster-whisper', 'large-v3-turbo',
                'lexical', '{"historical":true}', '2026-08-06T00:00:02Z'
            );

            INSERT INTO transcript_turns(
                id, session_id, ordinal, role, content, triggering_revision_id,
                created_at
            ) VALUES (
                'turn-assistant', 'session-provenance', 1, 'assistant',
                'Historical response', 'revision-moonshine',
                '2026-08-06T00:00:03Z'
            );

            INSERT INTO transcript_refinement_jobs(
                id, session_id, user_turn_id, fast_revision_id,
                whisper_revision_id, selected_revision_id, status, created_at
            ) VALUES (
                'refinement-historical', 'session-provenance', 'turn-user',
                'revision-moonshine', 'revision-whisper',
                'revision-moonshine', 'complete', '2026-08-06T00:00:04Z'
            );
            """
        )

    database = Database(database_path)
    database.initialize()
    database.initialize()

    with database.connect() as connection:
        historical = connection.execute(
            """
            SELECT id, source_kind, parent_revision_id, extension_note
            FROM transcript_turn_revisions
            ORDER BY revision_no
            """
        ).fetchall()
        assistant_trigger = connection.execute(
            """
            SELECT triggering_revision_id
            FROM transcript_turns
            WHERE id = 'turn-assistant'
            """
        ).fetchone()
        refinement = connection.execute(
            """
            SELECT fast_revision_id, whisper_revision_id, selected_revision_id
            FROM transcript_refinement_jobs
            WHERE id = 'refinement-historical'
            """
        ).fetchone()
        preserved_objects = {
            str(row["name"])
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE name IN (
                    'idx_transcript_revision_extension_note',
                    'trg_transcript_revision_audit'
                )
                """
            ).fetchall()
        }
        table_sql = str(
            connection.execute(
                """
                SELECT sql FROM sqlite_master
                WHERE type = 'table'
                  AND name = 'transcript_turn_revisions'
                """
            ).fetchone()["sql"]
        )
        schema_version = connection.execute(
            "SELECT value FROM app_meta WHERE key = 'schema_version'"
        ).fetchone()["value"]
        connection.execute(
            """
            INSERT INTO transcript_turn_revisions(
                id, turn_id, revision_no, content, source_kind, lifecycle,
                parent_revision_id, provider, model, change_class,
                metadata_json, created_at
            ) VALUES (
                'revision-gemma', 'turn-user', 3, 'Nuanced Gemma text',
                'gemma_e4', 'candidate', 'revision-moonshine',
                'local-gemma', 'google/gemma-3n-E4B-it', 'material',
                '{"acousticObservations":{"tone":"reflective"}}',
                '2026-08-06T00:00:05Z'
            )
            """
        )
        connection.commit()
        gemma_audit = connection.execute(
            """
            SELECT source_kind
            FROM transcript_revision_audit
            WHERE revision_id = 'revision-gemma'
            """
        ).fetchone()
        foreign_key_issues = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

    assert [row["source_kind"] for row in historical] == [
        "moonshine_fast",
        "whisper_candidate",
    ]
    assert historical[0]["extension_note"] == "preserve-extension"
    assert historical[1]["parent_revision_id"] == "revision-moonshine"
    assert assistant_trigger["triggering_revision_id"] == "revision-moonshine"
    assert tuple(refinement) == (
        "revision-moonshine",
        "revision-whisper",
        "revision-moonshine",
    )
    assert preserved_objects == {
        "idx_transcript_revision_extension_note",
        "trg_transcript_revision_audit",
    }
    assert "'gemma_e4'" in table_sql
    assert schema_version == "14"
    assert gemma_audit["source_kind"] == "gemma_e4"
    assert foreign_key_issues == []
