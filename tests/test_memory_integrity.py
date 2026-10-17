from __future__ import annotations

import json
import re

import pytest

from maya.consolidation import Consolidator
from maya.memory import StaleMemoryReviewError, memory_contents_are_duplicate
from maya.runtime import Runtime


def _start(runtime: Runtime) -> str:
    active = runtime.identity.active()
    return runtime.sessions.start(active["contentHash"])["id"]


def test_review_is_bound_to_the_current_memory_version(runtime: Runtime) -> None:
    memory = runtime.memories.list("active")[0]
    original_version_id = memory["currentVersionId"]
    assert memory["reviewedVersionId"] is None

    review = runtime.memories.review(
        memory["id"],
        review_state="accepted",
        rationale="The cited source supports using this as self-context.",
        reviewed_by="maya",
        source_ref="test:version-review",
        expected_version_id=original_version_id,
    )
    assert review["reviewedVersionId"] == original_version_id
    reviewed = next(
        item for item in runtime.memories.list("active") if item["id"] == memory["id"]
    )
    assert reviewed["reviewState"] == "accepted"
    assert reviewed["reviewedVersionId"] == original_version_id

    runtime.memories.update(
        memory["id"],
        changes={"content": memory["content"] + " Updated for the version test."},
        source_refs=["test:version-update"],
    )
    updated = next(
        item for item in runtime.memories.list("active") if item["id"] == memory["id"]
    )
    assert updated["currentVersionId"] != original_version_id
    assert updated["reviewState"] == "unreviewed"
    assert updated["reviewedVersionId"] is None

    with pytest.raises(StaleMemoryReviewError, match="Stale memory review"):
        runtime.memories.review(
            memory["id"],
            review_state="accepted",
            rationale="This write intentionally targets the superseded version.",
            reviewed_by="maya",
            source_ref="test:stale-review",
            expected_version_id=original_version_id,
        )


def test_memory_can_evolve_after_rollback_reactivates_an_older_version(
    runtime: Runtime,
) -> None:
    memory_id = runtime.memories.create(
        kind="fact",
        subject="user",
        content="The synthetic catalog is stored in the blue wing.",
        importance="normal",
        confidence=1.0,
        confidence_basis="direct statement",
        source_refs=["test:rollback-version-one"],
    )
    original = next(
        item for item in runtime.memories.list("active") if item["id"] == memory_id
    )
    runtime.memories.update(
        memory_id,
        changes={"content": "The synthetic catalog is stored near shelf B in the blue wing."},
        source_refs=["test:rollback-version-two"],
    )

    runtime.meditation._reactivate_memory(original)
    updated_memory_id = runtime.memories.update(
        memory_id,
        changes={"content": "The synthetic catalog is stored in the center of the blue wing."},
        source_refs=["test:rollback-version-three"],
    )

    with runtime.database.connect() as connection:
        versions = connection.execute(
            """
            SELECT id, version_no
            FROM memory_versions
            WHERE memory_id = ?
            ORDER BY version_no
            """,
            (memory_id,),
        ).fetchall()
    assert [int(row["version_no"]) for row in versions] == [1, 2, 3]
    assert updated_memory_id == memory_id
    assert (
        next(
            item
            for item in runtime.memories.list("active")
            if item["id"] == memory_id
        )["currentVersionId"]
        == str(versions[-1]["id"])
    )


def test_database_migrates_existing_memory_reviews_to_unsure(
    runtime: Runtime,
) -> None:
    memory_id = runtime.memories.create(
        kind="reflective",
        subject="maya",
        content="A provisional memory for review-state migration.",
        importance="normal",
        confidence=0.5,
        confidence_basis="migration test",
        source_refs=["test:migration"],
    )
    memory = next(
        item for item in runtime.memories.list("active") if item["id"] == memory_id
    )
    runtime.memories.review(
        memory_id,
        review_state="accepted",
        rationale="Seed the pre-migration review table.",
        reviewed_by="test",
        source_ref="test:migration",
        expected_version_id=memory["currentVersionId"],
    )
    with runtime.database.connect() as connection:
        connection.executescript(
            """
            ALTER TABLE memory_reviews RENAME TO memory_reviews_with_unsure;

            CREATE TABLE memory_reviews (
                id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL
                    REFERENCES memory_items(id) ON DELETE CASCADE,
                memory_version_id TEXT NOT NULL
                    REFERENCES memory_versions(id) ON DELETE CASCADE,
                background_run_id TEXT,
                review_state TEXT NOT NULL CHECK (
                    review_state IN (
                        'unreviewed', 'accepted', 'disputed', 'rejected'
                    )
                ),
                rationale TEXT NOT NULL,
                reviewed_by TEXT NOT NULL,
                reviewed_session_id TEXT REFERENCES sessions(id),
                source_ref TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            INSERT INTO memory_reviews
            SELECT * FROM memory_reviews_with_unsure;

            DROP TABLE memory_reviews_with_unsure;

            CREATE INDEX idx_memory_reviews_memory_created
            ON memory_reviews(memory_id, created_at);

            CREATE INDEX idx_memory_reviews_version_created
            ON memory_reviews(memory_version_id, created_at);
            """
        )

    runtime.database.initialize()
    result = runtime.memories.review(
        memory_id,
        review_state="unsure",
        rationale="The evidence is not sufficient yet.",
        reviewed_by="test",
        source_ref="test:migration",
        expected_version_id=memory["currentVersionId"],
    )

    assert result["reviewState"] == "unsure"
    assert next(
        item for item in runtime.memories.list("active") if item["id"] == memory_id
    )["reviewState"] == "unsure"
    assert runtime.database.scalar(
        "SELECT value FROM app_meta WHERE key = 'schema_version'"
    ) == "14"


def test_duplicate_comparison_is_normalized_but_conservative() -> None:
    assert memory_contents_are_duplicate(
        "The synthetic catalog supports careful, reversible changes.",
        "  the synthetic CATALOG supports careful reversible changes! ",
    )
    assert memory_contents_are_duplicate(
        (
            "The synthetic catalog retains shelf location, edition, "
            "page count, and binding state across every inventory revision."
        ),
        (
            "The synthetic catalog retains shelf location, edition, "
            "page count, and binding status across every inventory revision."
        ),
    )
    assert not memory_contents_are_duplicate(
        "The synthetic catalog indexes blue covers.",
        "The synthetic catalog indexes red covers.",
    )


def test_pending_memory_deduplication_is_global(runtime: Runtime) -> None:
    first_session = _start(runtime)
    second_session = _start(runtime)
    content = (
        "The synthetic catalog deduplicates pending book entries across "
        "concurrent inventory imports."
    )
    first = runtime.revisions.propose(
        session_id=first_session,
        kind="memory_create",
        patch=[{"op": "add", "path": "/content", "value": content}],
        rationale="First pending proposal.",
        source_refs=["test:global-dedup"],
    )
    duplicate = runtime.revisions.propose(
        session_id=second_session,
        kind="memory_create",
        patch=[{"op": "add", "path": "/content", "value": content}],
        rationale="Duplicate pending proposal.",
        source_refs=["test:global-dedup"],
    )

    assert first["state"] == "staged"
    assert duplicate["state"] == "rejected"
    assert "Duplicate memory proposal" in str(duplicate["error"])


@pytest.mark.asyncio
async def test_consolidation_deduplicates_and_caps_the_session(runtime: Runtime) -> None:
    session_id = _start(runtime)
    source_turn = runtime.sessions.add_turn(
        session_id,
        "user",
        "Several distinct durable preferences, each supported by this turn.",
    )
    runtime.revisions.propose(
        session_id=session_id,
        kind="memory_create",
        patch=[
            {
                "op": "add",
                "path": "/content",
                "value": "Already staged preference.",
            }
        ],
        rationale="Interactive staging before consolidation.",
        source_refs=[f"turn:{source_turn['id']}"],
    )
    runtime.sessions.close(session_id)
    advertised_limits: list[int] = []

    class OverproducingBrain:
        async def complete_json(self, messages, schema_hint):
            prompt = json.dumps(messages).casefold()
            assert "already staged preference." in prompt
            match = re.search(r"return at most (\d+) memory proposals", prompt)
            assert match is not None
            advertised_limits.append(int(match.group(1)))
            contents = [
                " already-STAGED preference! ",
                "Durable preference alpha.",
                "Durable preference bravo.",
                "Durable preference charlie.",
                "Durable preference delta.",
                "Durable preference echo.",
                "Durable preference foxtrot.",
                "Durable preference golf.",
            ]
            return {
                "memories": [
                    {
                        "content": content,
                        "sourceTurnIds": [source_turn["id"]],
                    }
                    for content in contents
                ],
                "identityRevision": {},
            }

    consolidator = Consolidator(
        OverproducingBrain(),
        runtime.identity,
        runtime.sessions,
        runtime.context,
        runtime.revisions,
    )
    first = await consolidator.consolidate(session_id)
    second = await consolidator.consolidate(session_id)

    expected_first = min(advertised_limits[0], 7)
    assert first == {
        "memories": expected_first,
        "identityRevision": False,
    }
    assert second == {"memories": 0, "identityRevision": False}
    assert advertised_limits[1] == advertised_limits[0] - expected_first
    with runtime.database.connect() as connection:
        staged_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM revisions
            WHERE created_session_id = ?
              AND kind = 'memory_create'
              AND state = 'staged'
            """,
            (session_id,),
        ).fetchone()[0]
    assert staged_count == 1 + expected_first
