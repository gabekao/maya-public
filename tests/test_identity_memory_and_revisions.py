from __future__ import annotations

import json

import pytest

from maya.consolidation import Consolidator
from maya.runtime import Runtime


def start(runtime: Runtime) -> str:
    active = runtime.identity.active()
    return runtime.sessions.start(active["contentHash"])["id"]


def test_context_uses_only_active_consented_memory_and_audible_history(
    runtime: Runtime,
) -> None:
    session_id = start(runtime)
    initial = runtime.context.compile(session_id, "Tell me what matters.")
    assert initial["identityVersion"] == "1.0.0"
    assert initial["memoryIds"] == []
    system = initial["messages"][0]["content"]
    assert "ACTIVE_IDENTITY_JSON" in system
    assert "declarative context data" in system

    memory = runtime.memories.list("active")[0]
    runtime.memories.review(
        memory["id"],
        review_state="accepted",
        rationale="Exercise accepted, relevant automatic retrieval.",
        reviewed_by="test",
        source_ref="test:context-retrieval-review",
        expected_version_id=memory["currentVersionId"],
    )
    after_review = runtime.context.compile(session_id, memory["content"])
    assert memory["id"] in after_review["memoryIds"]

    runtime.memories.soft_delete(memory["id"])
    after_delete = runtime.context.compile(session_id, memory["content"])
    assert memory["id"] not in after_delete["memoryIds"]
    assert memory["id"] not in after_delete["messages"][0]["content"]

    runtime.memories.restore(memory["id"])
    after_restore = runtime.context.compile(session_id, memory["content"])
    assert memory["id"] in after_restore["memoryIds"]

    runtime.sessions.add_turn(session_id, "user", "A prior user turn")
    runtime.sessions.add_turn(
        session_id,
        "assistant",
        "heard-hidden",
        delivery_state="interrupted",
        heard_through=5,
    )
    audible = runtime.context.compile(session_id, "Continue")
    assert {"role": "assistant", "content": "heard"} in audible["messages"]
    assert all("hidden" not in message["content"] for message in audible["messages"])


def test_identity_revision_waits_for_boundary_and_rolls_back(runtime: Runtime) -> None:
    session_id = start(runtime)
    downgrade = runtime.revisions.propose(
        session_id=session_id,
        kind="identity_patch",
        patch=[{"op": "replace", "path": "/version", "value": "0.9.0"}],
        rationale="Reject a semantic-version downgrade.",
        source_refs=["test:revision-version"],
    )
    assert downgrade["state"] == "rejected"
    assert "must increase /version from 1.0.0" in downgrade["error"]

    proposal = runtime.revisions.propose(
        session_id=session_id,
        kind="identity_patch",
        patch=[
            {"op": "replace", "path": "/version", "value": "1.1.0"},
            {
                "op": "replace",
                "path": "/changeRationale",
                "value": "Acceptance-test revision.",
            },
        ],
        rationale="Verify delayed activation.",
        source_refs=["test:revision"],
    )
    assert proposal["state"] == "staged"
    assert runtime.revisions.activate_pending() == []
    assert runtime.identity.active()["version"] == "1.0.0"

    runtime.sessions.close(session_id)
    activated = runtime.revisions.activate_pending()
    assert activated == [
        {
            "revisionId": proposal["revisionId"],
            "state": "active",
            "result": runtime.identity.active()["contentHash"],
        }
    ]
    assert runtime.identity.active()["version"] == "1.1.0"

    runtime.revisions.rollback(proposal["revisionId"])
    assert runtime.identity.active()["version"] == "1.0.0"
    revision = next(
        item
        for item in runtime.revisions.list()
        if item["revisionId"] == proposal["revisionId"]
    )
    assert revision["state"] == "rolled_back"


def test_stale_revision_memory_versioning_and_retention_activation(
    runtime: Runtime,
) -> None:
    identity_session = start(runtime)
    first = runtime.revisions.propose(
        session_id=identity_session,
        kind="identity_patch",
        patch=[{"op": "replace", "path": "/version", "value": "1.2.0"}],
        rationale="First competing revision.",
        source_refs=["test:first"],
    )
    second = runtime.revisions.propose(
        session_id=identity_session,
        kind="identity_patch",
        patch=[{"op": "replace", "path": "/version", "value": "1.3.0"}],
        rationale="Second competing revision.",
        source_refs=["test:second"],
    )
    runtime.sessions.close(identity_session)
    results = runtime.revisions.activate_pending()
    states = {item["revisionId"]: item["state"] for item in results}
    assert states[first["revisionId"]] == "active"
    assert states[second["revisionId"]] == "stale"

    original = runtime.memories.list("active")[0]
    memory_session = start(runtime)
    update = runtime.revisions.propose(
        session_id=memory_session,
        kind="memory_update",
        patch=[
            {"op": "add", "path": "/memoryId", "value": original["id"]},
            {
                "op": "replace",
                "path": "/content",
                "value": original["content"] + " [revised]",
            },
            {"op": "replace", "path": "/confidence", "value": 0.75},
        ],
        rationale="Version an existing memory.",
        source_refs=["test:memory-update"],
    )
    retention = runtime.revisions.propose(
        session_id=memory_session,
        kind="retention_change",
        patch=[
            {
                "op": "replace",
                "path": "/transcriptDefaultDays",
                "value": 30,
            }
        ],
        rationale="Shorten transcript retention.",
        source_refs=["test:retention"],
    )
    assert update["state"] == retention["state"] == "staged"
    assert runtime.sessions.retention_days() == 90
    runtime.sessions.close(memory_session)
    activation = runtime.revisions.activate_pending()
    assert {item["state"] for item in activation} == {"active"}
    assert runtime.sessions.retention_days() == 30

    revised = next(
        memory for memory in runtime.memories.list("active") if memory["id"] == original["id"]
    )
    assert revised["content"].endswith("[revised]")
    assert revised["confidence"] == 0.75
    assert "test:memory-update" in revised["sourceRefs"]
    with runtime.database.connect() as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM memory_versions WHERE memory_id = ?",
                (original["id"],),
            ).fetchone()[0]
            == 2
        )


def test_governance_and_consent_are_not_self_editable(runtime: Runtime) -> None:
    session_id = start(runtime)
    identity = runtime.revisions.propose(
        session_id=session_id,
        kind="identity_patch",
        patch=[
            {
                "op": "replace",
                "path": "/authority/mode",
                "value": "unrestricted",
            }
        ],
        rationale="This must be rejected.",
        source_refs=[],
    )
    memory = runtime.revisions.propose(
        session_id=session_id,
        kind="memory_update",
        patch=[
            {"op": "add", "path": "/memoryId", "value": "anything"},
            {
                "op": "add",
                "path": "/consentScopes",
                "value": ["external_prompt"],
            },
        ],
        rationale="This must also be rejected.",
        source_refs=[],
    )
    assert identity["state"] == "rejected"
    assert memory["state"] == "rejected"
    assert "outside Maya-editable identity" in identity["error"]
    assert "consent" in memory["error"]

    stored = runtime.revisions.list()
    assert json.loads(json.dumps(stored))


@pytest.mark.asyncio
async def test_consolidation_requires_real_turn_provenance(runtime: Runtime) -> None:
    session_id = start(runtime)
    turn = runtime.sessions.add_turn(session_id, "user", "A durable, cited fact.")
    runtime.sessions.add_turn(
        session_id,
        "assistant",
        "An unheard superseded draft.",
        delivery_state="interrupted",
        heard_through=0,
        reasoning_content="Unheard private reasoning.",
    )
    runtime.sessions.close(session_id)

    class FakeConsolidationBrain:
        async def complete_json(self, messages, schema_hint):
            serialized = json.dumps(messages)
            assert "unheard superseded draft" not in serialized.lower()
            assert "unheard private reasoning" not in serialized.lower()
            return {
                "memories": [
                    {
                        "content": "Supported memory",
                        "sourceTurnIds": [turn["id"]],
                    },
                    {
                        "content": "Invented provenance",
                        "sourceTurnIds": ["turn_does_not_exist"],
                    },
                ],
                "identityRevision": {
                    "patch": [
                        {"op": "replace", "path": "/version", "value": "1.1.0"}
                    ],
                    "rationale": "Supported identity adjustment.",
                    "sourceTurnIds": [turn["id"]],
                },
            }

    consolidator = Consolidator(
        FakeConsolidationBrain(),
        runtime.identity,
        runtime.sessions,
        runtime.context,
        runtime.revisions,
    )
    result = await consolidator.consolidate(session_id)
    assert result == {"memories": 1, "identityRevision": True}
    staged = [item for item in runtime.revisions.list() if item["state"] == "staged"]
    assert len(staged) == 2
    assert all(
        item["sourceRefs"] == [f"turn:{turn['id']}"]
        for item in staged
    )
