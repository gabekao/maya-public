from __future__ import annotations

import json
import sqlite3

import pytest

from maya.runtime import Runtime


def test_pending_playback_progress_does_not_enqueue_memory_intake(
    runtime: Runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "Tell me something.",
        transcript_source_kind="typed",
    )
    assistant_turn = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "A stable answer.",
        delivery_state="pending",
        heard_through=0,
        authority_role="authoritative_answer",
        triggering_revision_id=user_turn["transcription"]["activeRevisionId"],
    )

    runtime.sessions.update_delivery(
        assistant_turn["id"],
        delivery_state="pending",
        heard_through=7,
    )
    assert runtime.intake.reconcile_session(session["id"]) == []
    assert runtime.intake.list_jobs(session_id=session["id"]) == []

    runtime.sessions.update_delivery(
        assistant_turn["id"],
        delivery_state="complete",
        heard_through=len(assistant_turn["content"]),
    )
    boundaries = runtime.intake.list_boundaries(session_id=session["id"])

    assert runtime.intake.list_jobs(session_id=session["id"]) == []
    assert len(boundaries) == 1
    assert boundaries[0]["snapshot"]["assistantActs"][0]["content"] == (
        assistant_turn["content"]
    )


def test_interrupted_delivery_enqueues_only_the_final_audible_prefix(
    runtime: Runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "Start an answer.",
        transcript_source_kind="typed",
    )
    assistant_turn = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "A longer answer that was interrupted.",
        delivery_state="pending",
        heard_through=0,
        authority_role="authoritative_answer",
        triggering_revision_id=user_turn["transcription"]["activeRevisionId"],
    )

    runtime.sessions.update_delivery(
        assistant_turn["id"],
        delivery_state="pending",
        heard_through=3,
    )
    runtime.sessions.update_delivery(
        assistant_turn["id"],
        delivery_state="interrupted",
        heard_through=8,
    )
    boundaries = runtime.intake.list_boundaries(session_id=session["id"])

    assert runtime.intake.list_jobs(session_id=session["id"]) == []
    assert len(boundaries) == 1
    assert boundaries[0]["snapshot"]["assistantActs"][0]["content"] == (
        assistant_turn["content"][:8]
    )


def test_terminal_delivery_callbacks_seal_exactly_one_boundary(
    runtime: Runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "The synthetic librarian prefers stable catalog ordering.",
        transcript_source_kind="typed",
    )
    assistant_turn = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Understood.",
        delivery_state="pending",
        heard_through=0,
        authority_role="authoritative_answer",
        triggering_revision_id=user_turn["transcription"]["activeRevisionId"],
    )

    runtime.sessions.update_delivery(
        assistant_turn["id"],
        delivery_state="complete",
        heard_through=len(assistant_turn["content"]),
    )
    first = runtime.intake.list_boundaries(session_id=session["id"])
    runtime.sessions.update_delivery(
        assistant_turn["id"],
        delivery_state="complete",
        heard_through=len(assistant_turn["content"]),
    )
    runtime.sessions.update_delivery(
        assistant_turn["id"],
        delivery_state="pending",
        heard_through=0,
    )
    runtime.intake.reconcile_session(session["id"])
    second = runtime.intake.list_boundaries(session_id=session["id"])

    assert len(first) == 1
    assert [item["id"] for item in second] == [first[0]["id"]]
    assert second[0]["snapshotHash"] == first[0]["snapshotHash"]
    assert runtime.intake.list_jobs(session_id=session["id"]) == []


def test_size_checkpoint_groups_stable_boundaries_without_snapshot_churn(
    runtime: Runtime,
) -> None:
    runtime.settings.memory_intake_checkpoint_max_exchanges = 2
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    assistants: list[dict[str, object]] = []
    for index in range(2):
        user_turn = runtime.sessions.add_turn(
            session["id"],
            "user",
            f"Durable statement {index}.",
            transcript_source_kind="typed",
        )
        assistant = runtime.sessions.add_turn(
            session["id"],
            "assistant",
            f"Acknowledgement {index}.",
            delivery_state="pending",
            heard_through=0,
            authority_role="authoritative_answer",
            triggering_revision_id=user_turn["transcription"]["activeRevisionId"],
        )
        assistants.append(assistant)
        runtime.sessions.update_delivery(
            str(assistant["id"]),
            delivery_state="complete",
            heard_through=len(str(assistant["content"])),
        )

    jobs = runtime.intake.list_jobs(session_id=session["id"])
    boundaries = runtime.intake.list_boundaries(session_id=session["id"])

    assert len(jobs) == 1
    assert jobs[0]["inputSnapshot"]["checkpointVersion"] == 1
    assert jobs[0]["inputSnapshot"]["createBudget"] == 6
    assert len(jobs[0]["inputSnapshot"]["exchanges"]) == 2
    assert {item["status"] for item in boundaries} == {"checkpointed"}
    for assistant in assistants:
        runtime.sessions.update_delivery(
            str(assistant["id"]),
            delivery_state="complete",
            heard_through=len(str(assistant["content"])),
        )
    assert len(runtime.intake.list_jobs(session_id=session["id"])) == 1


def test_idle_checkpoint_is_idempotent_across_reinitialization(
    runtime: Runtime,
) -> None:
    runtime.settings.memory_intake_checkpoint_idle_seconds = 60
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "An idle checkpoint fact.",
        transcript_source_kind="typed",
    )
    runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Acknowledged.",
        authority_role="authoritative_answer",
        triggering_revision_id=user_turn["transcription"]["activeRevisionId"],
    )
    assert runtime.intake.list_jobs(session_id=session["id"]) == []
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            UPDATE transcript_turns
            SET created_at = '2000-01-01T00:00:00Z'
            WHERE session_id = ?
            """,
            (session["id"],),
        )

    first = runtime.intake.reconcile_session(session["id"])
    runtime.database.initialize()
    second = runtime.intake.reconcile_session(session["id"])

    assert len(first) == 1
    assert first[0]["inputSnapshot"]["trigger"] == "idle"
    assert second == []
    assert len(runtime.intake.list_jobs(session_id=session["id"])) == 1


def test_correction_releases_unaffected_unprocessed_checkpoint_boundaries(
    runtime: Runtime,
) -> None:
    runtime.settings.memory_intake_checkpoint_max_exchanges = 2
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    users: list[dict[str, object]] = []
    for index in range(2):
        user = runtime.sessions.add_turn(
            session["id"],
            "user",
            f"Original durable statement {index}.",
            transcript_source_kind="typed",
        )
        users.append(user)
        runtime.sessions.add_turn(
            session["id"],
            "assistant",
            f"Acknowledgement {index}.",
            authority_role="authoritative_answer",
            triggering_revision_id=user["transcription"]["activeRevisionId"],
        )
    original_job = runtime.intake.list_jobs(session_id=session["id"])[0]

    corrected = runtime.sessions.add_transcript_revision(
        str(users[0]["id"]),
        "Corrected durable statement 0.",
        source_kind="user_edit",
        change_class="material",
        activate=True,
    )
    after_correction = runtime.intake.list_boundaries(session_id=session["id"])

    assert runtime.intake.list_jobs(session_id=session["id"])[0]["status"] == "stale"
    assert sorted(item["status"] for item in after_correction) == [
        "sealed",
        "stale",
    ]
    runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Thanks for the correction.",
        authority_role="authoritative_answer",
        triggering_revision_id=corrected["id"],
    )
    jobs = runtime.intake.list_jobs(session_id=session["id"])

    assert len(jobs) == 2
    assert {item["status"] for item in jobs} == {"queued", "stale"}
    replacement = next(item for item in jobs if item["id"] != original_job["id"])
    assert {
        exchange["transcriptRevisionId"]
        for exchange in replacement["inputSnapshot"]["exchanges"]
    } == {
        corrected["id"],
        users[1]["transcription"]["activeRevisionId"],
    }


def test_checkpoint_create_budget_holds_excess_new_memories(
    runtime: Runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "I am listing several durable facts.",
        transcript_source_kind="typed",
    )
    runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Go ahead.",
        authority_role="authoritative_answer",
        triggering_revision_id=user_turn["transcription"]["activeRevisionId"],
    )
    boundary = runtime.intake.freeze_finalization(session["id"])
    job = runtime.intake.reconcile_session(
        session["id"],
        finalization_id=str(boundary["id"]),
    )[0]
    source_ref = job["inputSnapshot"]["exchanges"][0]["userEvidence"]["ref"]
    candidates = runtime.intake.persist_candidates(
        job["id"],
        [
            {
                "candidateType": "direct_fact",
                "subject": "user",
                "content": f"Checkpoint-only durable fact number {index}.",
                "confidence": 1.0,
                "confidenceBasis": "explicit_user_statement",
                "sourceRefs": [source_ref],
                "proposedAction": "create",
                "disposition": "apply",
                "rationale": "Create-budget regression.",
            }
            for index in range(7)
        ],
    )

    results = [
        runtime.intake.apply_candidate(str(candidate["id"]))
        for candidate in candidates
    ]

    assert [result["status"] for result in results[:6]] == ["applied"] * 6
    assert results[6]["status"] == "held"
    assert "creation budget reached" in str(results[6]["error"]).lower()


def test_worker_claims_only_versioned_hybrid_checkpoints(
    runtime: Runtime,
) -> None:
    runtime.sessions.set_intake_service(None)
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "A legacy snapshot must not be replayed.",
        transcript_source_kind="typed",
    )
    revision_id = str(user_turn["transcription"]["activeRevisionId"])
    assistant = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Acknowledged.",
        authority_role="authoritative_answer",
        triggering_revision_id=revision_id,
    )
    legacy = runtime.intake.enqueue_exchange(
        session_id=session["id"],
        user_turn_id=user_turn["id"],
        transcript_revision_id=revision_id,
        assistant_turn_ids=[assistant["id"]],
    )

    assert runtime.intake.claim_next(session_id=session["id"]) is None
    runtime.settings.memory_intake_checkpoint_max_exchanges = 1
    runtime.sessions.set_intake_service(runtime.intake)
    runtime.intake.reconcile_session(session["id"])
    checkpoint = runtime.intake.claim_next(session_id=session["id"])

    assert checkpoint is not None
    assert checkpoint["id"] != legacy["id"]
    assert checkpoint["inputSnapshot"]["checkpointVersion"] == 1


def test_hybrid_cutover_cancels_only_unfinished_legacy_jobs(
    runtime: Runtime,
) -> None:
    runtime.sessions.set_intake_service(None)
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    jobs: list[dict[str, object]] = []
    for index in range(2):
        user_turn = runtime.sessions.add_turn(
            session["id"],
            "user",
            f"Legacy statement {index}.",
            transcript_source_kind="typed",
        )
        revision_id = str(user_turn["transcription"]["activeRevisionId"])
        assistant = runtime.sessions.add_turn(
            session["id"],
            "assistant",
            f"Legacy response {index}.",
            authority_role="authoritative_answer",
            triggering_revision_id=revision_id,
        )
        jobs.append(
            runtime.intake.enqueue_exchange(
                session_id=session["id"],
                user_turn_id=user_turn["id"],
                transcript_revision_id=revision_id,
                assistant_turn_ids=[assistant["id"]],
            )
        )
    runtime.intake.complete(str(jobs[0]["id"]), result_summary={})
    with runtime.database.transaction() as connection:
        connection.execute(
            "DELETE FROM app_meta WHERE key = 'memory_hybrid_cutover_at'"
        )

    runtime.database.initialize()
    retained = {
        item["id"]: item
        for item in runtime.intake.list_jobs(session_id=session["id"])
    }

    assert retained[str(jobs[0]["id"])]["status"] == "complete"
    assert retained[str(jobs[1]["id"])]["status"] == "cancelled"
    assert retained[str(jobs[1]["id"])]["errorCode"] == "hybrid_intake_cutover"


def test_applied_intake_receipt_survives_transcript_deletion(
    runtime: Runtime,
) -> None:
    runtime.sessions.set_intake_service(None)
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "The synthetic catalog is stored in the blue wing.",
        transcript_source_kind="typed",
    )
    revision_id = str(user_turn["transcription"]["activeRevisionId"])
    assistant_turn = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "I’ll remember that.",
        authority_role="authoritative_answer",
        triggering_revision_id=revision_id,
    )
    job = runtime.intake.enqueue_exchange(
        session_id=session["id"],
        user_turn_id=user_turn["id"],
        transcript_revision_id=revision_id,
        assistant_turn_ids=[assistant_turn["id"]],
    )
    candidate = runtime.intake.persist_candidates(
        job["id"],
        [
            {
                "candidateType": "direct_fact",
                "subject": "user",
                "content": "The synthetic catalog is stored in the blue wing.",
                "importance": "normal",
                "sensitivity": "normal",
                "confidence": 1.0,
                "confidenceBasis": "explicit_user_statement",
                "claimMetadata": {"temporalScope": "current"},
                "sourceRefs": [f"transcript-revision:{revision_id}"],
                "proposedAction": "create",
                "disposition": "apply_and_flag",
                "rationale": "Explicit durable location fact.",
            }
        ],
    )[0]
    applied = runtime.intake.apply_candidate(candidate["id"])
    assert applied["status"] == "applied_flagged"

    snapshot_before = runtime.database.scalar(
        "SELECT input_snapshot_json FROM memory_intake_jobs WHERE id = ?",
        (job["id"],),
    )
    receipt_before = runtime.database.scalar(
        "SELECT raw_candidate_json FROM memory_intake_candidates WHERE id = ?",
        (candidate["id"],),
    )
    assert json.loads(str(receipt_before))["applyReceipt"]["inverseType"] == (
        "created_memory"
    )
    with pytest.raises(
        sqlite3.IntegrityError,
        match="memory intake input snapshot is immutable",
    ), runtime.database.transaction() as connection:
        connection.execute(
            """
            UPDATE memory_intake_jobs
            SET input_snapshot_json = '{}'
            WHERE id = ?
            """,
            (job["id"],),
        )

    runtime.sessions.close(session["id"])
    assert runtime.sessions.delete_transcript(session["id"]) == 2

    with runtime.database.connect() as connection:
        retained_job = connection.execute(
            """
            SELECT user_turn_id, transcript_revision_id, input_snapshot_json
            FROM memory_intake_jobs
            WHERE id = ?
            """,
            (job["id"],),
        ).fetchone()
        retained_candidate = connection.execute(
            """
            SELECT status, raw_candidate_json
            FROM memory_intake_candidates
            WHERE id = ?
            """,
            (candidate["id"],),
        ).fetchone()
    assert retained_job is not None
    assert retained_job["user_turn_id"] == user_turn["id"]
    assert retained_job["transcript_revision_id"] is None
    assert retained_job["input_snapshot_json"] == snapshot_before
    assert retained_candidate is not None
    assert retained_candidate["status"] == "applied_flagged"
    assert retained_candidate["raw_candidate_json"] == receipt_before
    resolved = runtime.background._resolve_evidence_ref(
        f"transcript-revision:{revision_id}",
        session_ids={session["id"]},
    )
    assert resolved is not None
    assert resolved["type"] == "frozen_transcript_revision"
    assert resolved["record"]["content"] == "The synthetic catalog is stored in the blue wing."
    assert resolved["record"]["frozenByIntakeJobId"] == job["id"]

    rolled_back = runtime.intake.decide_candidate(
        candidate["id"],
        decision="rollback",
    )
    assert rolled_back["status"] == "no_op"


def test_reconciliation_starts_at_durable_v14_cutover_and_accepts_corrections(
    runtime: Runtime,
) -> None:
    cutover_at = runtime.database.scalar(
        "SELECT value FROM app_meta WHERE key = 'memory_hybrid_cutover_at'"
    )
    assert cutover_at
    runtime.database.initialize()
    assert (
        runtime.database.scalar(
            "SELECT value FROM app_meta WHERE key = 'memory_hybrid_cutover_at'"
        )
        == cutover_at
    )

    runtime.sessions.set_intake_service(None)
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "I moved recently.",
        transcript_source_kind="typed",
    )
    legacy_revision_id = str(user_turn["transcription"]["activeRevisionId"])
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            UPDATE transcript_turn_revisions
            SET created_at = '2000-01-01T00:00:00Z'
            WHERE id = ?
            """,
            (legacy_revision_id,),
        )
    runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Where did you move?",
        authority_role="authoritative_answer",
        triggering_revision_id=legacy_revision_id,
    )

    assert runtime.intake.reconcile_all() == []

    correction = runtime.sessions.add_transcript_revision(
        user_turn["id"],
        "The synthetic catalog moved to the blue wing recently.",
        source_kind="user_edit",
        change_class="material",
        activate=True,
    )
    runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Thanks for the correction.",
        authority_role="authoritative_answer",
        triggering_revision_id=correction["id"],
    )
    assert runtime.intake.reconcile_all() == []
    boundaries = runtime.intake.list_boundaries(session_id=session["id"])

    assert len(boundaries) == 1
    assert boundaries[0]["transcriptRevisionId"] == correction["id"]
    assert boundaries[0]["snapshot"]["userEvidence"]["content"] == (
        "The synthetic catalog moved to the blue wing recently."
    )


def test_superseded_revision_quarantines_the_current_lineage_descendant(
    runtime: Runtime,
) -> None:
    runtime.sessions.set_intake_service(None)
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "The synthetic catalog indexes books.",
        transcript_source_kind="typed",
    )
    revision_id = str(user_turn["transcription"]["activeRevisionId"])
    assistant_turn = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "That describes the synthetic catalog.",
        authority_role="authoritative_answer",
        triggering_revision_id=revision_id,
    )
    job = runtime.intake.enqueue_exchange(
        session_id=session["id"],
        user_turn_id=user_turn["id"],
        transcript_revision_id=revision_id,
        assistant_turn_ids=[assistant_turn["id"]],
    )
    candidate = runtime.intake.persist_candidates(
        job["id"],
        [
            {
                "candidateType": "direct_fact",
                "subject": "user",
                "content": "The synthetic catalog indexes books.",
                "confidence": 1.0,
                "sourceRefs": [f"transcript-revision:{revision_id}"],
                "proposedAction": "create",
                "disposition": "apply",
                "rationale": "Explicit synthetic catalog fact.",
            }
        ],
    )[0]
    applied = runtime.intake.apply_candidate(candidate["id"])
    memory_id = str(applied["resultMemoryId"])
    runtime.memories.update(
        memory_id,
        changes={"content": "The synthetic catalog independently indexes illustrated books."},
        source_refs=["test:later-detail"],
    )
    current_before = next(
        item for item in runtime.memories.list("active") if item["id"] == memory_id
    )

    runtime.intake.stale_revision(
        revision_id,
        replacement_revision_id="transcript-revision-replacement",
    )
    current_after = next(
        item for item in runtime.memories.list("active") if item["id"] == memory_id
    )

    assert current_after["currentVersionId"] == current_before["currentVersionId"]
    assert current_after["reviewState"] == "unsure"
    assert f"transcript-revision:{revision_id}" in current_after["sourceRefs"]
    frozen = runtime.background._resolve_evidence_ref(
        f"transcript-revision:{revision_id}",
        session_ids={session["id"]},
    )
    assert frozen is not None
    assert frozen["record"]["intakeJobStatus"] == "stale"
    assert frozen["record"]["usableForAcceptance"] is False
    candidates, evidence, _ = runtime.background._review_candidates(
        allowed_memory_versions={memory_id: current_after["currentVersionId"]}
    )
    revalidation = next(item for item in candidates if item["memoryId"] == memory_id)
    assert revalidation["reviewPass"] == "evidence_first"
    assert revalidation["invalidatedSourceRefs"] == [
        f"transcript-revision:{revision_id}"
    ]
    assert f"transcript-revision:{revision_id}" not in revalidation["evidenceRefs"]
    assert all(
        item["ref"] != f"transcript-revision:{revision_id}" for item in evidence
    )


def test_superseded_revision_quarantines_a_merge_survivor(
    runtime: Runtime,
) -> None:
    survivor_id = runtime.memories.create(
        kind="direct_fact",
        subject="user",
        content="The synthetic catalog indexes books.",
        importance="normal",
        confidence=0.9,
        confidence_basis="independent evidence",
        source_refs=["test:independent-work"],
    )
    survivor = next(
        item for item in runtime.memories.list("active") if item["id"] == survivor_id
    )

    runtime.sessions.set_intake_service(None)
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "The synthetic catalog groups books by shelf.",
        transcript_source_kind="typed",
    )
    revision_id = str(user_turn["transcription"]["activeRevisionId"])
    assistant_turn = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "That gives me useful context.",
        authority_role="authoritative_answer",
        triggering_revision_id=revision_id,
    )
    job = runtime.intake.enqueue_exchange(
        session_id=session["id"],
        user_turn_id=user_turn["id"],
        transcript_revision_id=revision_id,
        assistant_turn_ids=[assistant_turn["id"]],
    )
    candidate = runtime.intake.persist_candidates(
        job["id"],
        [
            {
                "candidateType": "direct_fact",
                "subject": "user",
                "content": "The synthetic catalog groups books by shelf.",
                "confidence": 1.0,
                "sourceRefs": [f"transcript-revision:{revision_id}"],
                "proposedAction": "create",
                "disposition": "apply",
                "rationale": "Explicit synthetic grouping fact.",
            }
        ],
    )[0]
    applied = runtime.intake.apply_candidate(candidate["id"])
    absorbed_id = str(applied["resultMemoryId"])
    absorbed = next(
        item for item in runtime.memories.list("active") if item["id"] == absorbed_id
    )
    runtime.memories.apply_maintenance_batch(
        [
            {
                "action": "merge",
                "survivorMemoryId": survivor_id,
                "expectedSurvivorVersionId": survivor["currentVersionId"],
                "sourceMemories": [
                    {
                        "memoryId": absorbed_id,
                        "expectedVersionId": absorbed["currentVersionId"],
                    }
                ],
                "changes": {
                    "content": "The synthetic catalog indexes books and groups them by shelf."
                },
                "rationale": "The two catalog facts describe one durable indexing function.",
            }
        ],
        source_refs=["test:merge"],
        actor="test",
    )

    runtime.intake.stale_revision(
        revision_id,
        replacement_revision_id="transcript-revision-replacement",
    )
    survivor_after = next(
        item for item in runtime.memories.list("active") if item["id"] == survivor_id
    )

    assert survivor_after["reviewState"] == "unsure"
    assert f"transcript-revision:{revision_id}" in survivor_after["sourceRefs"]


def test_duplicate_no_op_never_quarantines_the_existing_memory(
    runtime: Runtime,
) -> None:
    existing_id = runtime.memories.create(
        kind="direct_fact",
        subject="user",
        content="The synthetic catalog is stored in the blue wing.",
        importance="normal",
        confidence=1.0,
        confidence_basis="independent evidence",
        source_refs=["test:independent-location"],
    )
    existing = next(
        item for item in runtime.memories.list("active") if item["id"] == existing_id
    )
    runtime.memories.review(
        existing_id,
        review_state="accepted",
        rationale="The independent source supports this fact.",
        reviewed_by="test",
        source_ref="test:independent-location",
        expected_version_id=existing["currentVersionId"],
    )

    runtime.sessions.set_intake_service(None)
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    user_turn = runtime.sessions.add_turn(
        session["id"],
        "user",
        "The synthetic catalog is stored in the blue wing.",
        transcript_source_kind="typed",
    )
    revision_id = str(user_turn["transcription"]["activeRevisionId"])
    assistant_turn = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Understood.",
        authority_role="authoritative_answer",
        triggering_revision_id=revision_id,
    )
    job = runtime.intake.enqueue_exchange(
        session_id=session["id"],
        user_turn_id=user_turn["id"],
        transcript_revision_id=revision_id,
        assistant_turn_ids=[assistant_turn["id"]],
    )
    candidate = runtime.intake.persist_candidates(
        job["id"],
        [
            {
                "candidateType": "direct_fact",
                "subject": "user",
                "content": "The synthetic catalog is stored in the blue wing.",
                "confidence": 1.0,
                "sourceRefs": [f"transcript-revision:{revision_id}"],
                "proposedAction": "create",
                "disposition": "apply",
                "rationale": "Duplicate location wording.",
            }
        ],
    )[0]
    assert runtime.intake.apply_candidate(candidate["id"])["status"] == "no_op"

    runtime.intake.stale_revision(
        revision_id,
        replacement_revision_id="transcript-revision-replacement",
    )
    retained = next(
        item for item in runtime.memories.list("active") if item["id"] == existing_id
    )

    assert retained["reviewState"] == "accepted"
    assert retained["sourceRefs"] == ["test:independent-location"]
