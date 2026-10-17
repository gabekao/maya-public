from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from maya.app_settings import AppSettingsService
from maya.background import BackgroundWorkService
from maya.config import Settings
from maya.db import Database
from maya.graph import MemoryGraphService
from maya.identity import IdentityService
from maya.intake import MemoryIntakeService
from maya.main_prompt import MainPromptService
from maya.meditation import MeditationService
from maya.memory import MemoryService
from maya.sessions import SessionService
from maya.util import new_id, utc_now


def test_partial_meditation_is_not_a_background_execution_error() -> None:
    result = {
        "meditation": {
            "outcome": "partial",
            "reason": "meditation_groups_incomplete",
            "unresolvedBatchCount": 1,
        }
    }

    assert BackgroundWorkService._terminal_result_error(result) is None


class StructuredBackgroundBrain:
    configured = True

    def __init__(self, *, write_hygiene_note: bool = True):
        self.write_hygiene_note = write_hygiene_note
        self.calls: list[dict[str, Any]] = []

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        schema_hint: dict[str, Any] | None = None,
        usage_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        marker = str(messages[0]["content"]).splitlines()[0]
        snapshot = json.loads(messages[-1]["content"])
        self.calls.append(
            {
                "marker": marker,
                "snapshot": snapshot,
                "schemaHint": schema_hint,
                "usageContext": usage_context,
            }
        )
        if marker == "BACKGROUND_MEMORY_REVIEW":
            return {
                "decisions": [
                    {
                        "memoryId": memory["memoryId"],
                        "memoryVersionId": memory["memoryVersionId"],
                        "reviewState": "accepted",
                        "rationale": "The cited user turn directly supports this memory.",
                        "evidenceRefs": [memory["evidenceRefs"][0]],
                    }
                    for memory in snapshot["memories"]
                ]
            }
        if marker == "BACKGROUND_GRAPH_ADJUDICATION":
            return {
                "graphDecisions": [
                    {
                        "candidateKind": candidate["candidateKind"],
                        "candidateId": candidate["candidateId"],
                        "candidateVersionId": candidate["candidateVersionId"],
                        "reviewState": "accepted",
                        "rationale": (
                            "The cited accepted memory directly supports this "
                            "reversible graph record."
                        ),
                        "evidenceRefs": [candidate["evidenceRefs"][0]],
                    }
                    for bucket in ("entities", "aliases", "edges")
                    for candidate in snapshot["graphCandidates"][bucket]
                ]
            }
        if not self.write_hygiene_note:
            return {
                "outcome": "noop",
                "reason": "No material conflict or drift is present.",
                "note": None,
            }
        return {
            "outcome": "note",
            "note": {
                "topic": "Corpus consistency",
                "content": (
                    "The accepted memory and active identity are currently compatible; "
                    "a later review should watch for redundant restatements."
                ),
                "counterargument": (
                    "The small supplied corpus may not be representative enough to infer "
                    "a stable redundancy pattern."
                ),
                "evidenceRefs": [snapshot["identity"]["evidenceRef"]],
                "confidence": 0.62,
                "openQuestion": "Does the next review batch introduce a real conflict?",
            },
        }


class TwoPassDeepSeekReviewBrain:
    configured = True
    model = "deepseek-v4-flash"

    def __init__(self):
        self.calls: list[dict[str, Any]] = []

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        schema_hint: dict[str, Any] | None = None,
        usage_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        snapshot = json.loads(messages[-1]["content"])
        self.calls.append(
            {
                "snapshot": snapshot,
                "schemaHint": schema_hint,
                "usageContext": usage_context,
            }
        )
        return {
            "decisions": [
                {
                    "memoryId": memory["memoryId"],
                    "memoryVersionId": memory["memoryVersionId"],
                    "reviewState": (
                        "unsure"
                        if memory["reviewPass"] == "evidence_first"
                        else "accepted"
                    ),
                    "rationale": (
                        "The first review has no resolvable evidence."
                        if memory["reviewPass"] == "evidence_first"
                        else (
                            "On reconsideration, I choose to carry this as "
                            "usable self-context on its own merits."
                        )
                    ),
                    "evidenceRefs": [],
                }
                for memory in snapshot["memories"]
            ]
        }


class InvalidHygieneBrain:
    configured = True

    def __init__(
        self,
        *,
        repair_succeeds: bool,
        repair_raises: bool = False,
    ):
        self.repair_succeeds = repair_succeeds
        self.repair_raises = repair_raises
        self.calls: list[dict[str, Any]] = []

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        schema_hint: dict[str, Any] | None = None,
        usage_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        snapshot = json.loads(messages[1]["content"])
        is_correction = any(
            str(message.get("content") or "").startswith(
                "BACKGROUND_CORPUS_HYGIENE_CORRECTION"
            )
            for message in messages
        )
        self.calls.append(
            {
                "messages": messages,
                "schemaHint": schema_hint,
                "isCorrection": is_correction,
            }
        )
        if not is_correction:
            return {
                "outcome": "note",
                "note": {
                    "topic": "Potential corpus tension",
                    "content": "A material pattern may warrant a later governed review.",
                    "counterargument": "The apparent pattern may be incidental.",
                    "evidenceRefs": ["turn:not-an-allowed-hygiene-reference"],
                    "confidence": 0.7,
                    "openQuestion": "Does the pattern persist?",
                },
            }
        if self.repair_raises:
            raise RuntimeError("Correction provider became unavailable.")
        if self.repair_succeeds:
            return {
                "outcome": "note",
                "note": {
                    "topic": "Corrected corpus tension",
                    "content": (
                        "The active identity provides enough evidence to retain a "
                        "provisional question for later governed review."
                    ),
                    "counterargument": (
                        "One identity snapshot alone may not establish a durable pattern."
                    ),
                    "evidenceRefs": [snapshot["identity"]["evidenceRef"]],
                    "confidence": 0.58,
                    "openQuestion": "Does later accepted memory support this pattern?",
                },
            }
        return {
            "outcome": "note",
            "note": {
                "topic": "Still invalid",
                "content": "This replacement still lacks a valid counterargument.",
                "counterargument": "",
                "evidenceRefs": ["memory-version:still-not-allowed"],
                "confidence": 1.4,
                "openQuestion": "Should this be reconsidered later?",
            },
        }


class EmbeddingBackfillSpy:
    def __init__(self):
        self.calls: list[list[dict[str, str]]] = []

    def backfill(self, candidates: list[dict[str, str]]) -> dict[str, Any]:
        self.calls.append(candidates)
        return {
            "outcome": "completed",
            "candidateCount": len(candidates),
        }


class GraphMapperSpy:
    def __init__(self):
        self.calls: list[str | None] = []

    async def map_corpus(
        self,
        *,
        background_run_id: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(background_run_id)
        return {
            "outcome": "mapped",
            "mappingRunId": "mapping-run-test",
        }

    @staticmethod
    def durable_result(result: dict[str, Any]) -> dict[str, Any]:
        return result


class CreatingGraphMapperSpy:
    def __init__(
        self,
        graph: MemoryGraphService,
        evidence_ref: str,
    ):
        self.graph = graph
        self.evidence_ref = evidence_ref
        self.calls: list[str | None] = []

    async def map_corpus(
        self,
        *,
        background_run_id: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(background_run_id)
        candidate = self.graph.create_entity_candidate(
            label="Catalog labels",
            description=(
                "The concrete reporting format explicitly preferred by the user."
            ),
            confidence=0.91,
            source_refs=[self.evidence_ref],
        )
        return {
            "outcome": "mapped",
            "mappingRunId": "mapping-run-created-candidate",
            "createdCandidateIds": [candidate["id"]],
            "totalCreatedCandidateCount": 1,
        }

    @staticmethod
    def durable_result(result: dict[str, Any]) -> dict[str, Any]:
        return result


class FailingGraphMapperSpy:
    def __init__(self):
        self.calls: list[str | None] = []

    async def map_corpus(
        self,
        *,
        background_run_id: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(background_run_id)
        raise TimeoutError

    def list_runs(self, *, limit: int = 12) -> list[dict[str, Any]]:
        assert limit == 24
        return [
            {
                "id": "mapping-run-timeout",
                "backgroundRunId": self.calls[-1],
                "status": "failed",
                "phase": "failed",
                "errorCode": "provider_timeout",
                "error": "Provider did not finish within the mapping watchdog.",
            }
        ]


@dataclass
class BackgroundFixture:
    settings: Settings
    database: Database
    identity: IdentityService
    memories: MemoryService
    sessions: SessionService

    def service(
        self,
        brain: Any,
        *,
        review_brain: Any | None = None,
        embeddings: Any | None = None,
        graph_mapper: Any | None = None,
        graph: MemoryGraphService | None = None,
        meditation: MeditationService | None = None,
    ) -> BackgroundWorkService:
        return BackgroundWorkService(
            self.database,
            self.settings,
            self.memories,
            self.identity,
            brain,
            review_brain=review_brain,
            graph=graph,
            embeddings=embeddings,
            graph_mapper=graph_mapper,
            meditation=meditation,
        )


@pytest.fixture
def background_fixture(tmp_path: Path) -> BackgroundFixture:
    settings = Settings(
        _env_file=None,
        state_dir=tmp_path / "state",
        brain_mode="mock",
        background_work_enabled=True,
        background_interval_hours=6,
        background_poll_seconds=5,
        background_review_batch_size=3,
        background_lease_minutes=5,
        reflection_note_ttl_days=30,
    )
    settings.ensure_directories()
    database = Database(settings.database_path)
    database.initialize()
    identity = IdentityService(database, settings.identity_schema_path)
    database.seed_identity(identity.load_seed(settings.identity_seed_path))
    return BackgroundFixture(
        settings=settings,
        database=database,
        identity=identity,
        memories=MemoryService(database),
        sessions=SessionService(database, settings.transcript_default_days),
    )


def _source_turn(fixture: BackgroundFixture, content: str) -> dict[str, Any]:
    session = fixture.sessions.start(fixture.identity.active()["contentHash"])
    return {
        **fixture.sessions.add_turn(session["id"], "user", content),
        "sessionId": session["id"],
    }


@pytest.mark.asyncio
async def test_deepseek_records_unsure_then_accepts_on_autonomous_reconsideration(
    background_fixture: BackgroundFixture,
) -> None:
    memory_id = background_fixture.memories.create(
        kind="reflective",
        subject="maya",
        content="I may want to carry this unresolved self-description forward.",
        importance="normal",
        confidence=0.5,
        confidence_basis="provisional self-description",
        source_refs=["maintenance-action:update"],
    )
    primary = StructuredBackgroundBrain(write_hygiene_note=False)
    reviewer = TwoPassDeepSeekReviewBrain()
    service = background_fixture.service(
        primary,
        review_brain=reviewer,
    )

    first = await service.run_kind(
        "all",
        slot_key="2026-08-03T10:00:00Z",
        force=True,
    )

    first_memory = next(
        memory
        for memory in background_fixture.memories.list("active")
        if memory["id"] == memory_id
    )
    assert first_memory["reviewState"] == "unsure"
    assert reviewer.calls[0]["snapshot"]["memories"][0]["reviewPass"] == (
        "evidence_first"
    )
    assert reviewer.calls[0]["snapshot"]["memories"][0]["evidenceRefs"] == []
    assert first["phases"]["memoryReview"]["result"]["reviewed"][0][
        "reviewState"
    ] == "unsure"
    assert background_fixture.memories.eligible_for_context(
        "unresolved self-description"
    )["exact"] == []

    second = await service.run_kind(
        "all",
        slot_key="2026-08-03T11:00:00Z",
        force=True,
    )

    second_memory = next(
        memory
        for memory in background_fixture.memories.list("active")
        if memory["id"] == memory_id
    )
    assert second_memory["reviewState"] == "accepted"
    reconsidered = reviewer.calls[1]["snapshot"]["memories"][0]
    assert reconsidered["reviewPass"] == "autonomous_reconsideration"
    assert reconsidered["previousReview"]["state"] == "unsure"
    autonomous_identity = reviewer.calls[1]["snapshot"][
        "autonomousReviewContext"
    ]["identity"]
    assert autonomous_identity["contentHash"] == (
        background_fixture.identity.active()["contentHash"]
    )
    assert second["phases"]["memoryReview"]["result"]["reviewed"][0][
        "reviewState"
    ] == "accepted"
    with background_fixture.database.connect() as connection:
        states = [
            str(row["review_state"])
            for row in connection.execute(
                """
                SELECT review_state
                FROM memory_reviews
                WHERE memory_id = ?
                ORDER BY created_at, rowid
                """,
                (memory_id,),
            ).fetchall()
        ]
        providers = [
            str(row["provider"])
            for row in connection.execute(
                """
                SELECT provider
                FROM external_disclosures
                WHERE purpose = 'background_memory_review'
                ORDER BY created_at, rowid
                """
            ).fetchall()
        ]
    assert states == ["unsure", "accepted"]
    assert providers == ["deepseek-v4-flash", "deepseek-v4-flash"]


@pytest.mark.asyncio
async def test_all_runs_review_then_always_runs_corpus_hygiene(
    background_fixture: BackgroundFixture,
) -> None:
    turn = _source_turn(
        background_fixture,
        "The synthetic librarian prefers numbered catalog labels with blue borders.",
    )
    background_fixture.sessions.add_turn(
        turn["sessionId"],
        "assistant",
        "This was audible. This was never heard.",
        delivery_state="interrupted",
        heard_through=len("This was audible."),
    )
    other_turn = _source_turn(background_fixture, "An unrelated conversation.")
    now = utc_now()
    with background_fixture.database.transaction() as connection:
        for session_id, suffix in (
            (turn["sessionId"], "target"),
            (other_turn["sessionId"], "other"),
        ):
            connection.execute(
                """
                INSERT INTO tool_invocations(
                    id, session_id, provider_call_id, tool_name, arguments_json,
                    result_json, side_effect, status, error, created_at, completed_at
                ) VALUES (?, ?, 'shared-provider-call', 'maya_inspect', '{}', ?,
                          0, 'complete', NULL, ?, ?)
                """,
                (
                    new_id("tool"),
                    session_id,
                    json.dumps({"session": suffix}),
                    now,
                    now,
                ),
            )
    memory_id = background_fixture.memories.create(
        kind="preference",
        subject="user",
        content="The synthetic librarian prefers numbered catalog labels.",
        importance="normal",
        confidence=0.9,
        confidence_basis="direct user statement",
        source_refs=[
            f"turn:{turn['id']}",
            f"session:{turn['sessionId']}",
            "tool-call:shared-provider-call",
        ],
    )
    sessions_before = background_fixture.database.scalar(
        "SELECT COUNT(*) FROM sessions"
    )
    brain = StructuredBackgroundBrain()
    service = background_fixture.service(brain)

    pipeline = await service.run_kind(
        "all",
        slot_key="2026-08-03T12:00:00Z",
        force=True,
    )

    assert pipeline["status"] == "completed"
    assert [call["marker"] for call in brain.calls] == [
        "BACKGROUND_MEMORY_REVIEW",
        "BACKGROUND_CORPUS_HYGIENE",
    ]
    review_snapshot = brain.calls[0]["snapshot"]
    assert len(json.dumps(review_snapshot["evidenceCatalog"])) <= 12_100
    assert "This was never heard." not in json.dumps(
        review_snapshot["evidenceCatalog"]
    )
    tool_evidence = next(
        evidence
        for evidence in review_snapshot["evidenceCatalog"]
        if evidence["type"] == "tool_invocation"
    )
    assert {
        record["sessionId"] for record in tool_evidence["record"]
    } == {turn["sessionId"]}
    assert background_fixture.memories.list("active")[0]["reviewState"] == "accepted"
    review_run = pipeline["phases"]["memoryReview"]
    with background_fixture.database.connect() as connection:
        review = connection.execute(
            """
            SELECT memory_version_id, background_run_id
            FROM memory_reviews
            WHERE memory_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (memory_id,),
        ).fetchone()
    assert review["memory_version_id"] == (
        background_fixture.memories.list("active")[0]["currentVersionId"]
    )
    assert review["background_run_id"] == review_run["id"]
    note = service.list_notes()[0]
    assert note["queueItemId"] is None
    assert note["lifecycle"] == "provisional"
    assert note["expired"] is False
    assert background_fixture.database.scalar("SELECT COUNT(*) FROM sessions") == (
        sessions_before
    )


@pytest.mark.asyncio
async def test_full_hygiene_drains_frozen_memory_intake_in_bounded_batches(
    background_fixture: BackgroundFixture,
) -> None:
    for ordinal in range(7):
        turn = _source_turn(
            background_fixture,
            f"Preference evidence number {ordinal}.",
        )
        background_fixture.memories.create(
            kind="preference",
            subject="user",
            content=f"The user retained preference number {ordinal}.",
            importance="normal",
            confidence=0.9,
            confidence_basis="direct user statement",
            source_refs=[f"turn:{turn['id']}"],
        )
    brain = StructuredBackgroundBrain(write_hygiene_note=False)
    service = background_fixture.service(brain)

    pipeline = await service.run_kind(
        "all",
        slot_key="2026-08-03T13:00:00Z",
        force=True,
    )

    review_result = pipeline["phases"]["memoryReview"]["result"]
    assert review_result["intakeBoundary"] == {
        "memoryCount": 7,
        "graphCandidateCount": 0,
        "frozen": True,
    }
    assert review_result["batchCount"] == 3
    assert [batch["selected"] for batch in review_result["batches"]] == [3, 3, 1]
    assert len(review_result["reviewed"]) == 7
    assert all(
        memory["reviewState"] == "accepted"
        for memory in background_fixture.memories.list("active")
    )
    assert [call["marker"] for call in brain.calls] == [
        "BACKGROUND_MEMORY_REVIEW",
        "BACKGROUND_MEMORY_REVIEW",
        "BACKGROUND_MEMORY_REVIEW",
        "BACKGROUND_CORPUS_HYGIENE",
    ]


@pytest.mark.asyncio
async def test_phase_two_adjudicates_and_commits_its_generated_graph_candidates(
    background_fixture: BackgroundFixture,
) -> None:
    turn = _source_turn(
        background_fixture,
        "The synthetic librarian prefers numbered catalog labels with blue borders.",
    )
    memory_id = background_fixture.memories.create(
        kind="preference",
        subject="user",
        content="The synthetic librarian prefers numbered catalog labels.",
        importance="normal",
        confidence=0.9,
        confidence_basis="direct user statement",
        source_refs=[f"turn:{turn['id']}"],
    )
    memory = next(
        item
        for item in background_fixture.memories.list("active")
        if item["id"] == memory_id
    )
    background_fixture.memories.review(
        memory_id,
        review_state="accepted",
        rationale="The direct user turn supports this memory.",
        reviewed_by="test",
        source_ref="test",
        expected_version_id=memory["currentVersionId"],
    )
    graph = MemoryGraphService(background_fixture.database)
    mapper = CreatingGraphMapperSpy(
        graph,
        f"memory-version:{memory['currentVersionId']}",
    )
    brain = StructuredBackgroundBrain(write_hygiene_note=False)
    meditation = MeditationService(
        background_fixture.database,
        background_fixture.memories,
        background_fixture.identity,
        MainPromptService(background_fixture.database),
        AppSettingsService(
            background_fixture.database,
            background_fixture.settings,
        ),
        graph,
        MemoryIntakeService(
            background_fixture.database,
            background_fixture.memories,
        ),
        brain,
    )
    service = background_fixture.service(
        brain,
        graph=graph,
        graph_mapper=mapper,
        meditation=meditation,
    )

    pipeline = await service.run_kind(
        "all",
        slot_key="2026-08-03T14:00:00Z",
        force=True,
    )

    result = pipeline["phases"]["corpusHygiene"]["result"]
    adjudication = result["graphAdjudication"]
    assert adjudication["outcome"] == "adjudicated"
    assert adjudication["generatedCandidateCount"] == 1
    assert len(adjudication["reviewed"]) == 1
    candidate_id = adjudication["reviewed"][0]["candidateId"]
    assert graph.get_node(candidate_id)["reviewState"] == "accepted"
    assert graph.get_node(candidate_id)["lifecycle"] == "active"
    assert any(
        change["action"]["type"] == "graph_entity_review"
        for change in meditation.list_recent_changes()
    )
    assert [call["marker"] for call in brain.calls] == [
        "BACKGROUND_CORPUS_HYGIENE",
        "BACKGROUND_GRAPH_ADJUDICATION",
    ]


def test_graph_adjudication_defers_when_meditation_is_not_configured(
    background_fixture: BackgroundFixture,
) -> None:
    turn = _source_turn(
        background_fixture,
        "The synthetic librarian prefers shelf labels to remain alphabetically ordered.",
    )
    memory_id = background_fixture.memories.create(
        kind="preference",
        subject="user",
        content="The synthetic librarian prefers alphabetically ordered shelf labels.",
        importance="normal",
        confidence=0.9,
        confidence_basis="direct user statement",
        source_refs=[f"turn:{turn['id']}"],
    )
    memory = next(
        item
        for item in background_fixture.memories.list("active")
        if item["id"] == memory_id
    )
    background_fixture.memories.review(
        memory_id,
        review_state="accepted",
        rationale="The direct user turn supports this preference.",
        reviewed_by="test",
        source_ref="test",
        expected_version_id=memory["currentVersionId"],
    )
    graph = MemoryGraphService(background_fixture.database)
    evidence_ref = f"memory-version:{memory['currentVersionId']}"
    entity = graph.create_entity_candidate(
        label="Alphabetically ordered shelf labels",
        description="A shelf-label property preferred by the synthetic librarian.",
        confidence=0.9,
        source_refs=[evidence_ref],
    )
    service = background_fixture.service(
        StructuredBackgroundBrain(write_hygiene_note=False),
        graph=graph,
    )
    candidate = service._graph_prompt_candidate(
        "entity",
        entity,
        [evidence_ref],
    )

    reviewed, deferred = service._commit_graph_reviews(
        run_id="background-without-meditation",
        candidates={"entities": [candidate], "aliases": [], "edges": []},
        decisions=[
            {
                "candidateKind": "entity",
                "candidateId": entity["id"],
                "candidateVersionId": entity["currentVersionId"],
                "reviewState": "accepted",
                "rationale": "The exact retained evidence supports this entity.",
                "evidenceRefs": [evidence_ref],
            }
        ],
    )

    assert reviewed == []
    assert deferred == [
        {
            "candidateKind": "entity",
            "candidateId": entity["id"],
            "candidateVersionId": entity["currentVersionId"],
            "reason": "meditation_not_configured",
        }
    ]
    assert graph.get_node(entity["id"])["reviewState"] == "unreviewed"


@pytest.mark.asyncio
async def test_reflection_queue_is_optional_focus_and_slot_is_idempotent(
    background_fixture: BackgroundFixture,
) -> None:
    brain = StructuredBackgroundBrain()
    service = background_fixture.service(brain)
    queued = service.queue_reflection(
        question="Is the current self-context accumulating redundant preferences?",
        rationale="A bounded corpus-hygiene pass can test this without rewriting memory.",
        source_refs=[
            f"identity:{background_fixture.identity.active()['contentHash']}"
        ],
        priority=4,
        created_by="maya",
    )
    assert queued["status"] == "queued"

    first = await service.run_kind(
        "reflection",
        slot_key="2026-08-03T18:00:00Z",
        force=True,
    )
    second = await service.run_kind(
        "reflection",
        slot_key="2026-08-03T18:00:00Z",
        force=True,
    )

    assert first["status"] == "completed"
    assert second["id"] == first["id"]
    assert len(brain.calls) == 1
    assert brain.calls[0]["snapshot"]["optionalFocus"]["queueItemId"] == queued["id"]
    assert service.list_queue()[0]["status"] == "completed"
    notes = service.list_notes()
    assert len(notes) == 1
    assert notes[0]["queueItemId"] == queued["id"]


@pytest.mark.asyncio
async def test_empty_review_noops_but_hygiene_phase_still_executes(
    background_fixture: BackgroundFixture,
) -> None:
    brain = StructuredBackgroundBrain(write_hygiene_note=False)
    service = background_fixture.service(brain)

    pipeline = await service.run_due(force=True)

    assert pipeline["status"] == "completed"
    review_result = pipeline["phases"]["memoryReview"]["result"]
    hygiene_result = pipeline["phases"]["corpusHygiene"]["result"]
    assert review_result["outcome"] == "noop"
    assert hygiene_result["outcome"] == "noop"
    assert [call["marker"] for call in brain.calls] == [
        "BACKGROUND_CORPUS_HYGIENE"
    ]
    assert service.list_notes() == []
    assert service.status()["lastPipeline"]["status"] == "completed"


@pytest.mark.asyncio
async def test_invalid_hygiene_note_gets_one_evidence_bound_repair(
    background_fixture: BackgroundFixture,
) -> None:
    brain = InvalidHygieneBrain(repair_succeeds=True)
    service = background_fixture.service(brain)

    run = await service.run_kind(
        "reflection",
        slot_key="manual:repair-success",
        force=True,
    )

    assert run["status"] == "completed"
    assert run["result"]["outcome"] == "noted"
    validation = run["result"]["noteValidation"]
    assert validation["repairAttempted"] is True
    assert validation["repairOutcome"] == "note"
    assert validation["accepted"] is True
    assert validation["repairErrors"] == []
    assert validation["initialErrors"] == [
        {
            "field": "note.evidenceRefs",
            "code": "unsupported_evidence_refs",
            "unsupportedRefCount": 1,
            "unsupportedRefs": ["turn:not-an-allowed-hygiene-reference"],
        }
    ]
    assert len(brain.calls) == 2
    assert brain.calls[1]["isCorrection"] is True
    correction = next(
        message["content"]
        for message in brain.calls[1]["messages"]
        if str(message.get("content") or "").startswith(
            "BACKGROUND_CORPUS_HYGIENE_CORRECTION"
        )
    )
    assert "unsupported_evidence_refs" in correction
    assert background_fixture.identity.active()["contentHash"] in correction
    assert len(service.list_notes()) == 1
    with background_fixture.database.connect() as connection:
        purposes = [
            str(row["purpose"])
            for row in connection.execute(
                """
                SELECT purpose
                FROM external_disclosures
                ORDER BY created_at, rowid
                """
            ).fetchall()
        ]
    assert purposes == [
        "background_corpus_hygiene",
        "background_corpus_hygiene_correction",
    ]


@pytest.mark.asyncio
async def test_invalid_hygiene_repair_is_nonfatal_and_maintenance_continues(
    background_fixture: BackgroundFixture,
) -> None:
    brain = InvalidHygieneBrain(repair_succeeds=False)
    embeddings = EmbeddingBackfillSpy()
    graph_mapper = GraphMapperSpy()
    service = background_fixture.service(
        brain,
        embeddings=embeddings,
        graph_mapper=graph_mapper,
    )
    queued = service.queue_reflection(
        question="Can this focus produce an evidence-bound hygiene note?",
        created_by="maya",
    )

    run = await service.run_kind(
        "reflection",
        slot_key="manual:repair-skipped",
        force=True,
    )

    assert run["status"] == "completed"
    result = run["result"]
    assert result["outcome"] == "invalid_note_skipped"
    assert result["reason"] == (
        "provider_note_failed_evidence_validation_after_repair"
    )
    assert result["noteValidation"]["repairAttempted"] is True
    assert result["noteValidation"]["accepted"] is False
    assert {
        error["code"] for error in result["noteValidation"]["repairErrors"]
    } == {
        "length_out_of_range",
        "out_of_range",
        "unsupported_evidence_refs",
    }
    assert result["embeddingBackfill"]["outcome"] == "completed"
    assert result["graphMapping"]["outcome"] == "mapped"
    assert len(embeddings.calls) == 1
    assert graph_mapper.calls == [run["id"]]
    assert service.list_notes() == []
    assert next(
        item for item in service.list_queue() if item["id"] == queued["id"]
    )["status"] == "queued"
    assert len(brain.calls) == 2


@pytest.mark.asyncio
async def test_hygiene_correction_provider_error_is_not_mislabeled_noop(
    background_fixture: BackgroundFixture,
) -> None:
    brain = InvalidHygieneBrain(
        repair_succeeds=False,
        repair_raises=True,
    )
    embeddings = EmbeddingBackfillSpy()
    graph_mapper = GraphMapperSpy()
    service = background_fixture.service(
        brain,
        embeddings=embeddings,
        graph_mapper=graph_mapper,
    )

    run = await service.run_kind(
        "reflection",
        slot_key="manual:repair-provider-error",
        force=True,
    )

    assert run["status"] == "completed"
    result = run["result"]
    assert result["outcome"] == "invalid_note_skipped"
    assert result["reason"] == "provider_note_correction_request_failed"
    assert result["noteValidation"]["repairOutcome"] == "repair_error"
    assert result["noteValidation"]["repairErrors"] == [
        {
            "field": "provider",
            "code": "correction_request_failed",
            "detail": "Correction provider became unavailable.",
        }
    ]
    assert len(embeddings.calls) == 1
    assert graph_mapper.calls == [run["id"]]
    assert len(brain.calls) == 2


@pytest.mark.asyncio
async def test_graph_mapping_failure_marks_phase_error_without_erasing_hygiene(
    background_fixture: BackgroundFixture,
) -> None:
    brain = StructuredBackgroundBrain(write_hygiene_note=False)
    embeddings = EmbeddingBackfillSpy()
    graph_mapper = FailingGraphMapperSpy()
    service = background_fixture.service(
        brain,
        embeddings=embeddings,
        graph_mapper=graph_mapper,
    )

    run = await service.run_kind(
        "reflection",
        slot_key="manual:mapping-timeout",
        force=True,
    )

    assert run["status"] == "error"
    assert run["error"] == (
        "Relationship mapping failed (mapping-run-timeout; provider_timeout): "
        "Provider did not finish within the mapping watchdog."
    )
    assert run["result"]["outcome"] == "noop"
    assert run["result"]["embeddingBackfill"]["outcome"] == "completed"
    assert run["result"]["graphMapping"] == {
        "status": "failed",
        "outcome": "failed",
        "reason": "memory_graph_mapping_failed",
        "mappingRunId": "mapping-run-timeout",
        "errorCode": "provider_timeout",
        "error": "Provider did not finish within the mapping watchdog.",
    }
    assert graph_mapper.calls == [run["id"]]


@pytest.mark.asyncio
async def test_interactive_generation_defers_scheduled_work(
    background_fixture: BackgroundFixture,
) -> None:
    turn = _source_turn(background_fixture, "Keep this foreground response responsive.")
    now = utc_now()
    with background_fixture.database.transaction() as connection:
        connection.execute(
            """
            INSERT INTO text_generation_jobs(
                id, session_id, user_turn_id, status, phase,
                partial_text, reasoning_text, created_at, updated_at
            ) VALUES (?, ?, ?, 'queued', 'queued', '', '', ?, ?)
            """,
            (
                new_id("generation"),
                turn["sessionId"],
                turn["id"],
                now,
                now,
            ),
        )
    brain = StructuredBackgroundBrain(write_hygiene_note=False)
    service = background_fixture.service(brain)

    result = await service.run_kind(
        "memory_review",
        slot_key="2026-08-04T00:00:00Z",
    )

    assert result["status"] == "deferred"
    assert result["reason"] == "interactive_work_active"
    assert service.list_runs() == []
    assert brain.calls == []
