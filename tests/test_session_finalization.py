from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from maya.finalization import SessionFinalizationService
from maya.util import new_id, utc_now


def _start(runtime: Any) -> str:
    return str(
        runtime.sessions.start(runtime.identity.active()["contentHash"])["id"]
    )


def _exchange(runtime: Any, session_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    user = runtime.sessions.add_turn(
        session_id,
        "user",
        "The synthetic catalog is stored in the blue wing.",
        transcript_source_kind="typed",
    )
    assistant = runtime.sessions.add_turn(
        session_id,
        "assistant",
        "I will remember that.",
        delivery_state="pending",
        heard_through=0,
        triggering_revision_id=user["transcription"]["activeRevisionId"],
        authority_role="authoritative_answer",
    )
    return user, assistant


def test_frozen_boundary_ignores_late_delivery_and_reconciliation(runtime: Any) -> None:
    session_id = _start(runtime)
    _user, assistant = _exchange(runtime, session_id)
    boundary = runtime.intake.freeze_finalization(session_id)

    first = runtime.intake.reconcile_session(
        session_id,
        finalization_id=str(boundary["id"]),
    )
    assert len(first) == 1
    assert first[0]["inputSnapshot"]["exchanges"][0]["assistantActs"] == []

    runtime.sessions.update_delivery(
        str(assistant["id"]),
        delivery_state="complete",
        heard_through=len(str(assistant["content"])),
    )
    runtime.sessions.reconcile_memory_intake(session_id)
    second = runtime.intake.reconcile_session(
        session_id,
        finalization_id=str(boundary["id"]),
    )

    refreshed = next(
        turn
        for turn in runtime.sessions.turns(session_id)
        if str(turn["id"]) == str(assistant["id"])
    )
    assert refreshed["deliveryState"] == "pending"
    assert refreshed["heardThrough"] == 0
    assert second == []
    assert runtime.intake.list_jobs(session_id=session_id)[0][
        "inputSnapshot"
    ]["exchanges"][0]["assistantActs"] == []


def test_frozen_boundary_rejects_late_receipt_link(runtime: Any) -> None:
    session_id = _start(runtime)
    user, assistant = _exchange(runtime, session_id)
    boundary = runtime.intake.freeze_finalization(session_id)
    invocation_id = new_id("tool-call")
    receipt_id = new_id("receipt")
    with runtime.database.transaction() as connection:
        connection.execute(
            """
            INSERT INTO tool_invocations(
                id, session_id, user_turn_id, provider_call_id, tool_name,
                arguments_json, result_json, side_effect, status,
                created_at, completed_at
            ) VALUES (?, ?, ?, 'test-provider-call', 'test_action',
                      '{}', '{}', 1, 'complete', ?, ?)
            """,
            (invocation_id, session_id, user["id"], utc_now(), utc_now()),
        )
        connection.execute(
            """
            INSERT INTO action_receipts(
                id, session_id, user_turn_id, assistant_turn_id,
                tool_invocation_id, action_kind, status, summary,
                object_refs_json, details_json, created_at
            ) VALUES (?, ?, ?, NULL, ?, 'test_action', 'complete',
                      'Late receipt', '[]', '{}', '9999-12-31T23:59:59Z')
            """,
            (receipt_id, session_id, user["id"], invocation_id),
        )

    linked = runtime.tools.link_assistant_turn(
        str(assistant["id"]),
        tool_invocation_ids=[invocation_id],
    )
    jobs = runtime.intake.reconcile_session(
        session_id,
        finalization_id=str(boundary["id"]),
    )
    with runtime.database.connect() as connection:
        receipt = connection.execute(
            "SELECT assistant_turn_id FROM action_receipts WHERE id = ?",
            (receipt_id,),
        ).fetchone()

    assert linked == {"toolInvocations": 0, "actionReceipts": 0}
    assert receipt["assistant_turn_id"] is None
    assert jobs[0]["inputSnapshot"]["exchanges"][0]["actionReceipts"] == []


@pytest.mark.asyncio
async def test_concurrent_finalizers_share_one_provider_run(runtime: Any) -> None:
    session_id = _start(runtime)
    _exchange(runtime, session_id)
    entered = asyncio.Event()
    release = asyncio.Event()

    class Provider:
        configured = True
        calls = 0

        async def complete(self, messages: list[dict[str, Any]], **_kwargs: Any):
            self.calls += 1
            payload = json.loads(messages[-1]["content"])
            entered.set()
            await release.wait()
            return {
                "provider": "deepseek",
                "model": "test",
                "data": {
                    "summary": "The conversation established the synthetic catalog location.",
                    "currentPosition": "",
                    "openLoops": [],
                    "sourceTurnIds": [payload["turns"][0]["id"]],
                },
            }

    provider = Provider()
    finalizer = SessionFinalizationService(
        runtime.database,
        runtime.sessions,
        runtime.intake,
        runtime.intake_processor,
        provider,
    )
    first = asyncio.create_task(finalizer.finalize(session_id, run_intake=False))
    await entered.wait()
    second = asyncio.create_task(finalizer.finalize(session_id, run_intake=False))
    await asyncio.sleep(0)
    release.set()
    first_receipt, second_receipt = await asyncio.gather(first, second)

    assert provider.calls == 1
    assert first_receipt == second_receipt
    assert first_receipt["handoff"]["status"] == "complete"


@pytest.mark.asyncio
async def test_recovery_resumes_requested_draining_and_retry_pending(
    runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _start(runtime)
    _exchange(runtime, session_id)
    boundary = runtime.intake.freeze_finalization(session_id)
    seen: list[str] = []

    async def fake_finalize(target_session_id: str, **_kwargs: Any):
        seen.append(target_session_id)
        return {"sessionId": target_session_id}

    monkeypatch.setattr(runtime.finalizer, "finalize", fake_finalize)
    for status in ("requested", "draining", "retry_pending"):
        runtime.intake.update_finalization(
            str(boundary["id"]),
            status=status,
            intake_status="queued",
            handoff_status="queued",
        )
        recovered = await runtime.finalizer.retry_pending()
        assert recovered == [{"sessionId": session_id}]

    runtime.intake.update_finalization(
        str(boundary["id"]),
        status="error",
        intake_status="error",
        handoff_status="complete",
    )
    assert await runtime.finalizer.retry_pending() == []
    assert seen == [session_id, session_id, session_id]


@pytest.mark.asyncio
async def test_finalization_intake_surfaces_terminal_failures(runtime: Any) -> None:
    class Intake:
        def reconcile_session(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def status(self, **_kwargs: Any) -> dict[str, Any]:
            return {"counts": {"error": 1, "candidateFailed": 2}}

    class Processor:
        async def drain_session(self, _session_id: str) -> None:
            return None

    class Provider:
        configured = True

    finalizer = SessionFinalizationService(
        runtime.database,
        runtime.sessions,
        Intake(),
        Processor(),
        Provider(),
    )
    receipt = await finalizer._finish_intake(
        "session-test",
        "finalization-test",
        enabled=True,
    )

    assert receipt["status"] == "error"
    assert receipt["errors"] == 1
    assert receipt["failedCandidates"] == 2
    assert "3 terminal memory intake failure" in receipt["error"]
