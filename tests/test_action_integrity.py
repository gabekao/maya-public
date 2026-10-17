from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from maya.action_integrity import (
    ACTION_CLAIM_CORRECTION,
    ActionClaimGuard,
    action_claim_kinds,
    classify_action_outcome,
    receipt_supports_claim,
)
from maya.agent import AgentRunner
from maya.contracts import ProviderEvent


def _assistant_text(events: list[ProviderEvent]) -> str:
    return "".join(
        str(event.data.get("text") or "")
        for event in events
        if event.type == "text_delta"
    )


class _Tools:
    def __init__(self, receipt_status: str):
        self.receipt_status = receipt_status

    def provider_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "maya_stage_change",
                    "description": "Stage a change.",
                    "parameters": {"type": "object"},
                },
            }
        ]

    async def execute(self, **values: Any) -> dict[str, Any]:
        return {
            "ok": True,
            "invocationId": "tool_1",
            "result": {
                "state": (
                    "staged" if self.receipt_status == "staged" else "rejected"
                )
            },
            "receipt": {
                "id": "receipt_1",
                "actionKind": "memory_create",
                "status": self.receipt_status,
            },
        }


class _UnmatchedClaimBrain:
    async def stream(self, *_: Any, **__: Any) -> AsyncIterator[ProviderEvent]:
        yield ProviderEvent(
            type="text_delta",
            data={"text": "I've staged that memory."},
        )
        yield ProviderEvent(type="complete", data={"finishReason": "stop"})


class _ToolClaimBrain:
    def __init__(self):
        self.round = 0

    async def stream(self, *_: Any, **__: Any) -> AsyncIterator[ProviderEvent]:
        if self.round == 0:
            self.round += 1
            yield ProviderEvent(
                type="text_delta",
                data={"text": "I've staged that memory."},
            )
            yield ProviderEvent(
                type="tool_call",
                data={
                    "toolCalls": [
                        {
                            "index": 0,
                            "id": "provider_call_1",
                            "type": "function",
                            "function": {
                                "name": "maya_stage_change",
                                "arguments": json.dumps(
                                    {
                                        "kind": "memory_create",
                                        "payload": {"content": "A bounded memory."},
                                        "rationale": "The user requested it.",
                                    }
                                ),
                            },
                        }
                    ]
                },
            )
            yield ProviderEvent(
                type="complete",
                data={"finishReason": "tool_calls"},
            )
            return
        yield ProviderEvent(
            type="text_delta",
            data={"text": "The tool round is finished."},
        )
        yield ProviderEvent(type="complete", data={"finishReason": "stop"})


@pytest.mark.asyncio
async def test_unmatched_action_claim_is_replaced_with_correction() -> None:
    events = [
        event
        async for event in AgentRunner(
            _UnmatchedClaimBrain(),
            _Tools("staged"),
        ).stream(
            [{"role": "user", "content": "Remember this."}],
            session_id="session_1",
        )
    ]

    text = _assistant_text(events)
    assert "I've staged that memory." not in text
    assert ACTION_CLAIM_CORRECTION in text


@pytest.mark.asyncio
async def test_successful_receipt_releases_buffered_action_claim() -> None:
    events = [
        event
        async for event in AgentRunner(
            _ToolClaimBrain(),
            _Tools("staged"),
        ).stream(
            [{"role": "user", "content": "Remember this."}],
            session_id="session_1",
        )
    ]

    text = _assistant_text(events)
    assert "I've staged that memory." in text
    assert ACTION_CLAIM_CORRECTION not in text
    complete = next(event for event in events if event.type == "complete")
    assert complete.data["actionReceiptIds"] == ["receipt_1"]


@pytest.mark.asyncio
async def test_rejected_domain_outcome_does_not_release_action_claim() -> None:
    outcome = classify_action_outcome(
        tool_name="maya_stage_change",
        arguments={"kind": "memory_create"},
        result={
            "state": "rejected",
            "revisionId": "revision_1",
            "error": "Duplicate memory",
        },
    )
    assert outcome.status == "failed"

    events = [
        event
        async for event in AgentRunner(
            _ToolClaimBrain(),
            _Tools("failed"),
        ).stream(
            [{"role": "user", "content": "Remember this."}],
            session_id="session_1",
        )
    ]

    text = _assistant_text(events)
    assert "I've staged that memory." not in text
    assert ACTION_CLAIM_CORRECTION in text
    assert "The tool round is finished." in text


def test_staged_receipt_must_match_claimed_action_kind() -> None:
    identity_receipt = {
        "id": "receipt_identity",
        "actionKind": "identity_patch",
        "status": "staged",
        "objectRefs": [{"kind": "revisionId", "id": "revision_identity123"}],
    }

    assert not receipt_supports_claim(
        "staged",
        "I've staged that memory.",
        identity_receipt,
    )
    assert receipt_supports_claim(
        "staged",
        "I've staged that identity change.",
        identity_receipt,
    )


def test_staged_receipt_does_not_authorize_saved_or_active_language() -> None:
    staged_memory_receipt = {
        "id": "receipt_memory",
        "actionKind": "memory_create",
        "status": "staged",
        "objectRefs": [{"kind": "revisionId", "id": "revision_memory123"}],
    }

    assert not receipt_supports_claim(
        "saved",
        "I've saved that memory.",
        staged_memory_receipt,
    )
    assert action_claim_kinds("I've updated the main prompt.") == {"changed"}
    assert action_claim_kinds("The revision is active now.") == {"activated"}


def test_claim_correction_preserves_following_multiline_text() -> None:
    guard = ActionClaimGuard()
    assert (
        guard.feed(
            "I've saved that memory.\n\n"
            "The duplicate proposal was left untouched."
        )
        == []
    )

    text = "".join(guard.finalize())
    assert ACTION_CLAIM_CORRECTION in text
    assert "The duplicate proposal was left untouched." in text
