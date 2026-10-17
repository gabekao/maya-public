from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from maya.contracts import ProviderEvent


def _start(runtime) -> dict[str, Any]:
    identity = runtime.identity.active()
    return runtime.sessions.start(identity["contentHash"])


def _create_memory(runtime) -> dict[str, Any]:
    memory_id = runtime.memories.create(
        kind="fact",
        subject="user",
        content="The synthetic catalog is stored in the blue wing.",
        importance="normal",
        confidence=1.0,
        confidence_basis="direct statement",
        source_refs=["test:provider-memory-authority"],
    )
    return next(
        memory
        for memory in runtime.memories.list("active")
        if memory["id"] == memory_id
    )


class _CaptureDefinitionsBrain:
    def __init__(self) -> None:
        self.tool_names: set[str] = set()

    async def stream(
        self,
        _messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        **_options: Any,
    ) -> AsyncIterator[ProviderEvent]:
        self.tool_names = {
            str(tool["function"]["name"])
            for tool in (tools or [])
        }
        yield ProviderEvent(type="complete", data={"finishReason": "stop"})


class _CallingBrain:
    def __init__(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> None:
        self.tool_name = tool_name
        self.arguments = arguments
        self.round = 0
        self.advertised_tools: set[str] = set()
        self.tool_result: dict[str, Any] | None = None

    async def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        **_options: Any,
    ) -> AsyncIterator[ProviderEvent]:
        self.advertised_tools = {
            str(tool["function"]["name"])
            for tool in (tools or [])
        }
        if self.round == 0:
            self.round += 1
            yield ProviderEvent(
                type="tool_call",
                data={
                    "toolCalls": [
                        {
                            "index": 0,
                            "id": f"call_{self.tool_name}",
                            "type": "function",
                            "function": {
                                "name": self.tool_name,
                                "arguments": json.dumps(self.arguments),
                            },
                        }
                    ]
                },
            )
            yield ProviderEvent(type="complete", data={"finishReason": "tool_calls"})
            return
        self.tool_result = json.loads(str(messages[-1]["content"]))
        yield ProviderEvent(type="complete", data={"finishReason": "stop"})


@pytest.mark.asyncio
async def test_conversation_providers_receive_scoped_tool_definitions(runtime) -> None:
    session = _start(runtime)
    glm_brain = _CaptureDefinitionsBrain()
    deepseek_brain = _CaptureDefinitionsBrain()
    runtime.conversation_agents["glm"].brain = glm_brain
    runtime.conversation_agents["deepseek"].brain = deepseek_brain

    for provider_name in ("glm", "deepseek"):
        async for _event in runtime.conversation_agents[provider_name].stream(
            [{"role": "user", "content": "What tools can you use?"}],
            session_id=session["id"],
        ):
            pass

    semantic_tools = {"maya_review_memory", "maya_stage_change"}
    read_only_memory_tools = {"maya_inspect", "maya_query_memory_graph"}
    assert glm_brain.tool_names.isdisjoint(semantic_tools)
    assert semantic_tools <= deepseek_brain.tool_names
    assert read_only_memory_tools <= glm_brain.tool_names
    assert read_only_memory_tools <= deepseek_brain.tool_names
    assert "maya_close_session" in glm_brain.tool_names

    inspected = await runtime.tools.execute(
        session_id=session["id"],
        provider_call_id="glm_inspect_tools",
        provider_name="glm",
        tool_name="maya_inspect",
        arguments={"domain": "tools"},
    )
    inspected_names = {
        str(definition["name"])
        for definition in inspected["result"]
    }
    assert inspected_names.isdisjoint(semantic_tools)
    assert read_only_memory_tools <= inspected_names


@pytest.mark.asyncio
async def test_glm_cannot_forge_semantic_memory_tool_execution(runtime) -> None:
    session = _start(runtime)
    memory = _create_memory(runtime)
    staged_before = len(runtime.revisions.list())
    brain = _CallingBrain(
        tool_name="maya_stage_change",
        arguments={
            "kind": "memory_create",
            "payload": {"content": "A memory GLM must not stage."},
            "rationale": "Exercise the provider authority boundary.",
        },
    )
    runtime.conversation_agents["glm"].brain = brain

    async for _event in runtime.conversation_agents["glm"].stream(
        [{"role": "user", "content": "Remember this."}],
        session_id=session["id"],
    ):
        pass

    assert "maya_stage_change" not in brain.advertised_tools
    assert brain.tool_result is not None
    assert brain.tool_result["ok"] is False
    assert (
        brain.tool_result["errorDetails"]["code"]
        == "provider_tool_not_authorized"
    )
    assert len(runtime.revisions.list()) == staged_before
    assert runtime.tools.invocations(session["id"]) == []

    blocked_review = await runtime.tools.execute(
        session_id=session["id"],
        provider_call_id="forged_glm_review",
        provider_name="glm",
        tool_name="maya_review_memory",
        arguments={
            "memory_id": memory["id"],
            "memory_version_id": memory["currentVersionId"],
            "review_state": "accepted",
            "rationale": "This provider is not authorized to adjudicate memory.",
        },
    )
    assert blocked_review["ok"] is False
    assert (
        blocked_review["errorDetails"]["code"]
        == "provider_tool_not_authorized"
    )
    current = next(
        item
        for item in runtime.memories.list("active")
        if item["id"] == memory["id"]
    )
    assert current["reviewState"] == "unreviewed"


@pytest.mark.asyncio
async def test_deepseek_can_execute_semantic_memory_review(runtime) -> None:
    session = _start(runtime)
    memory = _create_memory(runtime)
    brain = _CallingBrain(
        tool_name="maya_review_memory",
        arguments={
            "memory_id": memory["id"],
            "memory_version_id": memory["currentVersionId"],
            "review_state": "accepted",
            "rationale": "The cited direct statement supports this memory.",
        },
    )
    runtime.conversation_agents["deepseek"].brain = brain

    async for _event in runtime.conversation_agents["deepseek"].stream(
        [{"role": "user", "content": "Review that memory."}],
        session_id=session["id"],
    ):
        pass

    assert "maya_review_memory" in brain.advertised_tools
    assert brain.tool_result is not None
    assert brain.tool_result["ok"] is True
    current = next(
        item
        for item in runtime.memories.list("active")
        if item["id"] == memory["id"]
    )
    assert current["reviewState"] == "accepted"
    invocation = runtime.tools.invocations(session["id"])[0]
    assert invocation["toolName"] == "maya_review_memory"
    assert invocation["status"] == "complete"
