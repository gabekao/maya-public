from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

from maya.action_integrity import ActionClaimGuard
from maya.contracts import ProviderEvent
from maya.tools import ToolRegistry
from maya.util import new_id


class AgentRunner:
    """Runs the provider/tool loop while keeping tool plumbing out of chat clients."""

    def __init__(
        self,
        brain: Any,
        tools: ToolRegistry,
        max_tool_rounds: int = 6,
        *,
        provider_name: str = "glm",
    ):
        self.brain = brain
        self.tools = tools
        self.max_tool_rounds = max_tool_rounds
        self.provider_name = provider_name.strip().lower()

    async def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str,
        reasoning: dict[str, Any] | None = None,
        usage_purpose: str = "conversation",
        usage_operation_id: str | None = None,
        turn_id: str | None = None,
        generation_job_id: str | None = None,
        evi_call_id: str | None = None,
        user_turn_id: str | None = None,
        web_search: dict[str, Any] | None = None,
        allow_tools: bool = True,
        output_contract: str | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        working_messages = [dict(message) for message in messages]
        resolved_generation_job_id = generation_job_id
        resolved_evi_call_id = evi_call_id
        resolved_user_turn_id = user_turn_id or turn_id
        if usage_operation_id:
            if usage_purpose == "conversation" and resolved_generation_job_id is None:
                resolved_generation_job_id = usage_operation_id
            elif usage_purpose.startswith("evi_") and resolved_evi_call_id is None:
                resolved_evi_call_id = usage_operation_id
        # Z.ai documents Web Search in Chat as a hosted tool-only request. Keep
        # Maya's local function registry out of retrieval turns so "auto" tool
        # selection cannot silently prefer a local function over required search.
        enforced_output_contract = (
            output_contract
            if output_contract
            and getattr(self.brain, "supports_output_contracts", False)
            else None
        )
        definitions = []
        if not web_search and allow_tools and not enforced_output_contract:
            definitions = (
                self.tools.provider_definitions(provider_name=self.provider_name)
                if isinstance(self.tools, ToolRegistry)
                else self.tools.provider_definitions()
            )
        claim_guard = ActionClaimGuard()
        current_receipts: list[Mapping[str, Any]] = []
        has_streamed_text = False
        last_streamed_character = ""
        separate_next_text_round = False
        for round_no in range(self.max_tool_rounds + 1):
            calls: dict[int, dict[str, Any]] = {}
            round_text = ""
            round_reasoning = ""
            reasoning_active = False
            finish_reason: str | None = None
            provider_options: dict[str, Any] = {
                "tools": definitions or None,
                "reasoning": reasoning,
            }
            if getattr(self.brain, "supports_usage_context", False):
                operation_id = (
                    f"{usage_operation_id}:round:{round_no}" if usage_operation_id else None
                )
                provider_options["usage_context"] = {
                    "session_id": session_id,
                    "turn_id": resolved_user_turn_id,
                    "purpose": usage_purpose,
                    "operation_id": operation_id,
                }
            if web_search and getattr(self.brain, "supports_web_search", False):
                provider_options["web_search"] = web_search
            if enforced_output_contract:
                provider_options["output_contract"] = enforced_output_contract
            async for event in self.brain.stream(working_messages, **provider_options):
                if event.type == "reasoning_delta":
                    reasoning_text = str(event.data.get("text") or "")
                    round_reasoning += reasoning_text
                    if not reasoning_active:
                        reasoning_active = True
                        yield ProviderEvent(
                            type="reasoning_status",
                            data={"status": "active", "round": round_no},
                        )
                    yield ProviderEvent(
                        type="reasoning_delta",
                        data={"text": reasoning_text, "round": round_no},
                    )
                    continue
                if event.type == "tool_call":
                    if enforced_output_contract:
                        yield ProviderEvent(
                            type="error",
                            data={
                                "code": "output_contract_tool_call",
                                "message": (
                                    "The provider emitted a tool call during "
                                    "single-round contracted generation."
                                ),
                            },
                        )
                        return
                    self._merge_tool_calls(calls, event.data.get("toolCalls"))
                    continue
                if event.type == "complete":
                    finish_reason = str(event.data.get("finishReason") or "")
                    continue
                if event.type == "text_delta":
                    text = str(event.data.get("text") or "")
                    # The final provider round exists so the model can summarize after
                    # using its tool budget. Buffer its prose until we know whether it
                    # requested another call; promises attached to a blocked call must
                    # never reach the user.
                    tool_budget_exhausted = round_no >= self.max_tool_rounds
                    if separate_next_text_round and text:
                        if (
                            last_streamed_character
                            and not last_streamed_character.isspace()
                            and not text[0].isspace()
                        ):
                            text = "\n\n" + text
                        separate_next_text_round = False
                    if text:
                        round_text += text
                    if tool_budget_exhausted:
                        continue
                    if reasoning_active:
                        reasoning_active = False
                        yield ProviderEvent(
                            type="reasoning_status",
                            data={"status": "complete", "round": round_no},
                        )
                    for approved_text in claim_guard.feed(
                        text,
                        current_receipts,
                    ):
                        if approved_text:
                            has_streamed_text = True
                            last_streamed_character = approved_text[-1]
                        yield ProviderEvent(
                            type="text_delta",
                            data={"text": approved_text},
                        )
                    continue
                yield event

            if reasoning_active:
                yield ProviderEvent(
                    type="reasoning_status",
                    data={"status": "complete", "round": round_no},
                )
            if round_no >= self.max_tool_rounds and not calls and round_text:
                for approved_text in claim_guard.feed(
                    round_text,
                    current_receipts,
                ):
                    if approved_text:
                        has_streamed_text = True
                        last_streamed_character = approved_text[-1]
                    yield ProviderEvent(
                        type="text_delta",
                        data={"text": approved_text},
                    )
            for approved_text in claim_guard.finish_round(current_receipts):
                if approved_text:
                    has_streamed_text = True
                    last_streamed_character = approved_text[-1]
                yield ProviderEvent(
                    type="text_delta",
                    data={"text": approved_text},
                )
            if not calls:
                for approved_text in claim_guard.release(
                    current_receipts,
                    final=True,
                ):
                    if approved_text:
                        has_streamed_text = True
                        last_streamed_character = approved_text[-1]
                    yield ProviderEvent(
                        type="text_delta",
                        data={"text": approved_text},
                    )
                yield ProviderEvent(
                    type="complete",
                    data={
                        "finishReason": finish_reason or "stop",
                        "actionReceiptIds": [
                            str(receipt.get("id"))
                            for receipt in current_receipts
                            if receipt.get("id")
                        ],
                    },
                )
                return
            if round_no >= self.max_tool_rounds:
                for approved_text in claim_guard.release(
                    current_receipts,
                    final=True,
                ):
                    if approved_text:
                        has_streamed_text = True
                        last_streamed_character = approved_text[-1]
                    yield ProviderEvent(
                        type="text_delta",
                        data={"text": approved_text},
                    )
                limit_message = (
                    "I reached this turn's bounded tool-call limit before that call "
                    "could execute. I did not perform or stage the requested action. "
                    "Start a new turn if you want me to continue from the completed "
                    "receipts."
                )
                if (
                    has_streamed_text
                    and last_streamed_character
                    and not last_streamed_character.isspace()
                ):
                    limit_message = "\n\n" + limit_message
                yield ProviderEvent(
                    type="text_delta",
                    data={"text": limit_message},
                )
                yield ProviderEvent(
                    type="complete",
                    data={
                        "finishReason": "tool_round_limit",
                        "toolRoundLimitReached": True,
                        "actionReceiptIds": [
                            str(receipt.get("id"))
                            for receipt in current_receipts
                            if receipt.get("id")
                        ],
                    },
                )
                return

            assistant_calls = [calls[index] for index in sorted(calls)]
            for call in assistant_calls:
                if not call.get("id"):
                    call["id"] = new_id("provider-call")
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": round_text or None,
                "tool_calls": assistant_calls,
            }
            if round_reasoning:
                assistant_message["reasoning_content"] = round_reasoning
            working_messages.append(assistant_message)
            for call in assistant_calls:
                function = call["function"]
                tool_name = str(function.get("name") or "")
                provider_call_id = str(call["id"])
                try:
                    raw_arguments = function.get("arguments") or "{}"
                    arguments = (
                        raw_arguments
                        if isinstance(raw_arguments, dict)
                        else json.loads(str(raw_arguments))
                    )
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must decode to an object.")
                except (TypeError, ValueError, json.JSONDecodeError) as error:
                    result = {"ok": False, "error": f"Invalid tool arguments: {error}"}
                else:
                    yield ProviderEvent(
                        type="tool_status",
                        data={
                            "status": "running",
                            "toolName": tool_name,
                            "providerCallId": provider_call_id,
                        },
                    )
                    result = await self.tools.execute(
                        session_id=session_id,
                        provider_call_id=provider_call_id,
                        tool_name=tool_name,
                        arguments=arguments,
                        **(
                            {"provider_name": self.provider_name}
                            if isinstance(self.tools, ToolRegistry)
                            else {}
                        ),
                        generation_job_id=resolved_generation_job_id,
                        evi_call_id=resolved_evi_call_id,
                        user_turn_id=resolved_user_turn_id,
                    )
                receipt = result.get("receipt")
                if isinstance(receipt, Mapping):
                    current_receipts.append(receipt)
                yield ProviderEvent(
                    type="tool_status",
                    data={
                        "status": "complete" if result.get("ok") else "error",
                        "toolName": tool_name,
                        "providerCallId": provider_call_id,
                        "receiptId": (receipt.get("id") if isinstance(receipt, Mapping) else None),
                        "actionStatus": (
                            receipt.get("status") if isinstance(receipt, Mapping) else None
                        ),
                    },
                )
                for approved_text in claim_guard.release(current_receipts):
                    if approved_text:
                        has_streamed_text = True
                        last_streamed_character = approved_text[-1]
                    yield ProviderEvent(
                        type="text_delta",
                        data={"text": approved_text},
                    )
                remaining_tool_rounds = max(
                    0,
                    self.max_tool_rounds - round_no - 1,
                )
                model_result = {
                    **result,
                    "toolRoundBudget": {
                        "completed": round_no + 1,
                        "maximum": self.max_tool_rounds,
                        "remaining": remaining_tool_rounds,
                        "instruction": (
                            "No tool-call rounds remain in this turn. Do not request "
                            "or promise another tool action; report completed and failed "
                            "receipts accurately."
                            if remaining_tool_rounds == 0
                            else "Use remaining rounds deliberately. Never resend an "
                            "action receipt whose status is staged or completed."
                        ),
                    },
                }
                working_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": provider_call_id,
                        "name": tool_name,
                        "content": json.dumps(
                            model_result,
                            ensure_ascii=False,
                            default=str,
                        ),
                    }
                )
            separate_next_text_round = has_streamed_text

    @staticmethod
    def _merge_tool_calls(
        accumulated: dict[int, dict[str, Any]],
        fragments: Any,
    ) -> None:
        if not isinstance(fragments, list):
            return
        for fallback_index, fragment in enumerate(fragments):
            if not isinstance(fragment, dict):
                continue
            index = int(fragment.get("index", fallback_index))
            current = accumulated.setdefault(
                index,
                {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if fragment.get("id"):
                current["id"] = str(fragment["id"])
            if fragment.get("type"):
                current["type"] = str(fragment["type"])
            function = fragment.get("function")
            if not isinstance(function, dict):
                continue
            if function.get("name"):
                current["function"]["name"] += str(function["name"])
            arguments = function.get("arguments")
            if isinstance(arguments, dict):
                current["function"]["arguments"] = arguments
            elif arguments is not None:
                existing = current["function"].get("arguments")
                if isinstance(existing, dict):
                    current["function"]["arguments"] = arguments
                else:
                    current["function"]["arguments"] = str(existing or "") + str(arguments)
