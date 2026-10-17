from __future__ import annotations

import json

import httpx
import pytest

from maya.agent import AgentRunner
from maya.config import Settings
from maya.contracts import ProviderEvent
from maya.delivery import DeliveryEnvelopeParser
from maya.providers.brain import BrainProviderError, GLMBrainProvider
from maya.providers.deepseek import (
    DeepSeekBrainProvider,
    DeepSeekGatewayError,
    _contracted_output,
    _contracted_output_result,
)


@pytest.mark.asyncio
async def test_glm_turn_reasoning_and_tool_continuity_payload(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        body = "\n".join(
            [
                'data: {"choices":[{"delta":{"reasoning_content":"hidden"},'
                '"finish_reason":null}]}',
                'data: {"choices":[{"delta":{"content":"Answer."},'
                '"finish_reason":"stop"}]}',
                "data: [DONE]",
                "",
            ]
        )
        return httpx.Response(
            200,
            text=body,
            headers={"Content-Type": "text/event-stream"},
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.brain.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = GLMBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            zai_api_key="test-zai-key",
        )
    )
    events = [
        event
        async for event in provider.stream(
            [{"role": "user", "content": "Analyze this."}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "inspect",
                        "description": "Inspect.",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            reasoning={"type": "enabled", "effort": "high"},
        )
    ]

    assert captured["model"] == "glm-5.2"
    assert captured["thinking"] == {
        "type": "enabled",
        "clear_thinking": False,
    }
    assert captured["reasoning_effort"] == "high"
    assert captured["tool_stream"] is True
    assert [event.type for event in events] == [
        "reasoning_delta",
        "text_delta",
        "complete",
    ]


@pytest.mark.asyncio
async def test_deepseek_conversation_stream_preserves_reasoning_tools_and_usage(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        body = "\n".join(
            [
                'data: {"id":"deepseek-request-1","model":"deepseek-v4-flash",'
                '"choices":[{"delta":{"reasoning_content":"Compare."},'
                '"finish_reason":null}]}',
                'data: {"id":"deepseek-request-1","model":"deepseek-v4-flash",'
                '"choices":[{"delta":{"content":"DeepSeek answer."},'
                '"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":12,"completion_tokens":3}}',
                "data: [DONE]",
                "",
            ]
        )
        return httpx.Response(
            200,
            text=body,
            headers={"Content-Type": "text/event-stream"},
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = DeepSeekBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        )
    )
    events = [
        event
        async for event in provider.stream(
            [{"role": "user", "content": "Compare this."}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "inspect",
                        "description": "Inspect.",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            reasoning={"type": "enabled", "effort": "high"},
        )
    ]

    assert captured["model"] == "deepseek-v4-flash"
    assert captured["thinking"] == {"type": "enabled"}
    assert captured["stream_options"] == {"include_usage": True}
    assert captured["tools"][0]["function"]["name"] == "inspect"
    assert [event.type for event in events] == [
        "reasoning_delta",
        "text_delta",
        "complete",
        "usage",
    ]


@pytest.mark.asyncio
async def test_deepseek_spoken_json_contract_is_validated_and_adapted(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict = {}
    authored = json.dumps(
        {
            "deliveryPlan": {
                "stance": "warm",
                "pace": "measured",
                "energy": 2,
                "warmth": 4,
                "tension": 1,
                "pauses": "deliberate",
            },
            "text": "I hear the distinction you're making.",
        },
        separators=(",", ":"),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        midpoint = len(authored) // 2
        body = "\n".join(
            [
                "data: "
                + json.dumps(
                    {
                        "id": "deepseek-structured-1",
                        "choices": [
                            {
                                "delta": {"reasoning_content": "Choose delivery."},
                                "finish_reason": None,
                            }
                        ],
                    }
                ),
                "data: "
                + json.dumps(
                    {
                        "id": "deepseek-structured-1",
                        "choices": [
                            {
                                "delta": {"content": authored[:midpoint]},
                                "finish_reason": None,
                            }
                        ],
                    }
                ),
                "data: "
                + json.dumps(
                    {
                        "id": "deepseek-structured-1",
                        "choices": [
                            {
                                "delta": {"content": authored[midpoint:]},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 30},
                    }
                ),
                "data: [DONE]",
                "",
            ]
        )
        return httpx.Response(
            200,
            text=body,
            headers={"Content-Type": "text/event-stream"},
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = DeepSeekBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        )
    )

    events = [
        event
        async for event in provider.stream(
            [
                {
                    "role": "system",
                    "content": (
                        "HARD_GOVERNANCE\nKeep this.\n\n"
                        "LOCAL_VOICE_DELIVERY_CONTROL\n"
                        "Start with <MAYA_DELIVERY_V3>."
                    ),
                },
                {
                    "role": "system",
                    "content": (
                        "AUDIBLE_CONTENT_GATE\n"
                        "The first characters must be <MAYA_DELIVERY_V3>."
                    ),
                },
                {"role": "user", "content": "Say this aloud."},
            ],
            reasoning={"type": "enabled", "effort": "high"},
            output_contract="spoken_delivery_v3",
        )
    ]

    assert captured["response_format"] == {"type": "json_object"}
    assert captured["temperature"] == 0.0
    assert captured["max_tokens"] == 2048
    contract_message = captured["messages"][-2]
    assert contract_message["role"] == "system"
    assert contract_message["content"].startswith(
        "DEEPSEEK_SPOKEN_JSON_CONTRACT_V2"
    )
    assert "A blank or whitespace-only response is invalid." in (
        contract_message["content"]
    )
    serialized_messages = json.dumps(captured["messages"])
    assert "LOCAL_VOICE_DELIVERY_CONTROL" not in serialized_messages
    assert "AUDIBLE_CONTENT_GATE" not in serialized_messages
    assert "SPOKEN_ENVELOPE_CONTRACT_RETRY" not in serialized_messages
    assert "HARD_GOVERNANCE" in serialized_messages
    assert [event.type for event in events] == [
        "reasoning_delta",
        "usage",
        "text_delta",
        "complete",
    ]
    parser = DeliveryEnvelopeParser(require_envelope=True)
    visible = parser.feed(events[-2].data["text"]) + parser.finish()
    assert visible == "I hear the distinction you're making."
    assert parser.output_contract_invalid is False
    assert parser.delivery_plan_authored is True
    assert parser.plan.stance == "warm"
    assert parser.plan.pauses == "deliberate"


@pytest.mark.asyncio
async def test_deepseek_spoken_stream_contract_forwards_text_without_json_mode(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict = {}
    header = (
        '<MAYA_DELIVERY_V3>{"stance":"warm","pace":"measured","energy":2,'
        '"warmth":4,"tension":1,"pauses":"deliberate"}</MAYA_DELIVERY_V3>'
    )
    deltas = [
        header[:47],
        header[47:] + "First clause.",
        " ",
        "Second clause.",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        lines = [
            "data: "
            + json.dumps(
                {
                    "id": "deepseek-stream-1",
                    "choices": [
                        {
                            "delta": {"reasoning_content": "Choose delivery."},
                            "finish_reason": None,
                        }
                    ],
                }
            )
        ]
        for index, delta in enumerate(deltas):
            terminal = index == len(deltas) - 1
            event: dict = {
                "id": "deepseek-stream-1",
                "choices": [
                    {
                        "delta": {"content": delta},
                        "finish_reason": "stop" if terminal else None,
                    }
                ],
            }
            if terminal:
                event["usage"] = {"prompt_tokens": 20, "completion_tokens": 30}
            lines.append("data: " + json.dumps(event))
        lines.extend(("data: [DONE]", ""))
        return httpx.Response(
            200,
            text="\n".join(lines),
            headers={"Content-Type": "text/event-stream"},
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = DeepSeekBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        )
    )

    events = [
        event
        async for event in provider.stream(
            [
                {
                    "role": "system",
                    "content": (
                        "HARD_GOVERNANCE\nKeep this.\n\n"
                        "LOCAL_VOICE_DELIVERY_CONTROL\nLegacy prompt."
                    ),
                },
                {
                    "role": "system",
                    "content": "AUDIBLE_CONTENT_GATE\nLegacy gate.",
                },
                {"role": "user", "content": "Say this aloud."},
            ],
            reasoning={"type": "enabled", "effort": "high"},
            output_contract="spoken_delivery_stream_v1",
        )
    ]

    assert "response_format" not in captured
    assert "max_tokens" not in captured
    assert captured["stream"] is True
    assert captured["temperature"] == 0.0
    contract_message = captured["messages"][-2]
    assert contract_message["content"].startswith(
        "DEEPSEEK_SPOKEN_DELIVERY_STREAM_V1"
    )
    serialized_messages = json.dumps(captured["messages"])
    assert "LOCAL_VOICE_DELIVERY_CONTROL" not in serialized_messages
    assert "AUDIBLE_CONTENT_GATE" not in serialized_messages
    assert "HARD_GOVERNANCE" in serialized_messages
    assert [event.type for event in events] == [
        "reasoning_delta",
        "text_delta",
        "text_delta",
        "text_delta",
        "text_delta",
        "complete",
        "usage",
    ]
    assert [event.data["text"] for event in events if event.type == "text_delta"] == deltas

    parser = DeliveryEnvelopeParser()
    visible = "".join(
        parser.feed(event.data["text"])
        for event in events
        if event.type == "text_delta"
    )
    visible += parser.finish()
    assert visible == "First clause. Second clause."
    assert parser.delivery_plan_source == "deepseek"
    assert parser.deepseek_header_valid is True


@pytest.mark.parametrize(
    ("raw", "expected_text", "expected_repair"),
    [
        (
            """```json
{"deliveryPlan":{"stance":"neutral","pace":"natural","energy":2,
"warmth":2,"tension":1,"pauses":"natural"},"text":"Fenced words."}
```""",
            "Fenced words.",
            "markdown_json_fence",
        ),
        (
            """{"deliveryPlan":{"stance":"neutral","pace":"natural","energy":2,
"warmth":2,"tension":1,"pauses":"natural",},"text":"Trailing comma.",}""",
            "Trailing comma.",
            "trailing_json_comma",
        ),
        (
            """          {"stance":"neutral","pace":"natural","energy":2,
"warmth":2,"tension":1,"pauses":"natural"}</MAYA_DELIVERY_V3>
Recovered captured answer.""",
            "Recovered captured answer.",
            "legacy_delivery_envelope",
        ),
        (
            """Provider preamble that must not escape.
{"deliveryPlan":{"stance":"neutral","pace":"natural","energy":2,
"warmth":2,"tension":1,"pauses":"natural"},"text":"Object only."}
Provider suffix that must not escape.""",
            "Object only.",
            "isolated_json_object",
        ),
        (
            """{"deliveryPlan":{"stance":"neutral","pace":"natural","energy":2,
"warmth":2,"tension":1,"pauses":"natural"},
"text":"Wait<MAYA_BREAK kind="beat"/>now."}""",
            "Waitnow.",
            "unescaped_maya_break_quotes",
        ),
    ],
)
def test_deepseek_structured_contract_repairs_predictable_json_failures(
    raw: str,
    expected_text: str,
    expected_repair: str,
) -> None:
    contracted, repair_kind = _contracted_output_result(
        "spoken_delivery_v3",
        raw,
    )
    parser = DeliveryEnvelopeParser(require_envelope=True)

    visible = parser.feed(contracted) + parser.finish()

    assert visible == expected_text
    assert repair_kind == expected_repair
    assert parser.output_contract_invalid is False
    assert parser.delivery_plan_authored is True


def test_deepseek_structured_contract_does_not_invent_whitespace_only_output() -> None:
    with pytest.raises(DeepSeekGatewayError) as error:
        _contracted_output("spoken_delivery_v3", " " * 216)

    assert error.value.code == "output_contract_invalid_json"


def test_deepseek_structured_contract_does_not_repair_arbitrary_quotes() -> None:
    raw = """{"deliveryPlan":{"stance":"neutral","pace":"natural","energy":2,
"warmth":2,"tension":1,"pauses":"natural"},
"text":"This "ordinary quote" remains invalid."}"""

    with pytest.raises(DeepSeekGatewayError) as error:
        _contracted_output("spoken_delivery_v3", raw)

    assert error.value.code == "output_contract_invalid_json"


def test_deepseek_structured_break_quote_repair_is_bounded() -> None:
    controls = '<MAYA_BREAK kind="micro"/>' * 7
    raw = (
        '{"deliveryPlan":{"stance":"neutral","pace":"natural","energy":2,'
        '"warmth":2,"tension":1,"pauses":"natural"},"text":"'
        + controls
        + '"}'
    )

    with pytest.raises(DeepSeekGatewayError) as error:
        _contracted_output("spoken_delivery_v3", raw)

    assert error.value.code == "output_contract_invalid_json"


def test_deepseek_bridge_uses_the_same_predictable_json_repair() -> None:
    raw = """```json
{"kind":"reflect","text":"Okay.","deliveryPlan":{
"stance":"neutral","pace":"natural","energy":2,
"warmth":2,"tension":1,"pauses":"natural",},}
```"""

    contracted, repair_kind = _contracted_output_result(
        "voice_bridge_v1",
        raw,
    )

    assert json.loads(contracted) == {
        "kind": "reflect",
        "text": "Okay.",
        "deliveryPlan": {
            "stance": "neutral",
            "pace": "natural",
            "energy": 2,
            "warmth": 2,
            "tension": 1,
            "pauses": "natural",
        },
    }
    assert repair_kind == "markdown_json_fence"


def test_deepseek_structured_contract_rejects_extra_or_invalid_fields() -> None:
    valid_plan = {
        "stance": "neutral",
        "pace": "natural",
        "energy": 2,
        "warmth": 2,
        "tension": 1,
        "pauses": "natural",
    }

    with pytest.raises(DeepSeekGatewayError) as spoken_error:
        _contracted_output(
            "spoken_delivery_v3",
            json.dumps(
                {
                    "deliveryPlan": valid_plan,
                    "text": "Audible words.",
                    "analysis": "must not escape",
                }
            ),
        )
    assert spoken_error.value.code == "spoken_output_contract_invalid"

    invalid_bridge_plan = dict(valid_plan)
    invalid_bridge_plan["energy"] = True
    with pytest.raises(DeepSeekGatewayError) as bridge_error:
        _contracted_output(
            "voice_bridge_v1",
            json.dumps(
                {
                    "kind": "reflect",
                    "text": "I hear you.",
                    "deliveryPlan": invalid_bridge_plan,
                }
            ),
        )
    assert bridge_error.value.code == "voice_bridge_contract_invalid"


@pytest.mark.asyncio
async def test_agent_runner_disables_tools_for_provider_output_contracts() -> None:
    captured: dict = {}

    class Brain:
        supports_output_contracts = True

        async def stream(self, messages, **options):
            captured["messages"] = messages
            captured.update(options)
            yield ProviderEvent(type="text_delta", data={"text": "contracted"})
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    class Tools:
        def provider_definitions(self):
            return [{"type": "function", "function": {"name": "should_not_run"}}]

    events = [
        event
        async for event in AgentRunner(Brain(), Tools()).stream(
            [{"role": "user", "content": "Speak."}],
            session_id="session-test",
            output_contract="spoken_delivery_v3",
        )
    ]

    assert captured["tools"] is None
    assert captured["output_contract"] == "spoken_delivery_v3"
    assert [event.type for event in events] == ["text_delta", "complete"]


@pytest.mark.asyncio
async def test_agent_runner_never_round_trips_a_contracted_tool_call() -> None:
    class Brain:
        supports_output_contracts = True

        def __init__(self):
            self.calls = 0

        async def stream(self, messages, **_options):
            del messages
            self.calls += 1
            yield ProviderEvent(
                type="tool_call",
                data={
                    "toolCalls": [
                        {
                            "index": 0,
                            "id": "unexpected",
                            "name": "inspect",
                            "arguments": "{}",
                        }
                    ]
                },
            )
            yield ProviderEvent(type="complete", data={"finishReason": "tool_calls"})

    class Tools:
        def provider_definitions(self):
            return [{"type": "function", "function": {"name": "inspect"}}]

    brain = Brain()
    events = [
        event
        async for event in AgentRunner(brain, Tools()).stream(
            [{"role": "user", "content": "Speak once."}],
            session_id="session-test",
            output_contract="spoken_delivery_stream_v1",
        )
    ]

    assert brain.calls == 1
    assert [event.type for event in events] == ["error"]
    assert events[0].data["code"] == "output_contract_tool_call"


@pytest.mark.asyncio
async def test_glm_web_search_is_provider_hosted_and_streams_sources(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        body = "\n".join(
            [
                'data: {"web_search":[{"refer":"ref_1","title":"Release",'
                '"link":"https://example.com/release","content":"Current."}],'
                '"choices":[{"delta":{"content":"See [ref_1]."},'
                '"finish_reason":"stop"}]}',
                "data: [DONE]",
                "",
            ]
        )
        return httpx.Response(
            200,
            text=body,
            headers={"Content-Type": "text/event-stream"},
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.brain.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = GLMBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            zai_api_key="test-zai-key",
        )
    )
    events = [
        event
        async for event in provider.stream(
            [{"role": "user", "content": "What is the latest release?"}],
            web_search={
                "enable": True,
                "search_engine": "search-prime",
                "search_result": True,
            },
        )
    ]

    assert captured["tools"] == [
        {
            "type": "web_search",
            "web_search": {
                "enable": True,
                "search_engine": "search-prime",
                "search_result": True,
            },
        }
    ]
    assert "tool_stream" not in captured
    assert [event.type for event in events] == [
        "web_search_results",
        "text_delta",
        "complete",
    ]
    assert events[0].data["results"][0]["refer"] == "ref_1"


@pytest.mark.asyncio
async def test_glm_json_accepts_fences_and_classifies_empty_output(
    tmp_path,
    monkeypatch,
) -> None:
    responses = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"entities": [], "edges": []}\n```'
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning_content": "The model used its output budget.",
                        },
                        "finish_reason": "length",
                    }
                ]
            },
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(responses))

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.brain.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = GLMBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            zai_api_key="test-zai-key",
        )
    )

    decoded = await provider.complete_json(
        [{"role": "user", "content": "Return mapping JSON."}]
    )
    assert decoded == {"entities": [], "edges": []}

    with pytest.raises(BrainProviderError) as caught:
        await provider.complete_json(
            [{"role": "user", "content": "Return mapping JSON."}]
        )
    assert caught.value.code == "provider_invalid_json"
    assert "finish reason: length" in str(caught.value)
    assert "reasoning was present" in str(caught.value)


@pytest.mark.asyncio
async def test_glm_json_streams_transport_but_returns_one_complete_object(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        assert request.headers["accept"] == "text/event-stream"
        body = "\n".join(
            [
                'data: {"id":"request-1","model":"glm-5.2",'
                '"choices":[{"delta":{"reasoning_content":"working"},'
                '"finish_reason":null}]}',
                'data: {"id":"request-1","model":"glm-5.2",'
                '"choices":[{"delta":{"content":"{\\"entities\\":"},'
                '"finish_reason":null}]}',
                'data: {"id":"request-1","model":"glm-5.2",'
                '"choices":[{"delta":{"content":"[]}"},'
                '"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":10,"completion_tokens":4,'
                '"total_tokens":14}}',
                "data: [DONE]",
                "",
            ]
        )
        return httpx.Response(
            200,
            text=body,
            headers={"Content-Type": "text/event-stream"},
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.brain.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = GLMBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            zai_api_key="test-zai-key",
        )
    )

    decoded = await provider.complete_json(
        [{"role": "user", "content": "Return mapping JSON."}],
        reasoning={"type": "enabled"},
        request_timeout_seconds=900,
        stream_response=True,
    )

    assert captured["stream"] is True
    assert captured["response_format"] == {"type": "json_object"}
    assert decoded == {"entities": []}


@pytest.mark.asyncio
async def test_glm_json_classifies_empty_transport_timeout(
    tmp_path,
    monkeypatch,
    caplog,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.brain.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = GLMBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            zai_api_key="test-zai-key",
        )
    )

    with pytest.raises(BrainProviderError) as caught:
        await provider.complete_json(
            [{"role": "user", "content": "Return mapping JSON."}],
            request_timeout_seconds=900,
        )
    assert caught.value.code == "provider_timeout"
    assert "ReadTimeout" in str(caught.value)
    diagnostics = json.loads(caplog.records[-1].message.split("diagnostics=", 1)[1])
    assert diagnostics["exceptionChain"] == [
        {
            "message": "",
            "module": "httpx",
            "type": "ReadTimeout",
        }
    ]
    assert diagnostics["host"] == "api.z.ai"
    assert diagnostics["path"] == "/api/paas/v4/chat/completions"
    assert diagnostics["responseHeadersReceived"] is False
    assert diagnostics["responseBytesReceived"] == 0
    assert diagnostics["responseStatus"] is None
    assert diagnostics["streaming"] is False
    assert diagnostics["timeoutSeconds"] == 900


@pytest.mark.asyncio
async def test_glm_json_logs_response_and_nested_cause_on_transport_read_failure(
    tmp_path,
    monkeypatch,
    caplog,
) -> None:
    class FailingResponseStream(httpx.AsyncByteStream):
        def __init__(self, request: httpx.Request):
            self.request = request

        async def __aiter__(self):
            try:
                raise ConnectionResetError(10054, "Connection reset by peer")
            except ConnectionResetError as cause:
                raise httpx.ReadError("", request=self.request) from cause
            yield b""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"x-request-id": "provider-request-123"},
            stream=FailingResponseStream(request),
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.brain.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    provider = GLMBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            zai_api_key="test-zai-key",
        )
    )

    with pytest.raises(BrainProviderError) as caught:
        await provider.complete_json(
            [{"role": "user", "content": "sensitive prompt text"}],
            usage_context={
                "mapping_run_id": "mapping-run-123",
                "operation_id": "mapping-operation-123",
                "purpose": "memory_graph_mapping",
            },
            reasoning={"type": "enabled"},
            request_timeout_seconds=900,
        )

    assert caught.value.code == "provider_network"
    assert str(caught.value) == "ReadError"
    log_message = caplog.records[-1].message
    assert "sensitive prompt text" not in log_message
    diagnostics = json.loads(log_message.split("diagnostics=", 1)[1])
    assert diagnostics["exceptionChain"][0] == {
        "message": "",
        "module": "httpx",
        "type": "ReadError",
    }
    assert diagnostics["exceptionChain"][1]["module"] == "builtins"
    assert diagnostics["exceptionChain"][1]["type"] == "ConnectionResetError"
    assert "10054" in diagnostics["exceptionChain"][1]["message"]
    assert "Connection reset by peer" in diagnostics["exceptionChain"][1]["message"]
    assert diagnostics["mappingRunId"] == "mapping-run-123"
    assert diagnostics["operationId"] == "mapping-operation-123"
    assert diagnostics["providerRequestId"] == "provider-request-123"
    assert diagnostics["providerRequestIdHeader"] == "x-request-id"
    assert diagnostics["purpose"] == "memory_graph_mapping"
    assert diagnostics["responseBytesReceived"] == 0
    assert diagnostics["responseHeadersReceived"] is True
    assert diagnostics["responseStatus"] == 200
    assert diagnostics["thinkingType"] == "enabled"
