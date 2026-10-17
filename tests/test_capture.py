from __future__ import annotations

import json

import httpx
import pytest

from maya.capture import FlightRecorder
from maya.cli import build_parser
from maya.config import Settings
from maya.providers.deepseek import DeepSeekBrainProvider


def _json_lines(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_flight_recorder_is_boot_scoped_and_retained_for_manual_deletion(
    tmp_path,
) -> None:
    root = tmp_path / "provider-captures"
    recorder = FlightRecorder(root, enabled=True)
    capture = recorder.begin_provider_request(
        session_id="session:test",
        operation_id="generation:test:round:0",
        provider="deepseek",
        model="deepseek-v4-flash",
        purpose="conversation",
        request={
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": "Sensitive local prompt."}],
        },
    )
    assert capture is not None

    capture.record_http_status(200)
    capture.record_sse_line('data: {"choices":[{"delta":{"content":"   "}}]}')
    capture.record_content("   ")
    capture.finish(
        outcome="contract_error",
        finish_reason="stop",
        validation={
            "contract": "spoken_delivery_v3",
            "valid": False,
            "code": "output_contract_invalid_json",
        },
    )
    recorder.record_event(
        session_id="session:test",
        stream="input-events",
        event={"type": "transcript.delta", "transcript": "Still speaking"},
    )

    manifest = json.loads(
        (recorder.boot_directory / "manifest.json").read_text(encoding="utf-8")
    )
    session_directory = recorder.boot_directory / "session_test"
    provider_directories = list((session_directory / "provider").iterdir())
    request = json.loads(
        (provider_directories[0] / "request.json").read_text(encoding="utf-8")
    )
    result = json.loads(
        (provider_directories[0] / "result.json").read_text(encoding="utf-8")
    )

    assert manifest["retention"] == "manual_deletion_only"
    assert manifest["containsSensitiveContent"] is True
    assert request["httpHeadersCaptured"] is False
    assert request["request"]["messages"][0]["content"] == "Sensitive local prompt."
    assert result["rawContent"] == "   "
    assert result["rawContentEmpty"] is False
    assert result["rawContentWhitespaceOnly"] is True
    assert result["validation"]["code"] == "output_contract_invalid_json"
    assert _json_lines(session_directory / "input-events.jsonl")[0]["event"][
        "transcript"
    ] == "Still speaking"
    assert recorder.boot_directory.exists()


def test_disabled_flight_recorder_writes_nothing(tmp_path) -> None:
    root = tmp_path / "provider-captures"
    recorder = FlightRecorder(root, enabled=False)

    assert (
        recorder.begin_provider_request(
            session_id="session-test",
            operation_id="operation-test",
            provider="deepseek",
            model="deepseek-v4-flash",
            purpose="conversation",
            request={},
        )
        is None
    )
    recorder.record_event(
        session_id="session-test",
        stream="path-events",
        event={"type": "response.start"},
    )

    assert root.exists() is False
    assert recorder.status()["enabled"] is False


def test_cli_exposes_explicit_provider_capture_boot_flag() -> None:
    args = build_parser().parse_args(
        ["serve", "--capture-provider-traffic"]
    )

    assert args.command == "serve"
    assert args.capture_provider_traffic is True


@pytest.mark.asyncio
async def test_deepseek_capture_preserves_raw_whitespace_contract_failure(
    tmp_path,
    monkeypatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = "\n".join(
            [
                'data: {"id":"deepseek-capture-test","choices":'
                '[{"delta":{"content":"   "},"finish_reason":"stop"}]}',
                'data: {"id":"deepseek-capture-test","choices":[],'
                '"usage":{"prompt_tokens":20,"completion_tokens":3}}',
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
    recorder = FlightRecorder(tmp_path / "captures", enabled=True)
    provider = DeepSeekBrainProvider(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        ),
        capture=recorder,
    )

    events = [
        event
        async for event in provider.stream(
            [{"role": "user", "content": "Speak."}],
            reasoning={"type": "disabled", "effort": None},
            usage_context={
                "session_id": "session-capture",
                "operation_id": "generation-capture:round:0",
                "purpose": "conversation",
            },
            output_contract="spoken_delivery_v3",
        )
    ]

    assert events[-1].type == "error"
    assert events[-1].data["code"] == "output_contract_invalid_json"
    provider_directory = next(
        (
            recorder.boot_directory
            / "session-capture"
            / "provider"
        ).iterdir()
    )
    result = json.loads(
        (provider_directory / "result.json").read_text(encoding="utf-8")
    )
    sse = _json_lines(provider_directory / "response.sse.jsonl")
    assert result["rawContent"] == "   "
    assert result["finishReason"] == "stop"
    assert result["rawContentWhitespaceOnly"] is True
    assert sse[0]["line"].startswith("data: ")
