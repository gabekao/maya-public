import json

import pytest
from fastapi.testclient import TestClient

from maya.api import create_app
from maya.config import Settings, default_state_dir
from maya.memory import MemoryService
from maya.runtime import Runtime


def test_original_environment_is_not_inherited(monkeypatch, tmp_path):
    monkeypatch.setenv("MAYA_STATE_DIR", str(tmp_path / "personal"))
    monkeypatch.setenv("MAYA_BRAIN_MODE", "deepseek")
    monkeypatch.setenv("MAYA_DEEPSEEK_API_KEY", "private-placeholder")
    settings = Settings(_env_file=None)
    assert settings.state_dir == default_state_dir()
    assert settings.state_dir.name in {"MayaPublicDemo", ".maya-public-demo"}
    assert settings.brain_mode == "mock"
    assert settings.deepseek_api_key is None
    assert settings.local_voice_sidecar_url == "http://127.0.0.1:8191"
    assert not settings.local_voice_enabled
    assert not settings.memory_embeddings_enabled
    assert not settings.background_work_enabled
    assert not settings.memory_intake_enabled
    assert not settings.temporal_sessions_enabled


def test_clean_start_has_no_memory_or_personality_and_never_auto_imports(monkeypatch, tmp_path):
    ledger = tmp_path / "unexpected-ledger.json"
    ledger.write_text('{"memoryLogs": []}', encoding="utf-8")
    monkeypatch.setattr(Settings, "legacy_memory_path", property(lambda self: ledger))

    def fail_if_imported(*args, **kwargs):
        raise AssertionError("Startup attempted to import a ledger")

    monkeypatch.setattr(MemoryService, "import_legacy", fail_if_imported)
    runtime = Runtime.create(Settings(_env_file=None, state_dir=tmp_path / "demo"))
    assert runtime.memories.list() == []
    assert runtime.legacy_import is None
    assert runtime.identity.active()["content"]["facets"] == []
    assert runtime.identity.active()["content"]["sourceRefs"] == ["synthetic:public-demo"]
    assert runtime.voice_profile["providerBinding"] is None
    assert "synthetic demonstration" in runtime.main_prompt.active()["content"]


def test_public_cli_uses_separate_port():
    from maya.cli import build_parser

    assert build_parser().parse_args(["serve"]).port == 8180


@pytest.mark.parametrize("brain", ["deepseek", "glm"])
def test_mock_routes_report_actual_provider_in_status_events_and_history(tmp_path, brain):
    settings = Settings(_env_file=None, state_dir=tmp_path / brain)
    with TestClient(create_app(settings)) as client:
        status = client.get("/api/status").json()["brain"]
        assert (status["provider"], status["model"]) == ("mock", "mock-maya")
        assert not status["webSearch"]["enabled"]
        assert not status["webSearch"]["providerHosted"]
        for choice in status["conversationChoices"]:
            assert choice["label"].startswith("Mock · ")
            assert (choice["provider"], choice["model"]) == ("mock", "mock-maya")
            assert not choice["hostedWebSearch"]
        session = client.post("/api/sessions", json={"conversation_brain": brain}).json()
        response = client.post(
            "/api/chat/stream", json={"session_id": session["id"], "message": "Hello demo"}
        )
        assert response.status_code == 200
        events = [json.loads(line.removeprefix("data: "))
                  for line in response.text.splitlines() if line.startswith("data: ")]
        turn = next(event["data"] for event in events if event["type"] == "assistant_turn")
        assert (turn["authorProvider"], turn["authorModel"]) == ("mock", "mock-maya")
        history = client.get(f"/api/sessions/{session['id']}").json()
        stored = next(turn for turn in history["turns"] if turn["role"] == "assistant")
        assert (stored["authorProvider"], stored["authorModel"]) == ("mock", "mock-maya")
