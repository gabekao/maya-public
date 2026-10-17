from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from maya.api import create_app
from maya.config import Settings
from maya.providers.deepseek import (
    DeepSeekBackgroundReviewProvider,
    DeepSeekMaintenanceProvider,
)
from maya.runtime import (
    MEDITATION_CAPABILITY_ID,
    MEDITATION_CAPABILITY_VERSION,
    MaintenanceAuthorityError,
    Runtime,
)


def _production_settings(tmp_path, *, deepseek_key: str | None) -> Settings:
    return Settings(
        _env_file=None,
        state_dir=tmp_path / "state",
        brain_mode="glm",
        zai_api_key="test-zai-key",
        deepseek_api_key=deepseek_key,
        background_work_enabled=False,
        memory_embeddings_enabled=False,
        local_voice_enabled=False,
        web_dist=tmp_path / "missing-web-dist",
    )


def test_production_runtime_shares_one_deepseek_maintenance_authority(
    tmp_path,
) -> None:
    runtime = Runtime.create(
        _production_settings(tmp_path, deepseek_key="test-deepseek-key")
    )

    adapter = runtime.background.review_brain
    assert isinstance(runtime.maintenance_provider, DeepSeekMaintenanceProvider)
    assert isinstance(adapter, DeepSeekBackgroundReviewProvider)
    assert adapter.maintenance is runtime.maintenance_provider
    assert runtime.background.brain is adapter
    assert runtime.graph_mapper.brain is adapter
    assert runtime.intake_processor.provider is runtime.maintenance_provider
    assert runtime.finalizer.maintenance_provider is runtime.maintenance_provider
    assert runtime.meditation.provider is runtime.maintenance_provider

    authority = runtime.require_maintenance_authority()
    assert authority["authorized"] is True
    assert authority["provider"] == "deepseek"
    assert authority["violations"] == []
    assert {
        path["maintenanceMode"]
        for path in authority["paths"].values()
    } == {
        "intake",
        "handoff",
        "memory_review",
        "corpus_hygiene",
        "correction",
        "graph_mapping",
        "graph_adjudication",
        "meditation",
    }


def test_production_runtime_fails_closed_without_deepseek_maintenance(
    tmp_path,
) -> None:
    with pytest.raises(
        MaintenanceAuthorityError,
        match="deepseek_maintenance_not_configured",
    ):
        Runtime.create(_production_settings(tmp_path, deepseek_key=None))


def test_health_and_meditation_expose_versioned_backend_authority(
    tmp_path,
) -> None:
    settings = _production_settings(
        tmp_path,
        deepseek_key="test-deepseek-key",
    )
    with TestClient(create_app(settings)) as client:
        health = client.get("/api/health").json()
        background = client.get("/api/background").json()
        meditation = client.get("/api/meditation").json()

    assert health["backendStartedAt"] == meditation["backendStartedAt"]
    assert health["backendStartedAt"] == background["backendStartedAt"]
    datetime.fromisoformat(health["backendStartedAt"].replace("Z", "+00:00"))
    for payload in (health, background, meditation):
        assert payload["apiCapabilities"]["meditation"] == 1
        capability = payload["meditationCapability"]
        assert capability["id"] == MEDITATION_CAPABILITY_ID
        assert capability["version"] == MEDITATION_CAPABILITY_VERSION
        assert capability["backendStartedAt"] == payload["backendStartedAt"]
        assert capability["available"] is True
        assert capability["authority"]["authorized"] is True
        assert capability["authority"]["provider"] == "deepseek"


def test_run_endpoints_fail_closed_if_authority_drifts_after_startup(
    tmp_path,
) -> None:
    settings = _production_settings(
        tmp_path,
        deepseek_key="test-deepseek-key",
    )
    with TestClient(create_app(settings)) as client:
        runtime = client.app.state.runtime
        runtime.background.brain = runtime.brain
        before = runtime.database.scalar("SELECT COUNT(*) FROM background_runs")

        meditation = client.post("/api/meditation/run", json={"mode": "full"})
        background = client.post("/api/background/run", json={"kind": "all"})
        after = runtime.database.scalar("SELECT COUNT(*) FROM background_runs")

    for response in (meditation, background):
        assert response.status_code == 503
        body = response.json()
        assert body["accepted"] is False
        assert body["status"] == "maintenance_authority_unavailable"
        assert body["meditationCapability"]["available"] is False
        assert "corpusHygiene_uses_different_adapter" in (
            body["meditationCapability"]["authority"]["violations"]
        )
    assert after == before
