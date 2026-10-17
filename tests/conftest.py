from __future__ import annotations

from pathlib import Path

import pytest

from maya.config import Settings
from maya.runtime import Runtime


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        state_dir=tmp_path / "state",
        brain_mode="mock",
        local_voice_enabled=True,
        memory_intake_enabled=True,
        temporal_sessions_enabled=True,
        background_work_enabled=False,
        memory_embeddings_enabled=False,
        web_dist=tmp_path / "missing-web-dist",
    )


@pytest.fixture(autouse=True)
def synthetic_runtime_corpus(monkeypatch, request):
    """Legacy regression tests use synthetic records, including API-created runtimes."""
    if request.node.path.name == "test_public_demo.py":
        return
    original_create = Runtime.create

    def create_with_fixture(cls, settings):
        instance = original_create(settings)
        instance.legacy_import = instance.memories.import_legacy(
            Path(__file__).parent / "fixtures" / "synthetic-memories.json"
        )
        return instance

    monkeypatch.setattr(Runtime, "create", classmethod(create_with_fixture))


@pytest.fixture
def runtime(settings: Settings) -> Runtime:
    return Runtime.create(settings)
