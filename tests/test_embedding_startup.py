from __future__ import annotations

from threading import Event
from typing import Any

from fastapi.testclient import TestClient

from maya.api import create_app
from maya.evi_clm import create_clm_app
from maya.runtime import Runtime


class EmbeddingPreloadSpy:
    def __init__(self) -> None:
        self.called = Event()
        self.calls = 0

    def preload(self) -> dict[str, Any]:
        self.calls += 1
        self.called.set()
        return {"outcome": "ready", "available": True}


def _install_preload_spy(runtime: Runtime) -> EmbeddingPreloadSpy:
    spy = EmbeddingPreloadSpy()
    runtime.embeddings = spy  # type: ignore[assignment]
    runtime.memories.set_embedding_service(spy)
    runtime.background.embeddings = spy
    return spy


def test_dashboard_startup_preloads_process_local_embeddings(
    settings,
    runtime: Runtime,
    monkeypatch,
) -> None:
    spy = _install_preload_spy(runtime)
    monkeypatch.setattr(
        Runtime,
        "create",
        classmethod(lambda cls, resolved_settings: runtime),
    )

    with TestClient(create_app(settings)):
        assert spy.called.wait(timeout=2)

    assert spy.calls == 1


def test_evi_startup_preloads_its_process_local_embeddings(
    settings,
    runtime: Runtime,
    monkeypatch,
) -> None:
    spy = _install_preload_spy(runtime)
    monkeypatch.setattr(
        Runtime,
        "create",
        classmethod(lambda cls, resolved_settings: runtime),
    )

    with TestClient(create_clm_app(settings)):
        assert spy.called.wait(timeout=2)

    assert spy.calls == 1
