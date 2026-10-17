from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from maya.api import create_app, is_same_origin_websocket_request
from maya.cli import build_parser
from maya.config import Settings


def test_dashboard_defaults_to_loopback_and_keeps_direct_lan_fallback(
    tmp_path,
) -> None:
    default = Settings(
        _env_file=None,
        state_dir=tmp_path / "default-state",
        brain_mode="mock",
        background_work_enabled=False,
        memory_embeddings_enabled=False,
        web_dist=tmp_path / "missing-web-dist",
    )
    direct_lan = Settings(
        _env_file=None,
        state_dir=tmp_path / "lan-state",
        dashboard_host="0.0.0.0",
        brain_mode="mock",
        background_work_enabled=False,
        memory_embeddings_enabled=False,
        web_dist=tmp_path / "missing-web-dist",
    )

    assert default.dashboard_host == "127.0.0.1"
    assert direct_lan.dashboard_host == "0.0.0.0"

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            state_dir=tmp_path / "invalid-state",
            dashboard_host="192.0.2.20",
        )


def test_cli_accepts_only_lan_or_loopback_dashboard_bindings() -> None:
    parser = build_parser()

    assert parser.parse_args(["serve"]).host is None
    assert parser.parse_args(["serve", "--host", "0.0.0.0"]).host == "0.0.0.0"
    assert parser.parse_args(["serve", "--host", "127.0.0.1"]).host == "127.0.0.1"

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--host", "192.0.2.20"])


@pytest.mark.parametrize(
    ("origin", "host"),
    [
        ("http://127.0.0.1:8000", "127.0.0.1:8000"),
        ("http://192.0.2.80:8000", "192.0.2.80:8000"),
        ("https://maya.home", "maya.home"),
        ("https://MAYA.HOME", "maya.home"),
    ],
)
def test_voice_websocket_accepts_exact_same_origin_hosts(
    origin: str,
    host: str,
) -> None:
    assert is_same_origin_websocket_request(origin, host) is True


@pytest.mark.parametrize(
    ("origin", "host"),
    [
        (None, "192.0.2.80:8000"),
        ("http://192.0.2.80:8000", None),
        ("ftp://192.0.2.80:8000", "192.0.2.80:8000"),
        ("http://attacker.invalid:8000", "192.0.2.80:8000"),
        ("https://192.0.2.80:8443", "192.0.2.80:8000"),
    ],
)
def test_voice_websocket_rejects_missing_or_cross_origin_hosts(
    origin: str | None,
    host: str | None,
) -> None:
    assert is_same_origin_websocket_request(origin, host) is False


def test_loopback_status_remains_an_explicit_rollback(settings: Settings) -> None:
    loopback = settings.model_copy(update={"dashboard_host": "127.0.0.1"})

    with TestClient(create_app(loopback)) as client:
        status = client.get("/api/status").json()

    assert status["network"] == {
        "dashboardBinding": "127.0.0.1",
        "lanAccessible": False,
        "tailnetAccessible": False,
        "tailscaleServeUrl": None,
        "voiceSidecarBinding": "127.0.0.1",
    }


def test_tailnet_https_and_direct_lan_are_reported_separately(
    settings: Settings,
) -> None:
    tailnet = settings.model_copy(
        update={
            "dashboard_host": "127.0.0.1",
            "tailscale_serve_url": "https://maya.example.ts.net",
        }
    )
    direct_lan = settings.model_copy(
        update={
            "dashboard_host": "0.0.0.0",
            "tailscale_serve_url": None,
        }
    )

    with TestClient(create_app(tailnet)) as client:
        tailnet_network = client.get("/api/status").json()["network"]
    with TestClient(create_app(direct_lan)) as client:
        lan_network = client.get("/api/status").json()["network"]

    assert tailnet_network == {
        "dashboardBinding": "127.0.0.1",
        "lanAccessible": False,
        "tailnetAccessible": True,
        "tailscaleServeUrl": "https://maya.example.ts.net",
        "voiceSidecarBinding": "127.0.0.1",
    }
    assert lan_network == {
        "dashboardBinding": "0.0.0.0",
        "lanAccessible": True,
        "tailnetAccessible": False,
        "tailscaleServeUrl": None,
        "voiceSidecarBinding": "127.0.0.1",
    }
