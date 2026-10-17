from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from voice_sidecar.app import (
    _gemma_runtime_metadata,
    _probe_gemma_liveness,
    _readiness_state,
)
from voice_sidecar.config import (
    GEMMA_RUNTIME_DISABLED,
    GEMMA_RUNTIME_EXTERNAL,
    GEMMA_RUNTIME_MANAGED_LOCAL,
    Settings,
)


def _settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    mode: str | None = None,
    url: str | None = None,
) -> Settings:
    monkeypatch.setenv("MAYA_PUBLIC_VOICE_STATE_ROOT", str(tmp_path))
    if mode is None:
        monkeypatch.delenv("MAYA_PUBLIC_VOICE_GEMMA_RUNTIME_MODE", raising=False)
    else:
        monkeypatch.setenv("MAYA_PUBLIC_VOICE_GEMMA_RUNTIME_MODE", mode)
    if url is None:
        monkeypatch.delenv("MAYA_PUBLIC_VOICE_GEMMA_HTTP", raising=False)
    else:
        monkeypatch.setenv("MAYA_PUBLIC_VOICE_GEMMA_HTTP", url)
    return Settings.from_env()


def test_external_gemma_is_the_voice_boot_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _settings(monkeypatch, tmp_path)

    assert settings.gemma_runtime_mode == GEMMA_RUNTIME_EXTERNAL
    assert settings.gemma_http_url == "http://127.0.0.1:18193"
    assert _gemma_runtime_metadata(settings) == {
        "runtime_mode": "external",
        "required": True,
        "enabled": True,
        "authoritative": False,
        "transcript_authoritative": False,
        "role": "performed_utterance_perception",
    }


def test_embedded_faster_whisper_is_the_canonical_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("MAYA_PUBLIC_VOICE_FASTER_WHISPER_ENABLED", raising=False)
    default = _settings(monkeypatch, tmp_path)
    assert default.faster_whisper_enabled is True
    assert default.faster_whisper_embedded is True
    assert default.faster_whisper_http_url == "http://127.0.0.1:18195"

    monkeypatch.setenv("MAYA_PUBLIC_VOICE_FASTER_WHISPER_ENABLED", "true")
    monkeypatch.setenv("MAYA_PUBLIC_VOICE_FASTER_WHISPER_EMBEDDED", "false")
    monkeypatch.setenv(
        "MAYA_PUBLIC_VOICE_FASTER_WHISPER_HTTP",
        "http://127.0.0.1:18195",
    )
    monkeypatch.setenv(
        "MAYA_PUBLIC_VOICE_FASTER_WHISPER_TIMEOUT_SECONDS",
        "3.5",
    )
    remote = _settings(monkeypatch, tmp_path)
    assert remote.faster_whisper_enabled is True
    assert remote.faster_whisper_embedded is False
    assert remote.faster_whisper_http_url == "http://127.0.0.1:18195"
    assert remote.faster_whisper_timeout_seconds == 3.5


def test_local_transcript_refinement_is_a_separate_default_off_lane(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("MAYA_PUBLIC_VOICE_TRANSCRIPT_REFINEMENT_ENABLED", raising=False)
    default = _settings(monkeypatch, tmp_path)
    assert default.transcript_refinement_enabled is False

    monkeypatch.setenv("MAYA_PUBLIC_VOICE_TRANSCRIPT_REFINEMENT_ENABLED", "true")
    enabled = _settings(monkeypatch, tmp_path)
    assert enabled.transcript_refinement_enabled is True
    assert enabled.faster_whisper_enabled is True
    assert enabled.faster_whisper_embedded is True


def test_disabled_gemma_liveness_does_not_call_transport(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _settings(
        monkeypatch,
        tmp_path,
        mode=GEMMA_RUNTIME_DISABLED,
    )
    calls = 0

    async def scenario() -> dict[str, object]:
        async def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as client:
            return await _probe_gemma_liveness(client, settings)

    liveness = asyncio.run(scenario())
    assert liveness == {
        "status": "disabled",
        "disabled": True,
        "model": settings.gemma_model_id,
        "revision": settings.gemma_model_revision,
        "quantization": "Q4_0",
        "detail": "Gemma 4 12B performed-utterance perception is disabled",
    }
    assert {
        **liveness,
        **_gemma_runtime_metadata(settings),
    } == {
        **liveness,
        "runtime_mode": "disabled",
        "required": False,
        "enabled": False,
        "authoritative": False,
        "transcript_authoritative": False,
        "role": "performed_utterance_perception",
    }
    assert calls == 0


def test_external_gemma_accepts_only_a_loopback_origin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _settings(
        monkeypatch,
        tmp_path,
        mode=GEMMA_RUNTIME_EXTERNAL,
        url="http://127.0.0.1:18193/",
    )

    assert settings.gemma_runtime_mode == GEMMA_RUNTIME_EXTERNAL
    assert settings.gemma_http_url == "http://127.0.0.1:18193"

    with pytest.raises(ValueError, match="loopback-only"):
        _settings(
            monkeypatch,
            tmp_path,
            mode=GEMMA_RUNTIME_EXTERNAL,
            url="http://192.0.2.10:8193",
        )


def test_external_gemma_outage_blocks_without_explicit_recognizer_rollback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _settings(
        monkeypatch,
        tmp_path,
        mode=GEMMA_RUNTIME_EXTERNAL,
        url="http://127.0.0.1:18193",
    )

    assert _readiness_state(
        settings,
        qwen_ready=True,
        gemma_ready=False,
        model_snapshot_present=True,
        gemma_snapshot_present=None,
        required_input_ready=True,
        input_degraded=False,
        transcript_primary_ready=False,
        transcript_primary_enabled=False,
    ) == (False, False)


def test_external_gemma_outage_can_use_explicit_faster_whisper_rollback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _settings(
        monkeypatch,
        tmp_path,
        mode=GEMMA_RUNTIME_EXTERNAL,
        url="http://127.0.0.1:18193",
    )

    assert _readiness_state(
        settings,
        model_snapshot_present=True,
        qwen_ready=True,
        gemma_ready=False,
        gemma_snapshot_present=None,
        required_input_ready=True,
        input_degraded=False,
        transcript_primary_ready=True,
        transcript_primary_enabled=True,
    ) == (True, True)


def test_managed_local_gemma_outage_still_blocks_readiness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _settings(
        monkeypatch,
        tmp_path,
        mode=GEMMA_RUNTIME_MANAGED_LOCAL,
    )

    assert _readiness_state(
        settings,
        qwen_ready=True,
        gemma_ready=False,
        model_snapshot_present=True,
        gemma_snapshot_present=True,
        required_input_ready=True,
        input_degraded=False,
        transcript_primary_ready=False,
        transcript_primary_enabled=False,
    ) == (False, False)


def test_launchers_expose_external_gemma_and_manage_its_tunnel() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts" / "start_wsl.sh").read_text(encoding="utf-8")
    windows_launcher = (root / "scripts" / "Start-VoiceSidecar.ps1").read_text(
        encoding="utf-8"
    )
    windows_stop = (root / "scripts" / "Stop-VoiceSidecar.ps1").read_text(
        encoding="utf-8"
    )

    assert "--gemma-runtime disabled|managed-local|external" in launcher
    assert 'GEMMA_HTTP_URL="http://127.0.0.1:18193"' in launcher
    assert 'export MAYA_PUBLIC_VOICE_GEMMA_RUNTIME_MODE="${GEMMA_RUNTIME}"' in launcher
    assert 'wait -n "${QWEN_PID}" "${GATEWAY_PID}"' in launcher
    assert "external Gemma is not supervised here" in launcher
    assert '[ValidateSet("Disabled", "ManagedLocal", "External")]' in windows_launcher
    assert '[string]$GemmaRuntime = "External"' in windows_launcher
    assert '"--gemma-runtime", $gemmaRuntimeValue' in windows_launcher
    assert '"--gemma-url", $GemmaUrl' in windows_launcher
    assert "gemma_ssh_tunnel.py" in windows_launcher
    assert "Start-Process" in windows_launcher
    assert "-WindowStyle Hidden" in windows_launcher
    assert "gemma_ssh_tunnel.py" in windows_stop
    assert "stop --json" in windows_stop
    assert "[switch]$EnableFasterWhisper" in windows_launcher
    assert "[switch]$EnableTranscriptRefinement" in windows_launcher
    assert 'FASTER_WHISPER_ENABLED="true"' in launcher
    assert 'FASTER_WHISPER_EMBEDDED="true"' in launcher
    assert 'GEMMA_TRANSCRIPTION_ENABLED="false"' in launcher
    assert 'TRANSCRIPT_REFINEMENT_ENABLED="false"' in launcher
    assert (
        'export MAYA_PUBLIC_VOICE_TRANSCRIPT_REFINEMENT_ENABLED="${TRANSCRIPT_REFINEMENT_ENABLED}"'
        in launcher
    )


def test_public_sidecar_does_not_inherit_original_voice_settings(monkeypatch, tmp_path):
    for key in list(__import__("os").environ):
        if key.startswith("MAYA_PUBLIC_VOICE_"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("MAYA_VOICE_STATE_ROOT", str(tmp_path / "private-state"))
    monkeypatch.setenv("MAYA_VOICE_GEMMA_HTTP", "http://127.0.0.1:18093")
    monkeypatch.setenv("MAYA_VOICE_PORT", "8091")
    settings = Settings.from_env()
    assert settings.state_root == tmp_path / ".local" / "share" / "maya-public-voice-sidecar"
    assert settings.port == 8191
    assert settings.gemma_http_url == "http://127.0.0.1:18193"
