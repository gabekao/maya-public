from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient


def _load_script(name: str) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    path = scripts / name
    module_name = f"_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


common = _load_script("remote_faster_whisper_common.py")
service = _load_script("remote_faster_whisper_service.py")
tunnel = _load_script("faster_whisper_ssh_tunnel.py")


class _FakeModel:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.init_args = args
        self.init_kwargs = kwargs
        self.calls: list[dict[str, object]] = []

    def transcribe(self, audio: np.ndarray, **kwargs: object):
        self.calls.append({"audio_frames": int(audio.shape[0]), **kwargs})
        return (
            iter([SimpleNamespace(text=" The pinned transcript. ")]),
            SimpleNamespace(language="en", language_probability=0.99),
        )


def _settings(tmp_path: Path) -> object:
    return service.ServiceSettings(paths=common.runtime_paths(tmp_path / "state"))


def _context_header(payload: dict[str, object]) -> str:
    encoded = base64.urlsafe_b64encode(
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ).decode("ascii")
    return encoded.rstrip("=")


def test_remote_admin_handles_invalid_state_roots_as_structured_errors() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "remote_faster_whisper_admin.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    caught_names = {
        item.id
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler) and isinstance(node.type, ast.Tuple)
        for item in node.type.elts
        if isinstance(item, ast.Name)
    }

    assert "ValueError" in caught_names


def test_remote_service_contract_is_pinned_and_ram_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(service, "verify_manifest", lambda _paths: {})
    monkeypatch.setattr(
        service,
        "_installed_package_versions",
        lambda: dict(common.PACKAGE_PINS),
    )
    model = _FakeModel()
    app = service.create_app(_settings(tmp_path), model_factory=lambda *a, **k: model)
    pcm = (np.arange(1_600, dtype=np.int16) - 800).tobytes()
    headers = {
        "host": "127.0.0.1",
        "content-type": "application/octet-stream",
        "x-maya-request-id": "capture-1",
        "x-maya-audio-format": "pcm_s16le",
        "x-maya-sample-rate": "16000",
        "x-maya-channels": "1",
        "x-maya-context": _context_header(
            {
                "initialPrompt": "Corrected conversation context.",
                "hotwords": ["Maya", "Qwen", "maya"],
            }
        ),
    }

    with TestClient(app, base_url="http://127.0.0.1") as client:
        readiness = client.get("/readyz").json()
        response = client.post("/v1/transcriptions", headers=headers, content=pcm)

    assert readiness["schema"] == "maya.remote-faster-whisper.ready.v1"
    assert readiness["status"] == "ready"
    assert readiness["model"] == {
        "id": common.MODEL_ID,
        "revision": common.MODEL_REVISION,
        "device": "cuda",
        "computeType": "int8_float16",
    }
    assert readiness["limits"]["maxAudioSeconds"] == 240
    assert readiness["limits"]["maxJobs"] == 2

    assert response.status_code == 200
    payload = response.json()
    assert payload["schema"] == "maya.remote-faster-whisper.transcription.v1"
    assert payload["requestId"] == "capture-1"
    assert payload["text"] == "The pinned transcript."
    assert payload["audio"] == {
        "format": "pcm_s16le",
        "sampleRate": 16_000,
        "channels": 1,
        "frames": 1_600,
    }
    inference = model.calls[-1]
    assert inference["initial_prompt"] == "Corrected conversation context."
    assert inference["hotwords"] == "Maya Qwen"
    assert inference["beam_size"] == 5
    assert inference["condition_on_previous_text"] is False
    assert inference["vad_filter"] is False


@pytest.mark.parametrize(
    "payload",
    [
        {"unknown": True},
        {"initialPrompt": ""},
        {"initialPrompt": "x" * 1_001},
        {"hotwords": [f"term-{index}" for index in range(33)]},
        {"hotwords": ["x" * 65]},
    ],
)
def test_context_header_rejects_only_transport_or_resource_violations(
    payload: dict[str, object],
) -> None:
    with pytest.raises(service.ApiError):
        service.decode_context_header(_context_header(payload))


def test_context_header_deduplicates_without_speech_policy() -> None:
    context = service.decode_context_header(
        _context_header(
            {
                "initialPrompt": "Transcribe the user's actual words.",
                "hotwords": ["DeepSeek", "deepseek", "Gemma"],
            }
        )
    )

    assert context.initial_prompt == "Transcribe the user's actual words."
    assert context.hotwords == ("DeepSeek", "Gemma")


def test_runtime_admits_only_one_active_and_one_pending(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        runtime = service.FasterWhisperRuntime(_settings(tmp_path))
        first = await runtime.register("one")
        second = await runtime.register("two")
        with pytest.raises(service.ApiError) as capacity:
            await runtime.register("three")
        assert capacity.value.status_code == 429
        with pytest.raises(service.ApiError) as duplicate:
            await runtime.register("one")
        assert duplicate.value.status_code == 409
        assert await runtime.cancel("one") is True
        assert first.cancel.is_set()
        await runtime.unregister(first)
        await runtime.unregister(second)

    asyncio.run(scenario())


def _tunnel_namespace(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "action": "start",
        "state_root": None,
        "ssh_executable": None,
        "identity_file": None,
        "known_hosts_file": None,
        "target": None,
        "ssh_port": None,
        "local_host": None,
        "local_port": None,
        "remote_host": None,
        "remote_port": None,
        "health_url": None,
        "connect_timeout_seconds": None,
        "health_timeout_seconds": None,
        "stop_timeout_seconds": None,
        "server_alive_interval_seconds": None,
        "server_alive_count_max": None,
        "json": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_faster_whisper_tunnel_has_distinct_trust_and_exact_forward(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    config = tunnel.config_from_args(
        _tunnel_namespace(ssh_executable=str(tmp_path / "ssh")),
        {},
    )
    command = tunnel.build_ssh_command(config)

    expected_root = tmp_path / ".local" / "share" / "maya-public-faster-whisper-tunnel"
    assert config.state_root == expected_root
    assert config.identity_file == expected_root / "ssh" / "id_ed25519"
    assert config.known_hosts_file == expected_root / "ssh" / "known_hosts"
    assert config.record_path.name == "faster-whisper-ssh-tunnel.json"
    assert config.health_url == "http://127.0.0.1:18195/readyz"
    assert command[command.index("-L") + 1] == ("127.0.0.1:18195:127.0.0.1:8195")
    assert "StrictHostKeyChecking=yes" in command
    assert "ExitOnForwardFailure=yes" in command
    assert "PasswordAuthentication=no" in command
    assert "ForwardAgent=no" in command
    assert tunnel.core.TOKEN_ENV == "MAYA_PUBLIC_FASTER_WHISPER_TUNNEL_RUN_TOKEN"


@pytest.mark.parametrize(
    "override",
    [
        {"local_host": "0.0.0.0"},
        {"local_port": "18096"},
        {"remote_host": "192.0.2.10"},
        {"remote_port": "8096"},
        {"health_url": "http://127.0.0.1:18195/healthz"},
    ],
)
def test_faster_whisper_tunnel_rejects_scope_or_probe_changes(
    tmp_path: Path,
    override: dict[str, object],
) -> None:
    with pytest.raises(tunnel.core.ConfigurationError):
        tunnel.config_from_args(
            _tunnel_namespace(
                state_root=str(tmp_path / "state"),
                ssh_executable=str(tmp_path / "ssh"),
                **override,
            ),
            {},
        )


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({}, False),
        (
            {
                "schema": tunnel.READY_SCHEMA,
                "status": "ready",
                "model": {
                    "id": tunnel.MODEL_ID,
                    "revision": "wrong-revision",
                    "device": tunnel.MODEL_DEVICE,
                    "computeType": tunnel.MODEL_COMPUTE_TYPE,
                },
            },
            False,
        ),
        (
            {
                "schema": tunnel.READY_SCHEMA,
                "status": "ready",
                "model": {
                    "id": tunnel.MODEL_ID,
                    "revision": tunnel.MODEL_REVISION,
                    "device": tunnel.MODEL_DEVICE,
                    "computeType": tunnel.MODEL_COMPUTE_TYPE,
                },
            },
            True,
        ),
    ],
)
def test_faster_whisper_tunnel_health_validates_service_identity(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
    expected: bool,
) -> None:
    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def read(self, _limit: int) -> bytes:
            return json.dumps(payload).encode("utf-8")

    class Opener:
        def open(self, _request: object, *, timeout: float) -> Response:
            assert timeout == 2.0
            return Response()

    monkeypatch.setattr(
        tunnel.urllib.request,
        "build_opener",
        lambda *_handlers: Opener(),
    )

    healthy, _detail = tunnel._endpoint_healthy("http://127.0.0.1:18195/readyz")

    assert healthy is expected


def test_remote_lifecycle_scripts_are_pinned_loopback_only_and_lf() -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    names = (
        "remote_faster_whisper_common.py",
        "remote_faster_whisper_service.py",
        "remote_faster_whisper_admin.py",
        "provision_remote_faster_whisper_wsl.sh",
        "start_remote_faster_whisper_wsl.sh",
        "status_remote_faster_whisper_wsl.sh",
        "stop_remote_faster_whisper_wsl.sh",
        "faster_whisper_ssh_tunnel.py",
    )
    combined = ""
    for name in names:
        raw = (scripts / name).read_bytes()
        assert b"\r" not in raw
        combined += raw.decode("utf-8")

    for pin in (
        common.MODEL_ID,
        common.MODEL_REVISION,
        "faster-whisper==1.2.1",
        "ctranslate2==4.8.1",
        "int8_float16",
        "127.0.0.1",
        "8195",
        "18195",
    ):
        assert pin in combined
    assert "0.0.0.0" not in combined
    assert "systemd-run" in combined
    assert "NoNewPrivileges=yes" in combined
    assert "PrivateTmp=yes" in combined
    assert "LD_LIBRARY_PATH" in combined
    assert "permitopen=127.0.0.1:8195" in combined
    assert 'systemctl --user is-active --quiet "${SYSTEMD_UNIT}"' in combined
    assert "Refusing to provision while" in combined


def test_voice_launchers_default_to_embedded_gpu_transcription() -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    start_wsl = (scripts / "start_wsl.sh").read_text(encoding="utf-8")
    start_windows = (scripts / "Start-VoiceSidecar.ps1").read_text(encoding="utf-8")
    stop_windows = (scripts / "Stop-VoiceSidecar.ps1").read_text(encoding="utf-8")

    assert 'FASTER_WHISPER_ENABLED="true"' in start_wsl
    assert 'FASTER_WHISPER_HTTP_URL="http://127.0.0.1:18195"' in start_wsl
    assert 'FASTER_WHISPER_TIMEOUT_SECONDS="30.0"' in start_wsl
    assert 'FASTER_WHISPER_EMBEDDED="true"' in start_wsl
    assert (
        'export MAYA_PUBLIC_VOICE_FASTER_WHISPER_ENABLED="${FASTER_WHISPER_ENABLED}"'
        in start_wsl
    )
    assert (
        'export MAYA_PUBLIC_VOICE_FASTER_WHISPER_HTTP="${FASTER_WHISPER_HTTP_URL}"'
        in start_wsl
    )
    assert (
        "export MAYA_PUBLIC_VOICE_FASTER_WHISPER_TIMEOUT_SECONDS="
        '"${FASTER_WHISPER_TIMEOUT_SECONDS}"' in start_wsl
    )
    assert "--disable-faster-whisper" in start_wsl
    assert 'if [[ "${FASTER_WHISPER_ENABLED}" == "true" ]]; then' in start_wsl
    assert (
        "A disabled recognizer never inspects inactive remote-only values." in start_wsl
    )

    assert "[switch]$DisableFasterWhisper" in start_windows
    assert "[switch]$SkipFasterWhisperTunnel" in start_windows
    assert "[switch]$DisableEmbeddedFasterWhisper" in start_windows
    assert '"http://127.0.0.1:18195"' in start_windows
    assert '"faster_whisper_ssh_tunnel.py"' in start_windows
    assert '"--faster-whisper-enabled"' in start_windows
    assert '"--faster-whisper-timeout-seconds"' in start_windows
    assert "$fasterWhisperTunnelArguments = @(" in start_windows
    assert "-ArgumentList $fasterWhisperTunnelArguments" in start_windows
    assert "Endpoint ASR: embedded CUDA Faster Whisper" in start_windows


    assert "[switch]$SkipFasterWhisperTunnel" in stop_windows
    assert '"faster_whisper_ssh_tunnel.py"' in stop_windows
    assert "stop `" in stop_windows
