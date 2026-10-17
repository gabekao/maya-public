#!/usr/bin/env python3
"""Own Maya's dedicated loopback SSH tunnel to remote Faster Whisper.

The tunnel uses a distinct state root and identity by default. The corresponding
server-side public key should be restricted to ``permitopen=127.0.0.1:8195``.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

DEFAULT_TARGET = "demo@192.0.2.10"
DEFAULT_LOCAL_HOST = "127.0.0.1"
DEFAULT_LOCAL_PORT = 18195
DEFAULT_REMOTE_HOST = "127.0.0.1"
DEFAULT_REMOTE_PORT = 8195
DEFAULT_SSH_PORT = 22
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10
DEFAULT_HEALTH_TIMEOUT_SECONDS = 45.0
DEFAULT_STOP_TIMEOUT_SECONDS = 10.0
DEFAULT_SERVER_ALIVE_INTERVAL_SECONDS = 15
DEFAULT_SERVER_ALIVE_COUNT_MAX = 3
TOKEN_ENV = "MAYA_PUBLIC_FASTER_WHISPER_TUNNEL_RUN_TOKEN"
ENV_PREFIX = "MAYA_PUBLIC_FASTER_WHISPER_TUNNEL_"
READY_SCHEMA = "maya.remote-faster-whisper.ready.v1"
MODEL_ID = "dropbox-dash/faster-whisper-large-v3-turbo"
MODEL_REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
MODEL_DEVICE = "cuda"
MODEL_COMPUTE_TYPE = "int8_float16"


def _load_core() -> ModuleType:
    path = Path(__file__).with_name("gemma_ssh_tunnel.py")
    name = "_maya_faster_whisper_tunnel_core"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load shared SSH tunnel implementation: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = _load_core()
core.TOKEN_ENV = TOKEN_ENV


def _require_wsl() -> None:
    if sys.platform != "linux":
        raise core.ConfigurationError(
            "The Faster Whisper tunnel helper must run inside WSL."
        )
    try:
        version = Path("/proc/version").read_text(encoding="utf-8")
    except OSError as exc:
        raise core.ConfigurationError("Could not verify the WSL runtime.") from exc
    if "microsoft" not in version.casefold():
        raise core.ConfigurationError(
            "The Faster Whisper tunnel helper must run inside WSL."
        )


core._require_wsl = _require_wsl
_core_emit = core._emit


def _endpoint_healthy(
    url: str,
    timeout_seconds: float = 2.0,
) -> tuple[bool, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(  # noqa: S310 - loopback URL is validated.
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with opener.open(request, timeout=timeout_seconds) as response:
            status_code = int(response.status)
            body = response.read(65_537)
    except (OSError, urllib.error.URLError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if not 200 <= status_code < 300:
        return False, f"HTTP {status_code}"
    if len(body) > 65_536:
        return False, "Faster Whisper readiness response exceeds 65536 bytes"
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return False, f"Invalid Faster Whisper readiness JSON: {type(exc).__name__}"
    model = payload.get("model") if isinstance(payload, dict) else None
    expected_model = {
        "id": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": MODEL_DEVICE,
        "computeType": MODEL_COMPUTE_TYPE,
    }
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != READY_SCHEMA
        or payload.get("status") != "ready"
        or not isinstance(model, dict)
        or any(model.get(key) != value for key, value in expected_model.items())
    ):
        return False, "Faster Whisper readiness identity does not match the pin"
    return True, f"HTTP {status_code}; pinned Faster Whisper ready"


core.endpoint_healthy = _endpoint_healthy


def _asr_emit(
    config: Any,
    state: str,
    message: str,
    **details: Any,
) -> None:
    _core_emit(
        config,
        state,
        message.replace("Gemma", "Faster Whisper"),
        **details,
    )


core._emit = _asr_emit


@dataclasses.dataclass(frozen=True)
class FasterWhisperTunnelConfig(core.TunnelConfig):
    @property
    def record_path(self) -> Path:
        return self.run_dir / "faster-whisper-ssh-tunnel.json"

    @property
    def lock_path(self) -> Path:
        return self.run_dir / "faster-whisper-ssh-tunnel.lock"

    @property
    def log_path(self) -> Path:
        return self.state_root / "logs" / "faster-whisper-ssh-tunnel.log"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Manage Maya's dedicated WSL-local SSH forward to the LAN "
            "Faster Whisper service. The helper never creates trust material."
        ),
        epilog=(
            "Environment contract: MAYA_PUBLIC_FASTER_WHISPER_TUNNEL_STATE_ROOT, "
            "_SSH_EXECUTABLE, _IDENTITY_FILE, _KNOWN_HOSTS_FILE, _TARGET, "
            "_SSH_PORT, _LOCAL_HOST, _LOCAL_PORT, _REMOTE_HOST, _REMOTE_PORT, "
            "_HEALTH_URL, _CONNECT_TIMEOUT_SECONDS, _HEALTH_TIMEOUT_SECONDS, "
            "_STOP_TIMEOUT_SECONDS, _SERVER_ALIVE_INTERVAL_SECONDS, and "
            "_SERVER_ALIVE_COUNT_MAX. CLI options take precedence."
        ),
    )
    parser.add_argument("action", choices=("start", "stop", "status", "health"))
    parser.add_argument("--state-root")
    parser.add_argument("--ssh-executable")
    parser.add_argument("--identity-file")
    parser.add_argument("--known-hosts-file")
    parser.add_argument("--target")
    parser.add_argument("--ssh-port")
    parser.add_argument("--local-host")
    parser.add_argument("--local-port")
    parser.add_argument("--remote-host")
    parser.add_argument("--remote-port")
    parser.add_argument("--health-url")
    parser.add_argument("--connect-timeout-seconds")
    parser.add_argument("--health-timeout-seconds")
    parser.add_argument("--stop-timeout-seconds")
    parser.add_argument("--server-alive-interval-seconds")
    parser.add_argument("--server-alive-count-max")
    parser.add_argument("--json", action="store_true")
    return parser


def _env(
    environment: Mapping[str, str],
    suffix: str,
    fallback: str,
) -> str:
    value = environment.get(f"{ENV_PREFIX}{suffix}")
    return fallback if value is None or not value.strip() else value.strip()


def config_from_args(
    namespace: argparse.Namespace,
    environment: Mapping[str, str] | None = None,
) -> FasterWhisperTunnelConfig:
    env = os.environ if environment is None else environment
    state_root = core._absolute_path(
        namespace.state_root
        or _env(
            env,
            "STATE_ROOT",
            str(Path.home() / ".local" / "share" / "maya-public-faster-whisper-tunnel"),
        ),
        "state root",
    )
    home = Path.home().resolve(strict=False)
    if state_root in {Path("/"), home}:
        raise core.ConfigurationError("State root must be a dedicated child directory.")
    if state_root == Path("/mnt") or Path("/mnt") in state_root.parents:
        raise core.ConfigurationError("State root must live on WSL's ext4 filesystem.")

    ssh_executable = core._absolute_path(
        namespace.ssh_executable
        or _env(env, "SSH_EXECUTABLE", "/usr/bin/ssh"),
        "SSH executable",
    )
    identity_file = core._absolute_path(
        namespace.identity_file
        or _env(env, "IDENTITY_FILE", str(state_root / "ssh" / "id_ed25519")),
        "identity file",
    )
    known_hosts_file = core._absolute_path(
        namespace.known_hosts_file
        or _env(env, "KNOWN_HOSTS_FILE", str(state_root / "ssh" / "known_hosts")),
        "known-hosts file",
    )
    target = namespace.target or _env(env, "TARGET", DEFAULT_TARGET)
    if not core._TARGET_PATTERN.fullmatch(target):
        raise core.ConfigurationError(
            "Target must be an explicit user@host value without SSH options."
        )

    local_host = core._loopback_host(
        namespace.local_host or _env(env, "LOCAL_HOST", DEFAULT_LOCAL_HOST),
        "local host",
    )
    if local_host != DEFAULT_LOCAL_HOST:
        raise core.ConfigurationError(
            f"Local host must remain {DEFAULT_LOCAL_HOST}."
        )
    remote_host = core._loopback_host(
        namespace.remote_host or _env(env, "REMOTE_HOST", DEFAULT_REMOTE_HOST),
        "remote host",
    )
    if remote_host != DEFAULT_REMOTE_HOST:
        raise core.ConfigurationError(
            f"Remote host must remain {DEFAULT_REMOTE_HOST}."
        )
    ssh_port = core._positive_int(
        namespace.ssh_port or _env(env, "SSH_PORT", str(DEFAULT_SSH_PORT)),
        "SSH port",
        maximum=65535,
    )
    local_port = core._positive_int(
        namespace.local_port or _env(env, "LOCAL_PORT", str(DEFAULT_LOCAL_PORT)),
        "local port",
        maximum=65535,
    )
    if local_port != DEFAULT_LOCAL_PORT:
        raise core.ConfigurationError(
            f"Local port must remain {DEFAULT_LOCAL_PORT}."
        )
    remote_port = core._positive_int(
        namespace.remote_port or _env(env, "REMOTE_PORT", str(DEFAULT_REMOTE_PORT)),
        "remote port",
        maximum=65535,
    )
    if remote_port != DEFAULT_REMOTE_PORT:
        raise core.ConfigurationError(
            f"Remote port must remain {DEFAULT_REMOTE_PORT}."
        )
    health_url = namespace.health_url or _env(
        env,
        "HEALTH_URL",
        f"http://{local_host}:{local_port}/readyz",
    )
    if health_url != f"http://{local_host}:{local_port}/readyz":
        raise core.ConfigurationError(
            "Health URL must be the configured loopback tunnel /readyz endpoint."
        )

    return FasterWhisperTunnelConfig(
        state_root=state_root,
        ssh_executable=ssh_executable,
        identity_file=identity_file,
        known_hosts_file=known_hosts_file,
        target=target,
        ssh_port=ssh_port,
        local_host=local_host,
        local_port=local_port,
        remote_host=remote_host,
        remote_port=remote_port,
        health_url=health_url,
        connect_timeout_seconds=core._positive_int(
            namespace.connect_timeout_seconds
            or _env(
                env,
                "CONNECT_TIMEOUT_SECONDS",
                str(DEFAULT_CONNECT_TIMEOUT_SECONDS),
            ),
            "connect timeout",
            maximum=core.MAX_CONNECT_TIMEOUT_SECONDS,
        ),
        health_timeout_seconds=core._positive_float(
            namespace.health_timeout_seconds
            or _env(
                env,
                "HEALTH_TIMEOUT_SECONDS",
                str(DEFAULT_HEALTH_TIMEOUT_SECONDS),
            ),
            "health timeout",
            maximum=core.MAX_HEALTH_TIMEOUT_SECONDS,
        ),
        stop_timeout_seconds=core._positive_float(
            namespace.stop_timeout_seconds
            or _env(
                env,
                "STOP_TIMEOUT_SECONDS",
                str(DEFAULT_STOP_TIMEOUT_SECONDS),
            ),
            "stop timeout",
            maximum=core.MAX_STOP_TIMEOUT_SECONDS,
        ),
        server_alive_interval_seconds=core._positive_int(
            namespace.server_alive_interval_seconds
            or _env(
                env,
                "SERVER_ALIVE_INTERVAL_SECONDS",
                str(DEFAULT_SERVER_ALIVE_INTERVAL_SECONDS),
            ),
            "server-alive interval",
            maximum=core.MAX_SERVER_ALIVE_INTERVAL_SECONDS,
        ),
        server_alive_count_max=core._positive_int(
            namespace.server_alive_count_max
            or _env(
                env,
                "SERVER_ALIVE_COUNT_MAX",
                str(DEFAULT_SERVER_ALIVE_COUNT_MAX),
            ),
            "server-alive count",
            maximum=core.MAX_SERVER_ALIVE_COUNT,
        ),
        json_output=bool(namespace.json),
    )


def build_ssh_command(config: FasterWhisperTunnelConfig) -> tuple[str, ...]:
    return core.build_ssh_command(config)


def main(
    argv: Sequence[str] | None = None,
    environment: Mapping[str, str] | None = None,
) -> int:
    parser = build_parser()
    namespace = parser.parse_args(argv)
    try:
        config = config_from_args(namespace, environment)
        if namespace.action == "start":
            return core.start_tunnel(config)
        if namespace.action == "stop":
            return core.stop_tunnel(config)
        if namespace.action == "status":
            return core.status_tunnel(config)
        return core.health_tunnel(config)
    except core.ConfigurationError as exc:
        print(f"Tunnel configuration error: {exc}", file=sys.stderr)
        return 2
    except core.UnsafeStateError as exc:
        print(
            f"Unsafe tunnel state: {str(exc).replace('Gemma', 'Faster Whisper')}",
            file=sys.stderr,
        )
        return 2
    except core.OperationError as exc:
        print(
            f"Tunnel operation failed: {str(exc).replace('Gemma', 'Faster Whisper')}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
