#!/usr/bin/env python3
"""Own the loopback-only SSH tunnel from Maya's WSL runtime to LAN Gemma.

The helper deliberately does not enroll host keys or copy private keys. Provision
those trust artifacts separately, then call one of:

    python3 gemma_ssh_tunnel.py start
    python3 gemma_ssh_tunnel.py status
    python3 gemma_ssh_tunnel.py health
    python3 gemma_ssh_tunnel.py stop

Every setting has a ``MAYA_PUBLIC_GEMMA_TUNNEL_*`` environment counterpart and a CLI
override; run with ``--help`` for the complete integration contract.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import ipaddress
import json
import math
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

RECORD_VERSION = 1
TOKEN_ENV = "MAYA_PUBLIC_GEMMA_TUNNEL_RUN_TOKEN"
DEFAULT_TARGET = "demo@192.0.2.10"
DEFAULT_LOCAL_HOST = "127.0.0.1"
DEFAULT_LOCAL_PORT = 18193
DEFAULT_REMOTE_HOST = "127.0.0.1"
DEFAULT_REMOTE_PORT = 8193
DEFAULT_SSH_PORT = 22
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10
DEFAULT_HEALTH_TIMEOUT_SECONDS = 45.0
DEFAULT_STOP_TIMEOUT_SECONDS = 10.0
DEFAULT_SERVER_ALIVE_INTERVAL_SECONDS = 15
DEFAULT_SERVER_ALIVE_COUNT_MAX = 3
MAX_CONNECT_TIMEOUT_SECONDS = 600
MAX_HEALTH_TIMEOUT_SECONDS = 3600.0
MAX_STOP_TIMEOUT_SECONDS = 300.0
MAX_SERVER_ALIVE_INTERVAL_SECONDS = 3600
MAX_SERVER_ALIVE_COUNT = 100
_TARGET_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*@[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?$"
)


class TunnelError(RuntimeError):
    """Base class for expected tunnel lifecycle errors."""


class ConfigurationError(TunnelError):
    """The requested tunnel configuration is invalid."""


class UnsafeStateError(TunnelError):
    """A PID record cannot safely authorize a process operation."""


class OperationError(TunnelError):
    """A safe tunnel operation failed."""


@dataclasses.dataclass(frozen=True)
class TunnelConfig:
    state_root: Path
    ssh_executable: Path
    identity_file: Path
    known_hosts_file: Path
    target: str
    ssh_port: int
    local_host: str
    local_port: int
    remote_host: str
    remote_port: int
    health_url: str
    connect_timeout_seconds: int
    health_timeout_seconds: float
    stop_timeout_seconds: float
    server_alive_interval_seconds: int
    server_alive_count_max: int
    json_output: bool = False

    @property
    def run_dir(self) -> Path:
        return self.state_root / "run"

    @property
    def record_path(self) -> Path:
        return self.run_dir / "gemma-ssh-tunnel.json"

    @property
    def lock_path(self) -> Path:
        return self.run_dir / "gemma-ssh-tunnel.lock"

    @property
    def log_path(self) -> Path:
        return self.state_root / "logs" / "gemma-ssh-tunnel.log"


@dataclasses.dataclass(frozen=True)
class TunnelRecord:
    version: int
    pid: int
    start_ticks: int
    token: str
    ssh_executable: str
    command_sha256: str
    target: str
    local_endpoint: str
    remote_endpoint: str
    health_url: str
    created_at_epoch: float

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> TunnelRecord:
        expected_fields = {field.name for field in dataclasses.fields(cls)}
        if set(value) != expected_fields:
            raise UnsafeStateError("Tunnel PID record has an unexpected schema.")
        try:
            record = cls(
                version=int(value["version"]),
                pid=int(value["pid"]),
                start_ticks=int(value["start_ticks"]),
                token=str(value["token"]),
                ssh_executable=str(value["ssh_executable"]),
                command_sha256=str(value["command_sha256"]),
                target=str(value["target"]),
                local_endpoint=str(value["local_endpoint"]),
                remote_endpoint=str(value["remote_endpoint"]),
                health_url=str(value["health_url"]),
                created_at_epoch=float(value["created_at_epoch"]),
            )
        except (TypeError, ValueError) as exc:
            raise UnsafeStateError("Tunnel PID record contains invalid values.") from exc
        if record.version != RECORD_VERSION:
            raise UnsafeStateError(f"Unsupported tunnel PID record version {record.version}.")
        if record.pid <= 0 or record.start_ticks <= 0:
            raise UnsafeStateError("Tunnel PID record contains an invalid process identity.")
        try:
            uuid.UUID(record.token)
        except ValueError as exc:
            raise UnsafeStateError(
                "Tunnel PID record contains an invalid ownership token."
            ) from exc
        if not re.fullmatch(r"[0-9a-f]{64}", record.command_sha256):
            raise UnsafeStateError("Tunnel PID record contains an invalid command digest.")
        if not Path(record.ssh_executable).is_absolute():
            raise UnsafeStateError("Tunnel PID record contains a relative executable path.")
        return record

    def as_mapping(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    start_ticks: int
    state: str
    executable: str
    command: tuple[str, ...]
    environment: frozenset[str]


@dataclasses.dataclass(frozen=True)
class RecordInspection:
    state: str
    record: TunnelRecord | None
    reason: str


def _environment_value(environment: Mapping[str, str], name: str, fallback: str) -> str:
    value = environment.get(name)
    return fallback if value is None or not value.strip() else value.strip()


def _positive_int(value: str, label: str, *, maximum: int | None = None) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ConfigurationError(f"{label} must be an integer.") from exc
    if parsed <= 0 or (maximum is not None and parsed > maximum):
        upper = f" no greater than {maximum}" if maximum is not None else ""
        raise ConfigurationError(f"{label} must be positive{upper}.")
    return parsed


def _positive_float(
    value: str,
    label: str,
    *,
    maximum: float | None = None,
) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{label} must be a number.") from exc
    if not math.isfinite(parsed):
        raise ConfigurationError(f"{label} must be finite.")
    if parsed <= 0 or (maximum is not None and parsed > maximum):
        upper = f" no greater than {maximum:g}" if maximum is not None else ""
        raise ConfigurationError(f"{label} must be positive{upper}.")
    return parsed


def _absolute_path(value: str, label: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ConfigurationError(f"{label} must be an absolute WSL path.")
    return path.resolve(strict=False)


def _loopback_host(value: str, label: str) -> str:
    try:
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ConfigurationError(f"{label} must be an explicit IPv4 loopback address.") from exc
    if not address.is_loopback or address.version != 4:
        raise ConfigurationError(f"{label} must remain an IPv4 loopback address.")
    return str(address)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Manage Maya's WSL-local SSH forward to the LAN Gemma runtime. "
            "The helper never creates trust material."
        ),
        epilog=(
            "Environment contract: MAYA_PUBLIC_GEMMA_TUNNEL_STATE_ROOT, _SSH_EXECUTABLE, "
            "_IDENTITY_FILE, _KNOWN_HOSTS_FILE, _TARGET, _SSH_PORT, _LOCAL_HOST, "
            "_LOCAL_PORT, _REMOTE_HOST, _REMOTE_PORT, _HEALTH_URL, "
            "_CONNECT_TIMEOUT_SECONDS, _HEALTH_TIMEOUT_SECONDS, "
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
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one machine-readable JSON result object.",
    )
    return parser


def config_from_args(
    namespace: argparse.Namespace,
    environment: Mapping[str, str] | None = None,
) -> TunnelConfig:
    env = os.environ if environment is None else environment

    state_root_value = namespace.state_root or _environment_value(
        env,
        "MAYA_PUBLIC_GEMMA_TUNNEL_STATE_ROOT",
        str(Path.home() / ".local" / "share" / "maya-public-gemma-tunnel"),
    )
    state_root = _absolute_path(state_root_value, "state root")
    home = Path.home().resolve(strict=False)
    if state_root in {Path("/"), home}:
        raise ConfigurationError("State root must be a dedicated child directory.")
    if state_root == Path("/mnt") or Path("/mnt") in state_root.parents:
        raise ConfigurationError("State root must live on WSL's ext4 filesystem.")

    ssh_executable = _absolute_path(
        namespace.ssh_executable
        or _environment_value(env, "MAYA_PUBLIC_GEMMA_TUNNEL_SSH_EXECUTABLE", "/usr/bin/ssh"),
        "SSH executable",
    )
    identity_file = _absolute_path(
        namespace.identity_file
        or _environment_value(
            env,
            "MAYA_PUBLIC_GEMMA_TUNNEL_IDENTITY_FILE",
            str(state_root / "ssh" / "id_ed25519"),
        ),
        "identity file",
    )
    known_hosts_file = _absolute_path(
        namespace.known_hosts_file
        or _environment_value(
            env,
            "MAYA_PUBLIC_GEMMA_TUNNEL_KNOWN_HOSTS_FILE",
            str(state_root / "ssh" / "known_hosts"),
        ),
        "known-hosts file",
    )
    target = namespace.target or _environment_value(env, "MAYA_PUBLIC_GEMMA_TUNNEL_TARGET", DEFAULT_TARGET)
    if not _TARGET_PATTERN.fullmatch(target):
        raise ConfigurationError("Target must be an explicit user@host value without SSH options.")

    local_host = _loopback_host(
        namespace.local_host
        or _environment_value(env, "MAYA_PUBLIC_GEMMA_TUNNEL_LOCAL_HOST", DEFAULT_LOCAL_HOST),
        "local host",
    )
    remote_host = _loopback_host(
        namespace.remote_host
        or _environment_value(env, "MAYA_PUBLIC_GEMMA_TUNNEL_REMOTE_HOST", DEFAULT_REMOTE_HOST),
        "remote host",
    )
    ssh_port = _positive_int(
        namespace.ssh_port
        or _environment_value(env, "MAYA_PUBLIC_GEMMA_TUNNEL_SSH_PORT", str(DEFAULT_SSH_PORT)),
        "SSH port",
        maximum=65535,
    )
    local_port = _positive_int(
        namespace.local_port
        or _environment_value(env, "MAYA_PUBLIC_GEMMA_TUNNEL_LOCAL_PORT", str(DEFAULT_LOCAL_PORT)),
        "local port",
        maximum=65535,
    )
    remote_port = _positive_int(
        namespace.remote_port
        or _environment_value(env, "MAYA_PUBLIC_GEMMA_TUNNEL_REMOTE_PORT", str(DEFAULT_REMOTE_PORT)),
        "remote port",
        maximum=65535,
    )
    health_url = namespace.health_url or _environment_value(
        env,
        "MAYA_PUBLIC_GEMMA_TUNNEL_HEALTH_URL",
        f"http://{local_host}:{local_port}/health",
    )
    expected_health_prefix = f"http://{local_host}:{local_port}/"
    if not health_url.startswith(expected_health_prefix):
        raise ConfigurationError("Health URL must use the configured loopback tunnel endpoint.")

    return TunnelConfig(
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
        connect_timeout_seconds=_positive_int(
            namespace.connect_timeout_seconds
            or _environment_value(
                env,
                "MAYA_PUBLIC_GEMMA_TUNNEL_CONNECT_TIMEOUT_SECONDS",
                str(DEFAULT_CONNECT_TIMEOUT_SECONDS),
            ),
            "connect timeout",
            maximum=MAX_CONNECT_TIMEOUT_SECONDS,
        ),
        health_timeout_seconds=_positive_float(
            namespace.health_timeout_seconds
            or _environment_value(
                env,
                "MAYA_PUBLIC_GEMMA_TUNNEL_HEALTH_TIMEOUT_SECONDS",
                str(DEFAULT_HEALTH_TIMEOUT_SECONDS),
            ),
            "health timeout",
            maximum=MAX_HEALTH_TIMEOUT_SECONDS,
        ),
        stop_timeout_seconds=_positive_float(
            namespace.stop_timeout_seconds
            or _environment_value(
                env,
                "MAYA_PUBLIC_GEMMA_TUNNEL_STOP_TIMEOUT_SECONDS",
                str(DEFAULT_STOP_TIMEOUT_SECONDS),
            ),
            "stop timeout",
            maximum=MAX_STOP_TIMEOUT_SECONDS,
        ),
        server_alive_interval_seconds=_positive_int(
            namespace.server_alive_interval_seconds
            or _environment_value(
                env,
                "MAYA_PUBLIC_GEMMA_TUNNEL_SERVER_ALIVE_INTERVAL_SECONDS",
                str(DEFAULT_SERVER_ALIVE_INTERVAL_SECONDS),
            ),
            "server-alive interval",
            maximum=MAX_SERVER_ALIVE_INTERVAL_SECONDS,
        ),
        server_alive_count_max=_positive_int(
            namespace.server_alive_count_max
            or _environment_value(
                env,
                "MAYA_PUBLIC_GEMMA_TUNNEL_SERVER_ALIVE_COUNT_MAX",
                str(DEFAULT_SERVER_ALIVE_COUNT_MAX),
            ),
            "server-alive count",
            maximum=MAX_SERVER_ALIVE_COUNT,
        ),
        json_output=bool(namespace.json),
    )


def build_ssh_command(config: TunnelConfig) -> tuple[str, ...]:
    forward = f"{config.local_host}:{config.local_port}:{config.remote_host}:{config.remote_port}"
    return (
        str(config.ssh_executable),
        "-F",
        "/dev/null",
        "-N",
        "-T",
        "-p",
        str(config.ssh_port),
        "-i",
        str(config.identity_file),
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "PasswordAuthentication=no",
        "-o",
        "KbdInteractiveAuthentication=no",
        "-o",
        "PreferredAuthentications=publickey",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"UserKnownHostsFile={config.known_hosts_file}",
        "-o",
        "GlobalKnownHostsFile=/dev/null",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "VerifyHostKeyDNS=no",
        "-o",
        "CheckHostIP=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        f"ConnectTimeout={config.connect_timeout_seconds}",
        "-o",
        "ConnectionAttempts=1",
        "-o",
        f"ServerAliveInterval={config.server_alive_interval_seconds}",
        "-o",
        f"ServerAliveCountMax={config.server_alive_count_max}",
        "-o",
        "TCPKeepAlive=yes",
        "-o",
        "ControlMaster=no",
        "-o",
        "ControlPath=none",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ForwardX11=no",
        "-o",
        "PermitLocalCommand=no",
        "-o",
        "RequestTTY=no",
        "-o",
        "EscapeChar=none",
        "-L",
        forward,
        config.target,
    )


def command_sha256(command: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for argument in command:
        encoded = os.fsencode(argument)
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _require_wsl() -> None:
    if sys.platform != "linux":
        raise ConfigurationError("The Gemma tunnel helper must run inside WSL.")
    try:
        version = Path("/proc/version").read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError("Could not verify the WSL runtime.") from exc
    if "microsoft" not in version.casefold():
        raise ConfigurationError("The Gemma tunnel helper must run inside WSL.")


def _ensure_private_file(path: Path, label: str, *, require_content: bool) -> None:
    try:
        metadata = path.stat()
    except FileNotFoundError as exc:
        raise ConfigurationError(f"{label} is missing: {path}") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ConfigurationError(f"{label} must be a regular file: {path}")
    if metadata.st_uid != os.geteuid():
        raise ConfigurationError(f"{label} must be owned by the current WSL user.")
    if metadata.st_mode & 0o077:
        raise ConfigurationError(f"{label} permissions must be 0600 or stricter.")
    if require_content and metadata.st_size == 0:
        raise ConfigurationError(f"{label} is empty: {path}")


def validate_start_files(config: TunnelConfig) -> None:
    if not config.ssh_executable.is_file() or not os.access(config.ssh_executable, os.X_OK):
        raise ConfigurationError(
            f"SSH executable is missing or not executable: {config.ssh_executable}"
        )
    _ensure_private_file(config.identity_file, "Identity file", require_content=True)
    _ensure_private_file(
        config.known_hosts_file, "Dedicated known-hosts file", require_content=True
    )


def _ensure_state_directories(config: TunnelConfig) -> None:
    for path in (config.state_root, config.run_dir, config.log_path.parent):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            path.chmod(0o700)
        except OSError as exc:
            raise ConfigurationError(f"Could not secure tunnel state directory: {path}") from exc


@contextlib.contextmanager
def lifecycle_lock(config: TunnelConfig) -> Iterator[None]:
    # fcntl is intentionally imported only at runtime so command construction
    # remains unit-testable from the Windows host.
    import fcntl

    _ensure_state_directories(config)
    descriptor = os.open(config.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _read_record(path: Path) -> TunnelRecord | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UnsafeStateError(f"Could not read tunnel PID record: {path}") from exc
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UnsafeStateError("Tunnel PID record is not valid JSON.") from exc
    if not isinstance(value, dict):
        raise UnsafeStateError("Tunnel PID record must be a JSON object.")
    return TunnelRecord.from_mapping(value)


def _temporary_record_path(path: Path, token: str) -> Path:
    return path.with_name(f".{path.name}.{token}.tmp")


def _write_record(path: Path, record: TunnelRecord) -> None:
    temporary = _temporary_record_path(path, record.token)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(temporary, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            descriptor = -1
            json.dump(record.as_mapping(), stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        path.chmod(0o600)
    except BaseException:
        if descriptor >= 0:
            os.close(descriptor)
            descriptor = -1
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _remove_record(path: Path, *, expected_token: str | None = None) -> None:
    if expected_token is not None:
        current = _read_record(path)
        if current is None:
            return
        if current.token != expected_token:
            raise UnsafeStateError("Tunnel PID record ownership changed during the operation.")
    try:
        path.unlink()
    except FileNotFoundError:
        return


def _read_process_identity(pid: int) -> ProcessIdentity | None:
    process_root = Path("/proc") / str(pid)
    try:
        stat_line = (process_root / "stat").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UnsafeStateError(f"Could not inspect recorded tunnel PID {pid}.") from exc

    close_paren = stat_line.rfind(")")
    if close_paren < 0:
        raise UnsafeStateError(f"Recorded tunnel PID {pid} has malformed proc state.")
    fields = stat_line[close_paren + 2 :].split()
    if len(fields) <= 19:
        raise UnsafeStateError(f"Recorded tunnel PID {pid} has incomplete proc state.")
    try:
        start_ticks = int(fields[19])
    except ValueError as exc:
        raise UnsafeStateError(f"Recorded tunnel PID {pid} has invalid start ticks.") from exc

    try:
        executable = str((process_root / "exe").resolve(strict=True))
        command_bytes = (process_root / "cmdline").read_bytes()
        environment_bytes = (process_root / "environ").read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UnsafeStateError(f"Could not inspect recorded tunnel PID {pid}.") from exc

    command = tuple(
        os.fsdecode(value) for value in command_bytes.rstrip(b"\0").split(b"\0") if value
    )
    environment = frozenset(
        os.fsdecode(value) for value in environment_bytes.rstrip(b"\0").split(b"\0") if value
    )
    return ProcessIdentity(
        pid=pid,
        start_ticks=start_ticks,
        state=fields[0],
        executable=executable,
        command=command,
        environment=environment,
    )


def inspect_record(path: Path) -> RecordInspection:
    record = _read_record(path)
    if record is None:
        return RecordInspection("missing", None, "No tunnel PID record exists.")
    process = _read_process_identity(record.pid)
    if process is None or process.state == "Z":
        return RecordInspection("stale", record, "The recorded process is no longer live.")
    if process.start_ticks != record.start_ticks:
        return RecordInspection(
            "stale", record, "The recorded PID has been reused by another process."
        )

    expected_executable = str(Path(record.ssh_executable).resolve(strict=False))
    actual_executable = str(Path(process.executable).resolve(strict=False))
    token_marker = f"{TOKEN_ENV}={record.token}"
    mismatches: list[str] = []
    if actual_executable != expected_executable:
        mismatches.append("executable")
    if command_sha256(process.command) != record.command_sha256:
        mismatches.append("command")
    if token_marker not in process.environment:
        mismatches.append("ownership token")
    if mismatches:
        return RecordInspection(
            "unsafe",
            record,
            "Recorded PID failed ownership validation: " + ", ".join(mismatches) + ".",
        )
    return RecordInspection("owned", record, "The recorded SSH process is owned by Maya.")


def _local_port_available(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((host, port))
    except OSError:
        return False
    return True


def endpoint_healthy(url: str, timeout_seconds: float = 2.0) -> tuple[bool, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(  # noqa: S310 - loopback URL is validated.
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with opener.open(request, timeout=timeout_seconds) as response:
            status_code = int(response.status)
            response.read(4096)
    except (OSError, urllib.error.URLError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if 200 <= status_code < 300:
        return True, f"HTTP {status_code}"
    return False, f"HTTP {status_code}"


def _emit(config: TunnelConfig, state: str, message: str, **details: Any) -> None:
    payload = {"state": state, "message": message, **details}
    if config.json_output:
        print(json.dumps(payload, sort_keys=True))
    else:
        print(message)


def _tail_log(path: Path, maximum_lines: int = 20) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-maximum_lines:])


def _process_still_owned(record: TunnelRecord) -> bool:
    process = _read_process_identity(record.pid)
    if process is None or process.state == "Z":
        return False
    return (
        process.start_ticks == record.start_ticks
        and str(Path(process.executable).resolve(strict=False))
        == str(Path(record.ssh_executable).resolve(strict=False))
        and command_sha256(process.command) == record.command_sha256
        and f"{TOKEN_ENV}={record.token}" in process.environment
    )


def _terminate_owned_process(record: TunnelRecord, timeout_seconds: float) -> None:
    if not _process_still_owned(record):
        return
    with contextlib.suppress(ProcessLookupError):
        os.kill(record.pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not _process_still_owned(record):
            return
        time.sleep(0.1)
    if not _process_still_owned(record):
        return
    with contextlib.suppress(ProcessLookupError):
        os.kill(record.pid, signal.SIGKILL)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if not _process_still_owned(record):
            return
        time.sleep(0.05)
    if _process_still_owned(record):
        raise OperationError("The owned SSH process did not stop; its PID record was retained.")


def _terminate_spawned_process(
    process: subprocess.Popen[Any],
    timeout_seconds: float,
) -> None:
    """Stop and reap the direct child returned by ``Popen``.

    Linux cannot reuse the child's PID until this parent reaps it. The direct
    handle is therefore a stronger rollback authority than an incomplete PID
    record during the narrow post-spawn setup window.
    """

    if process.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        process.terminate()
    try:
        process.wait(timeout=timeout_seconds)
        return
    except subprocess.TimeoutExpired:
        pass

    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired as exc:
        raise OperationError("The just-spawned SSH child did not exit after SIGKILL.") from exc


def _rollback_spawned_tunnel(
    config: TunnelConfig,
    process: subprocess.Popen[Any],
    token: str,
) -> None:
    """Roll back an incomplete start without acting on any unrelated PID."""

    # Keep any complete ownership record until the direct child is confirmed
    # reaped. If termination somehow fails, the record remains a recovery path
    # instead of turning a live tunnel into an unowned process.
    _terminate_spawned_process(process, config.stop_timeout_seconds)

    temporary = _temporary_record_path(config.record_path, token)
    with contextlib.suppress(FileNotFoundError):
        temporary.unlink()

    current = _read_record(config.record_path)
    if current is None:
        return
    if current.token != token:
        raise UnsafeStateError(
            "Tunnel PID record ownership changed during start rollback; "
            "the unrelated record was retained."
        )
    _remove_record(config.record_path, expected_token=token)


def _wait_for_health(
    config: TunnelConfig,
    record: TunnelRecord,
    timeout_seconds: float,
) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_seconds
    last_detail = "health probe has not run"
    while True:
        if not _process_still_owned(record):
            return False, "SSH process exited"
        healthy, last_detail = endpoint_healthy(config.health_url)
        if healthy:
            return True, last_detail
        if time.monotonic() >= deadline:
            return False, last_detail
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))


def start_tunnel(config: TunnelConfig) -> int:
    _require_wsl()
    validate_start_files(config)
    command = build_ssh_command(config)
    desired_digest = command_sha256(command)

    with lifecycle_lock(config):
        inspection = inspect_record(config.record_path)
        if inspection.state == "unsafe":
            raise UnsafeStateError(inspection.reason)
        if inspection.state == "stale":
            assert inspection.record is not None
            _remove_record(config.record_path, expected_token=inspection.record.token)
            inspection = RecordInspection("missing", None, "Stale record removed.")
        if inspection.state == "owned":
            assert inspection.record is not None
            if inspection.record.command_sha256 != desired_digest:
                raise UnsafeStateError(
                    "An owned tunnel is running with different configuration; "
                    "stop it before changing tunnel settings."
                )
            healthy, detail = _wait_for_health(
                config, inspection.record, config.health_timeout_seconds
            )
            if healthy:
                _emit(
                    config,
                    "healthy",
                    "Gemma SSH tunnel is already running and healthy.",
                    pid=inspection.record.pid,
                    health_url=config.health_url,
                    health_detail=detail,
                )
                return 0
            raise OperationError(
                "Owned Gemma SSH tunnel is running but its forwarded endpoint "
                f"is unhealthy: {detail}"
            )

        if not _local_port_available(config.local_host, config.local_port):
            raise UnsafeStateError(
                f"{config.local_host}:{config.local_port} is occupied by an "
                "unowned listener; refusing to replace it."
            )

        token = str(uuid.uuid4())
        environment = dict(os.environ)
        environment[TOKEN_ENV] = token
        config.log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        process: subprocess.Popen[Any] | None = None
        try:
            with config.log_path.open("ab", buffering=0) as log_stream:
                process = subprocess.Popen(  # noqa: S603 - validated, unshelled argv.
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    close_fds=True,
                    start_new_session=True,
                )

            process_identity: ProcessIdentity | None = None
            for _attempt in range(40):
                if process.poll() is not None:
                    break
                process_identity = _read_process_identity(process.pid)
                if (
                    process_identity is not None
                    and str(Path(process_identity.executable).resolve(strict=False))
                    == str(config.ssh_executable.resolve(strict=False))
                    and command_sha256(process_identity.command) == desired_digest
                    and f"{TOKEN_ENV}={token}" in process_identity.environment
                ):
                    break
                process_identity = None
                time.sleep(0.05)
            if process_identity is None:
                detail = _tail_log(config.log_path)
                suffix = f"\nRecent SSH log:\n{detail}" if detail else ""
                raise OperationError(
                    "SSH tunnel exited before ownership could be established." + suffix
                )

            record = TunnelRecord(
                version=RECORD_VERSION,
                pid=process_identity.pid,
                start_ticks=process_identity.start_ticks,
                token=token,
                ssh_executable=str(config.ssh_executable.resolve(strict=False)),
                command_sha256=desired_digest,
                target=config.target,
                local_endpoint=f"{config.local_host}:{config.local_port}",
                remote_endpoint=f"{config.remote_host}:{config.remote_port}",
                health_url=config.health_url,
                created_at_epoch=time.time(),
            )
            _write_record(config.record_path, record)

            healthy, detail = _wait_for_health(config, record, config.health_timeout_seconds)
            if not healthy:
                log_tail = _tail_log(config.log_path)
                suffix = f"\nRecent SSH log:\n{log_tail}" if log_tail else ""
                raise OperationError(
                    "Gemma SSH tunnel did not reach a healthy forwarded endpoint "
                    f"within {config.health_timeout_seconds:g}s: {detail}{suffix}"
                )

            _emit(
                config,
                "healthy",
                "Gemma SSH tunnel started and its forwarded endpoint is healthy.",
                pid=record.pid,
                local_endpoint=record.local_endpoint,
                remote_endpoint=record.remote_endpoint,
                health_url=record.health_url,
                health_detail=detail,
            )
            return 0
        except BaseException as exc:
            if process is not None:
                try:
                    _rollback_spawned_tunnel(config, process, token)
                except Exception as rollback_exc:
                    raise OperationError(
                        f"Tunnel start failed and direct-child rollback also failed: {rollback_exc}"
                    ) from exc
            if isinstance(exc, (KeyboardInterrupt, SystemExit, TunnelError)):
                raise
            failure_phase = "after SSH spawn" if process is not None else "before SSH spawn"
            raise OperationError(
                f"Tunnel start failed {failure_phase}: {type(exc).__name__}: {exc}"
            ) from exc


def stop_tunnel(config: TunnelConfig) -> int:
    _require_wsl()
    with lifecycle_lock(config):
        inspection = inspect_record(config.record_path)
        if inspection.state == "missing":
            _emit(config, "stopped", "Gemma SSH tunnel is not running.")
            return 0
        if inspection.state == "unsafe":
            raise UnsafeStateError(inspection.reason)
        assert inspection.record is not None
        if inspection.state == "stale":
            _remove_record(config.record_path, expected_token=inspection.record.token)
            _emit(
                config,
                "stopped",
                "Removed a stale Gemma SSH tunnel PID record; no process was killed.",
            )
            return 0

        _terminate_owned_process(inspection.record, timeout_seconds=config.stop_timeout_seconds)
        if _process_still_owned(inspection.record):
            raise OperationError("Owned Gemma SSH tunnel did not stop; PID record retained.")
        _remove_record(config.record_path, expected_token=inspection.record.token)
        _emit(config, "stopped", "Gemma SSH tunnel stopped.")
        return 0


def status_tunnel(config: TunnelConfig) -> int:
    _require_wsl()
    with lifecycle_lock(config):
        inspection = inspect_record(config.record_path)
        if inspection.state in {"missing", "stale"}:
            _emit(
                config,
                "stopped",
                "Gemma SSH tunnel is not running.",
                reason=inspection.reason,
            )
            return 1
        if inspection.state == "unsafe":
            raise UnsafeStateError(inspection.reason)
        assert inspection.record is not None
        healthy, detail = endpoint_healthy(inspection.record.health_url)
        if not healthy:
            _emit(
                config,
                "unhealthy",
                "Gemma SSH process is owned and running, but the forwarded "
                f"endpoint is unhealthy: {detail}",
                pid=inspection.record.pid,
                health_url=inspection.record.health_url,
                health_detail=detail,
            )
            return 1
        _emit(
            config,
            "healthy",
            "Gemma SSH tunnel is running and healthy.",
            pid=inspection.record.pid,
            health_url=inspection.record.health_url,
            health_detail=detail,
        )
        return 0


def health_tunnel(config: TunnelConfig) -> int:
    healthy, detail = endpoint_healthy(config.health_url)
    if healthy:
        _emit(
            config,
            "healthy",
            "Gemma forwarded endpoint is healthy.",
            health_url=config.health_url,
            health_detail=detail,
        )
        return 0
    _emit(
        config,
        "unhealthy",
        f"Gemma forwarded endpoint is unhealthy: {detail}",
        health_url=config.health_url,
        health_detail=detail,
    )
    return 1


def main(
    argv: Sequence[str] | None = None,
    environment: Mapping[str, str] | None = None,
) -> int:
    parser = build_parser()
    namespace = parser.parse_args(argv)
    try:
        config = config_from_args(namespace, environment)
        if namespace.action == "start":
            return start_tunnel(config)
        if namespace.action == "stop":
            return stop_tunnel(config)
        if namespace.action == "status":
            return status_tunnel(config)
        return health_tunnel(config)
    except ConfigurationError as exc:
        print(f"Tunnel configuration error: {exc}", file=sys.stderr)
        return 2
    except UnsafeStateError as exc:
        print(f"Unsafe tunnel state: {exc}", file=sys.stderr)
        return 2
    except OperationError as exc:
        print(f"Tunnel operation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
