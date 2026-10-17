#!/usr/bin/env python3
"""Safely start, stop, and inspect Maya's remote Faster Whisper service."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from remote_faster_whisper_common import (
    COMPUTE_TYPE,
    DEFAULT_STATE_ROOT,
    DEVICE,
    LISTEN_HOST,
    LISTEN_PORT,
    MODEL_ID,
    MODEL_REVISION,
    RUN_TOKEN_ENV,
    SYSTEMD_UNIT,
    IntegrityError,
    RuntimePaths,
    normalize_state_root,
    runtime_paths,
    valid_run_token,
    verify_manifest,
)

PID_RECORD_VERSION = 1
START_TIMEOUT_SECONDS = 300.0
STOP_TIMEOUT_SECONDS = 10.0


class AdminError(RuntimeError):
    pass


class UnsafeOwnershipError(AdminError):
    pass


@dataclass(frozen=True, slots=True)
class PidRecord:
    version: int
    pid: int
    start_ticks: int
    token: str

    @classmethod
    def from_path(cls, path: Path) -> PidRecord | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as exc:
            raise UnsafeOwnershipError(f"PID record is unreadable: {path}") from exc
        if not isinstance(payload, dict) or set(payload) != {
            "version",
            "pid",
            "start_ticks",
            "token",
        }:
            raise UnsafeOwnershipError("PID record has an unexpected schema")
        try:
            record = cls(
                version=int(payload["version"]),
                pid=int(payload["pid"]),
                start_ticks=int(payload["start_ticks"]),
                token=str(payload["token"]),
            )
        except (TypeError, ValueError) as exc:
            raise UnsafeOwnershipError("PID record contains invalid values") from exc
        if (
            record.version != PID_RECORD_VERSION
            or record.pid <= 0
            or record.start_ticks <= 0
            or not valid_run_token(record.token)
        ):
            raise UnsafeOwnershipError("PID record contains invalid ownership data")
        return record

    def write(self, path: Path) -> None:
        temporary = path.with_name(f".{path.name}.{self.token}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        descriptor = os.open(temporary, flags, 0o600)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                descriptor = -1
                json.dump(
                    {
                        "version": self.version,
                        "pid": self.pid,
                        "start_ticks": self.start_ticks,
                        "token": self.token,
                    },
                    stream,
                    sort_keys=True,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            with contextlib.suppress(FileNotFoundError):
                temporary.unlink()


def _require_remote_runtime() -> None:
    if sys.platform != "linux":
        raise AdminError("remote Faster Whisper lifecycle must run inside WSL")
    try:
        version = Path("/proc/version").read_text(encoding="utf-8")
        os_release = Path("/etc/os-release").read_text(encoding="utf-8")
    except OSError as exc:
        raise AdminError("could not verify the WSL distribution") from exc
    if "microsoft" not in version.casefold():
        raise AdminError("remote Faster Whisper lifecycle must run inside WSL")
    release = dict(
        line.split("=", 1)
        for line in os_release.splitlines()
        if "=" in line
    )
    if (
        release.get("ID", "").strip('"') != "ubuntu"
        or release.get("VERSION_ID", "").strip('"') != "24.04"
    ):
        raise AdminError("remote Faster Whisper requires Ubuntu 24.04")
    if os.geteuid() == 0:
        raise AdminError("run lifecycle commands as the provisioned non-root user")
    if Path("/proc/1/comm").read_text(encoding="ascii").strip() != "systemd":
        raise AdminError("remote Faster Whisper requires systemd as WSL PID 1")

    runtime_dir = Path(f"/run/user/{os.geteuid()}")
    os.environ["XDG_RUNTIME_DIR"] = str(runtime_dir)
    os.environ["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={runtime_dir}/bus"
    if not (runtime_dir / "bus").is_socket():
        raise AdminError("the persistent systemd user bus is unavailable")
    _systemctl("show-environment", check=True)
    linger = subprocess.run(
        [
            "loginctl",
            "show-user",
            str(os.geteuid()),
            "--property=Linger",
            "--value",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if linger.returncode != 0 or linger.stdout.strip() != "yes":
        import pwd

        username = pwd.getpwuid(os.geteuid()).pw_name
        raise AdminError(
            f"systemd linger is required; run: loginctl enable-linger {username}"
        )


def _systemctl(*arguments: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["systemctl", "--user", *arguments],
        check=check,
        capture_output=True,
        text=True,
    )


def _unit_property(name: str) -> str:
    result = _systemctl(
        "show",
        SYSTEMD_UNIT,
        f"--property={name}",
        "--value",
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def _process_start_ticks(pid: int) -> int | None:
    try:
        line = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    except OSError:
        return None
    tail = line.rsplit(") ", 1)
    if len(tail) != 2:
        return None
    fields = tail[1].split()
    if len(fields) <= 19:
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def _process_has_token(pid: int, token: str) -> bool:
    if not valid_run_token(token):
        return False
    try:
        environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return False
    expected = f"{RUN_TOKEN_ENV}={token}".encode()
    return expected in environment


def _record_process_matches(record: PidRecord) -> bool:
    return _process_start_ticks(record.pid) == record.start_ticks


def _record_is_authorized(record: PidRecord) -> bool:
    if not _record_process_matches(record) or not _process_has_token(
        record.pid,
        record.token,
    ):
        return False
    try:
        process_group = os.getpgid(record.pid)
    except ProcessLookupError:
        return False
    if process_group != record.pid:
        return False
    result = subprocess.run(
        ["ps", "-e", "-o", "pid=,pgid="],
        check=False,
        capture_output=True,
        text=True,
    )
    found = False
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) != 2:
            continue
        pid, group = (int(fields[0]), int(fields[1]))
        if group != process_group:
            continue
        found = True
        if not _process_has_token(pid, record.token):
            return False
    return found


def _listener_scope() -> str:
    port_hex = f"{LISTEN_PORT:04X}"
    listeners: list[tuple[str, str]] = []
    for table_name in ("tcp", "tcp6"):
        table = Path("/proc/net") / table_name
        if not table.is_file():
            continue
        for row in table.read_text(encoding="ascii").splitlines()[1:]:
            fields = row.split()
            if len(fields) < 4 or fields[3] != "0A":
                continue
            address, separator, row_port = fields[1].partition(":")
            if separator and row_port.upper() == port_hex:
                listeners.append((table_name, address.upper()))
    if not listeners:
        return "missing"
    if all(table == "tcp" and address == "0100007F" for table, address in listeners):
        return "loopback-only"
    return "unsafe"


def _ready() -> tuple[bool, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(
            f"http://{LISTEN_HOST}:{LISTEN_PORT}/readyz",
            timeout=2,
        ) as response:
            payload = json.load(response)
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        return False, type(exc).__name__
    model = payload.get("model") if isinstance(payload, dict) else None
    expected_model = {
        "id": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": DEVICE,
        "computeType": COMPUTE_TYPE,
    }
    if (
        response.status != 200
        or payload.get("status") != "ready"
        or model != expected_model
    ):
        return False, "readiness payload does not match the runtime pin"
    return True, "ready"


def _port_available() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((LISTEN_HOST, LISTEN_PORT))
        except OSError:
            return False
    return True


def _cuda_library_path(paths: RuntimePaths) -> str:
    script = (
        "import nvidia.cublas.lib, nvidia.cudnn.lib;"
        "print(next(iter(nvidia.cublas.lib.__path__)));"
        "print(next(iter(nvidia.cudnn.lib.__path__)))"
    )
    result = subprocess.run(
        [str(paths.venv_python), "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    directories = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or len(directories) != 2:
        raise IntegrityError("could not locate the pinned CUDA 12 runtime libraries")
    for directory in directories:
        if not Path(directory).is_dir():
            raise IntegrityError(f"CUDA runtime library directory is missing: {directory}")
    return ":".join([*directories, "/usr/lib/wsl/lib"])


def _verify_runtime(paths: RuntimePaths, library_path: str, token: str) -> None:
    verify_manifest(paths)
    environment = {
        **os.environ,
        "LD_LIBRARY_PATH": library_path,
        "PYTHONPATH": str(paths.runtime_dir),
        "MAYA_PUBLIC_REMOTE_FASTER_WHISPER_STATE_ROOT": str(paths.state_root),
        RUN_TOKEN_ENV: token,
        "HF_HUB_OFFLINE": "1",
    }
    subprocess.run(
        [str(paths.venv_python), str(paths.service_path), "--check"],
        check=True,
        env=environment,
    )


@contextlib.contextmanager
def _lifecycle_lock(paths: RuntimePaths) -> Iterator[None]:
    paths.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(paths.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    except BlockingIOError as exc:
        raise AdminError(
            "another remote Faster Whisper lifecycle command owns the run lock"
        ) from exc
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _remove_record(path: Path, *, expected_token: str | None = None) -> None:
    current = PidRecord.from_path(path)
    if current is None:
        return
    if expected_token is not None and current.token != expected_token:
        raise UnsafeOwnershipError("PID record ownership changed during the operation")
    path.unlink()


def _owned_active_record(paths: RuntimePaths) -> PidRecord | None:
    record = PidRecord.from_path(paths.pid_path)
    active = _unit_property("ActiveState")
    if active not in {"active", "activating"}:
        if record is not None and _record_process_matches(record):
            raise UnsafeOwnershipError(
                "PID record is live but its systemd user unit is inactive"
            )
        return None
    if (
        record is None
        or _unit_property("Transient") != "yes"
        or _unit_property("MainPID") != str(record.pid)
        or not _record_is_authorized(record)
    ):
        raise UnsafeOwnershipError(
            f"active {SYSTEMD_UNIT} is not provably owned by this launcher"
        )
    return record


def _reset_inactive_transient_unit() -> None:
    load_state = _unit_property("LoadState")
    if not load_state or load_state == "not-found":
        return
    if _unit_property("Transient") != "yes":
        raise UnsafeOwnershipError(
            f"{SYSTEMD_UNIT} exists but is not the transient Maya unit"
        )
    _systemctl("reset-failed", SYSTEMD_UNIT)
    for _attempt in range(50):
        if _unit_property("LoadState") == "not-found":
            return
        time.sleep(0.1)
    raise AdminError("the previous transient Faster Whisper unit has not unloaded")


def start(paths: RuntimePaths) -> dict[str, Any]:
    _require_remote_runtime()
    paths.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths.log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _lifecycle_lock(paths):
        record = _owned_active_record(paths)
        if record is not None:
            ready, detail = _ready()
            scope = _listener_scope()
            if ready and scope == "loopback-only":
                return _status_payload(
                    "running",
                    True,
                    scope,
                    record.pid,
                    "Remote Faster Whisper is already healthy.",
                    paths,
                )
            raise AdminError(
                "the systemd-owned Faster Whisper process is not healthy "
                f"({detail}; listener={scope}); stop it before retrying"
            )

        stale = PidRecord.from_path(paths.pid_path)
        if stale is not None:
            if _record_process_matches(stale):
                raise UnsafeOwnershipError(
                    "the live process in the PID record is not owned by the active unit"
                )
            _remove_record(paths.pid_path, expected_token=stale.token)
        _reset_inactive_transient_unit()
        if not _port_available():
            raise AdminError(f"loopback port {LISTEN_PORT} is already in use")

        token = str(uuid.uuid4())
        library_path = _cuda_library_path(paths)
        _verify_runtime(paths, library_path, token)
        with paths.log_path.open("a", encoding="utf-8") as log:
            log.write(
                f"\n[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] "
                f"Starting {MODEL_ID} at {MODEL_REVISION}\n"
            )

        command = [
            "systemd-run",
            "--user",
            "--quiet",
            "--collect",
            f"--unit={SYSTEMD_UNIT}",
            "--description=Maya remote Faster Whisper runtime",
            "--service-type=exec",
            f"--working-directory={paths.state_root}",
            f"--setenv={RUN_TOKEN_ENV}={token}",
            f"--setenv=MAYA_PUBLIC_REMOTE_FASTER_WHISPER_STATE_ROOT={paths.state_root}",
            f"--setenv=MAYA_PUBLIC_REMOTE_FASTER_WHISPER_HOST={LISTEN_HOST}",
            f"--setenv=MAYA_PUBLIC_REMOTE_FASTER_WHISPER_PORT={LISTEN_PORT}",
            f"--setenv=LD_LIBRARY_PATH={library_path}",
            f"--setenv=PYTHONPATH={paths.runtime_dir}",
            "--setenv=HF_HUB_OFFLINE=1",
            "--setenv=NO_PROXY=127.0.0.1,localhost,::1",
            "--property=KillMode=control-group",
            "--property=Restart=no",
            "--property=TimeoutStopSec=10s",
            "--property=UMask=0077",
            "--property=NoNewPrivileges=yes",
            "--property=PrivateTmp=yes",
            f"--property=StandardOutput=append:{paths.log_path}",
            f"--property=StandardError=append:{paths.log_path}",
            str(paths.venv_python),
            str(paths.service_path),
        ]
        subprocess.run(command, check=True)

        created_record: PidRecord | None = None
        try:
            for _attempt in range(100):
                main_pid = _unit_property("MainPID")
                if main_pid.isdigit() and int(main_pid) > 0:
                    pid = int(main_pid)
                    start_ticks = _process_start_ticks(pid)
                    if start_ticks is not None and _process_has_token(pid, token):
                        created_record = PidRecord(
                            PID_RECORD_VERSION,
                            pid,
                            start_ticks,
                            token,
                        )
                        created_record.write(paths.pid_path)
                        break
                time.sleep(0.05)
            if created_record is None:
                raise AdminError("systemd did not retain a token-owned process")

            deadline = time.monotonic() + START_TIMEOUT_SECONDS
            detail = "not ready"
            while time.monotonic() < deadline:
                if not _record_process_matches(created_record):
                    raise AdminError("Faster Whisper exited during startup")
                ready, detail = _ready()
                if ready:
                    break
                time.sleep(1)
            else:
                raise AdminError(
                    f"Faster Whisper did not become ready within five minutes ({detail})"
                )
            scope = _listener_scope()
            if scope != "loopback-only":
                raise AdminError(
                    f"Faster Whisper listener scope is unsafe: {scope}"
                )
            return _status_payload(
                "running",
                True,
                scope,
                created_record.pid,
                "Remote Faster Whisper is healthy and model-pinned.",
                paths,
            )
        except BaseException:
            main_pid = _unit_property("MainPID")
            if main_pid.isdigit() and _process_has_token(int(main_pid), token):
                _systemctl("stop", SYSTEMD_UNIT)
            with contextlib.suppress(Exception):
                _remove_record(paths.pid_path, expected_token=token)
            raise


def stop(paths: RuntimePaths) -> dict[str, Any]:
    _require_remote_runtime()
    with _lifecycle_lock(paths):
        record = _owned_active_record(paths)
        if record is None:
            stale = PidRecord.from_path(paths.pid_path)
            if stale is not None:
                if _record_process_matches(stale):
                    raise UnsafeOwnershipError(
                        "recorded live process is not owned by the active systemd unit"
                    )
                _remove_record(paths.pid_path, expected_token=stale.token)
            _reset_inactive_transient_unit()
            return _status_payload(
                "stopped",
                False,
                "none",
                None,
                "Remote Faster Whisper was already stopped.",
                paths,
            )

        result = _systemctl("stop", SYSTEMD_UNIT)
        if result.returncode != 0:
            raise AdminError(
                result.stderr.strip() or "systemd could not stop Faster Whisper"
            )
        deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
        while time.monotonic() < deadline and _record_process_matches(record):
            time.sleep(0.1)
        if _record_process_matches(record):
            raise AdminError(
                "systemd did not stop the recorded process; PID record retained"
            )
        _remove_record(paths.pid_path, expected_token=record.token)
        _systemctl("reset-failed", SYSTEMD_UNIT)
        return _status_payload(
            "stopped",
            False,
            "none",
            None,
            "Remote Faster Whisper has been stopped.",
            paths,
        )


def status(paths: RuntimePaths) -> tuple[dict[str, Any], int]:
    _require_remote_runtime()
    try:
        record = _owned_active_record(paths)
    except UnsafeOwnershipError as exc:
        return (
            _status_payload(
                "unauthorized",
                False,
                "unknown",
                None,
                str(exc),
                paths,
            ),
            1,
        )
    if record is None:
        stale = PidRecord.from_path(paths.pid_path)
        if stale is not None:
            return (
                _status_payload(
                    "stale",
                    False,
                    "none",
                    stale.pid,
                    "PID record does not identify an active owned unit.",
                    paths,
                ),
                1,
            )
        return (
            _status_payload(
                "stopped",
                False,
                "none",
                None,
                "No active transient unit or PID record exists.",
                paths,
            ),
            3,
        )
    ready, detail = _ready()
    scope = _listener_scope()
    if ready and scope == "loopback-only":
        return (
            _status_payload(
                "running",
                True,
                scope,
                record.pid,
                "Remote Faster Whisper is healthy and model-pinned.",
                paths,
            ),
            0,
        )
    return (
        _status_payload(
            "degraded",
            ready,
            scope,
            record.pid,
            f"Health or listener verification failed: {detail}",
            paths,
        ),
        1,
    )


def _status_payload(
    state: str,
    healthy: bool,
    listener_scope: str,
    pid: int | None,
    detail: str,
    paths: RuntimePaths,
) -> dict[str, Any]:
    return {
        "state": state,
        "healthy": healthy,
        "listener_scope": listener_scope,
        "pid": pid,
        "detail": detail,
        "endpoint": f"http://{LISTEN_HOST}:{LISTEN_PORT}",
        "state_root": str(paths.state_root),
        "manifest_present": paths.manifest_path.is_file(),
        "systemd_unit": SYSTEMD_UNIT,
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "device": DEVICE,
            "computeType": COMPUTE_TYPE,
        },
    }


def _render(payload: dict[str, Any], *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(payload, sort_keys=True))
        return
    print(f"Remote Faster Whisper: {payload['state']}")
    print(f"Health: {str(payload['healthy']).lower()}")
    print(f"Listener: {payload['listener_scope']}")
    print(f"Owner: systemd --user {SYSTEMD_UNIT}")
    if payload["pid"] is not None:
        print(f"PID: {payload['pid']}")
    print(payload["detail"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "status"))
    parser.add_argument("--state-root", default=str(DEFAULT_STATE_ROOT))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        paths = runtime_paths(normalize_state_root(args.state_root))
        if args.action == "start":
            payload = start(paths)
            exit_code = 0
        elif args.action == "stop":
            payload = stop(paths)
            exit_code = 0
        else:
            payload, exit_code = status(paths)
        _render(payload, json_output=args.json)
        return exit_code
    except (
        AdminError,
        IntegrityError,
        OSError,
        subprocess.SubprocessError,
        ValueError,
    ) as exc:
        payload = {
            "state": "error",
            "healthy": False,
            "detail": str(exc),
            "error_type": type(exc).__name__,
        }
        if args.json:
            print(json.dumps(payload, sort_keys=True))
        else:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, (UnsafeOwnershipError, ValueError)) else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(143))
    raise SystemExit(main())
