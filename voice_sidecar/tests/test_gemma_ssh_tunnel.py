from __future__ import annotations

import argparse
import contextlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load_helper() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "gemma_ssh_tunnel.py"
    spec = importlib.util.spec_from_file_location("gemma_ssh_tunnel", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tunnel = _load_helper()


def _namespace(**overrides: object) -> argparse.Namespace:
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


def _config(tmp_path: Path) -> object:
    state_root = tmp_path / "state"
    return tunnel.TunnelConfig(
        state_root=state_root,
        ssh_executable=tmp_path / "ssh",
        identity_file=state_root / "ssh" / "id_ed25519",
        known_hosts_file=state_root / "ssh" / "known_hosts",
        target="demo@192.0.2.10",
        ssh_port=22,
        local_host="127.0.0.1",
        local_port=18193,
        remote_host="127.0.0.1",
        remote_port=8193,
        health_url="http://127.0.0.1:18193/health",
        connect_timeout_seconds=10,
        health_timeout_seconds=45.0,
        stop_timeout_seconds=10.0,
        server_alive_interval_seconds=15,
        server_alive_count_max=3,
    )


def test_command_is_noninteractive_strict_and_loopback_only(tmp_path: Path) -> None:
    config = _config(tmp_path)
    command = tunnel.build_ssh_command(config)

    assert command[0] == str(tmp_path / "ssh")
    assert command[-1] == "demo@192.0.2.10"
    assert command[3:5] == ("-N", "-T")
    assert "BatchMode=yes" in command
    assert "ExitOnForwardFailure=yes" in command
    assert "StrictHostKeyChecking=yes" in command
    assert "GlobalKnownHostsFile=/dev/null" in command
    assert f"UserKnownHostsFile={config.known_hosts_file}" in command
    assert "ServerAliveInterval=15" in command
    assert "ServerAliveCountMax=3" in command
    assert "-i" in command
    assert str(config.identity_file) in command
    assert command[command.index("-L") + 1] == ("127.0.0.1:18193:127.0.0.1:8193")


def test_environment_contract_has_safe_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    config = tunnel.config_from_args(
        _namespace(ssh_executable=str(tmp_path / "ssh")),
        {},
    )

    expected_root = tmp_path / ".local" / "share" / "maya-public-gemma-tunnel"
    assert config.state_root == expected_root
    assert config.identity_file == expected_root / "ssh" / "id_ed25519"
    assert config.known_hosts_file == expected_root / "ssh" / "known_hosts"
    assert config.target == "demo@192.0.2.10"
    assert config.health_url == "http://127.0.0.1:18193/health"


def test_environment_contract_accepts_explicit_trust_paths(tmp_path: Path) -> None:
    state_root = tmp_path / "tunnel"
    environment = {
        "MAYA_PUBLIC_GEMMA_TUNNEL_STATE_ROOT": str(state_root),
        "MAYA_PUBLIC_GEMMA_TUNNEL_SSH_EXECUTABLE": str(tmp_path / "ssh"),
        "MAYA_PUBLIC_GEMMA_TUNNEL_IDENTITY_FILE": str(tmp_path / "identity"),
        "MAYA_PUBLIC_GEMMA_TUNNEL_KNOWN_HOSTS_FILE": str(tmp_path / "known_hosts"),
        "MAYA_PUBLIC_GEMMA_TUNNEL_HEALTH_TIMEOUT_SECONDS": "120",
    }
    config = tunnel.config_from_args(_namespace(), environment)

    assert config.identity_file == tmp_path / "identity"
    assert config.known_hosts_file == tmp_path / "known_hosts"
    assert config.health_timeout_seconds == 120


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"target": "-oProxyCommand=bad"}, "explicit user@host"),
        ({"local_host": "0.0.0.0"}, "IPv4 loopback"),
        ({"remote_host": "192.0.2.10"}, "IPv4 loopback"),
        ({"local_host": "::1"}, "IPv4 loopback"),
        ({"remote_host": "::1"}, "IPv4 loopback"),
        ({"local_host": "localhost"}, "explicit IPv4 loopback"),
        (
            {"health_url": "http://192.0.2.10:18193/health"},
            "configured loopback",
        ),
    ],
)
def test_configuration_rejects_scope_expansion(
    tmp_path: Path,
    override: dict[str, object],
    message: str,
) -> None:
    state_root = tmp_path / "state"
    with pytest.raises(tunnel.ConfigurationError, match=message):
        tunnel.config_from_args(
            _namespace(
                state_root=str(state_root),
                ssh_executable=str(tmp_path / "ssh"),
                **override,
            ),
            {},
        )


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"health_timeout_seconds": "nan"}, "finite"),
        ({"health_timeout_seconds": "inf"}, "finite"),
        ({"health_timeout_seconds": "3600.1"}, "no greater than 3600"),
        ({"stop_timeout_seconds": "300.1"}, "no greater than 300"),
        ({"connect_timeout_seconds": "601"}, "no greater than 600"),
        ({"server_alive_interval_seconds": "3601"}, "no greater than 3600"),
        ({"server_alive_count_max": "101"}, "no greater than 100"),
    ],
)
def test_configuration_rejects_nonfinite_or_overlarge_timing_values(
    tmp_path: Path,
    override: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(tunnel.ConfigurationError, match=message):
        tunnel.config_from_args(
            _namespace(
                state_root=str(tmp_path / "state"),
                ssh_executable=str(tmp_path / "ssh"),
                **override,
            ),
            {},
        )


def test_inspection_requires_pid_start_command_executable_and_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ssh_executable = str(tmp_path / "ssh")
    command = (ssh_executable, "-N", "demo@192.0.2.10")
    token = "4953d5d2-34c5-443c-a19a-898630d75bc7"
    record = tunnel.TunnelRecord(
        version=1,
        pid=321,
        start_ticks=9876,
        token=token,
        ssh_executable=ssh_executable,
        command_sha256=tunnel.command_sha256(command),
        target="demo@192.0.2.10",
        local_endpoint="127.0.0.1:18193",
        remote_endpoint="127.0.0.1:8193",
        health_url="http://127.0.0.1:18193/health",
        created_at_epoch=1.0,
    )
    record_path = tmp_path / "record.json"
    record_path.write_text(
        __import__("json").dumps(record.as_mapping()),
        encoding="utf-8",
    )
    process = tunnel.ProcessIdentity(
        pid=321,
        start_ticks=9876,
        state="S",
        executable=ssh_executable,
        command=command,
        environment=frozenset({f"{tunnel.TOKEN_ENV}={token}"}),
    )
    monkeypatch.setattr(tunnel, "_read_process_identity", lambda pid: process)

    assert tunnel.inspect_record(record_path).state == "owned"

    wrong_command = tunnel.ProcessIdentity(
        **{**process.__dict__, "command": (ssh_executable, "-N", "other-host")}
    )
    monkeypatch.setattr(tunnel, "_read_process_identity", lambda pid: wrong_command)
    inspection = tunnel.inspect_record(record_path)
    assert inspection.state == "unsafe"
    assert "command" in inspection.reason


def test_reused_pid_is_stale_not_owned(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    token = "4953d5d2-34c5-443c-a19a-898630d75bc7"
    ssh_executable = str(tmp_path / "ssh")
    command = (ssh_executable, "-N")
    record = tunnel.TunnelRecord(
        version=1,
        pid=321,
        start_ticks=9876,
        token=token,
        ssh_executable=ssh_executable,
        command_sha256=tunnel.command_sha256(command),
        target="demo@192.0.2.10",
        local_endpoint="127.0.0.1:18193",
        remote_endpoint="127.0.0.1:8193",
        health_url="http://127.0.0.1:18193/health",
        created_at_epoch=1.0,
    )
    record_path = tmp_path / "record.json"
    record_path.write_text(
        __import__("json").dumps(record.as_mapping()),
        encoding="utf-8",
    )
    process = tunnel.ProcessIdentity(
        pid=321,
        start_ticks=9999,
        state="S",
        executable=ssh_executable,
        command=command,
        environment=frozenset({f"{tunnel.TOKEN_ENV}={token}"}),
    )
    monkeypatch.setattr(tunnel, "_read_process_identity", lambda pid: process)

    assert tunnel.inspect_record(record_path).state == "stale"


def test_remove_record_refuses_changed_ownership_token(tmp_path: Path) -> None:
    ssh_executable = str(tmp_path / "ssh")
    record = tunnel.TunnelRecord(
        version=1,
        pid=321,
        start_ticks=9876,
        token="4953d5d2-34c5-443c-a19a-898630d75bc7",
        ssh_executable=ssh_executable,
        command_sha256="0" * 64,
        target="demo@192.0.2.10",
        local_endpoint="127.0.0.1:18193",
        remote_endpoint="127.0.0.1:8193",
        health_url="http://127.0.0.1:18193/health",
        created_at_epoch=1.0,
    )
    record_path = tmp_path / "record.json"
    record_path.write_text(
        __import__("json").dumps(record.as_mapping()),
        encoding="utf-8",
    )

    with pytest.raises(tunnel.UnsafeStateError, match="ownership changed"):
        tunnel._remove_record(
            record_path,
            expected_token="03f1220a-c6a6-4f1b-af75-594d013a4e26",
        )
    assert record_path.exists()


def test_record_stream_open_fault_closes_fd_and_removes_temporary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    token = "4953d5d2-34c5-443c-a19a-898630d75bc7"
    record = tunnel.TunnelRecord(
        version=1,
        pid=321,
        start_ticks=9876,
        token=token,
        ssh_executable=str(tmp_path / "ssh"),
        command_sha256="0" * 64,
        target="demo@192.0.2.10",
        local_endpoint="127.0.0.1:18193",
        remote_endpoint="127.0.0.1:8193",
        health_url="http://127.0.0.1:18193/health",
        created_at_epoch=1.0,
    )
    record_path = tmp_path / "record.json"
    captured: dict[str, int] = {}

    def fail_fdopen(descriptor: int, *args: object, **kwargs: object) -> None:
        captured["descriptor"] = descriptor
        raise OSError("injected fdopen failure")

    monkeypatch.setattr(tunnel.os, "fdopen", fail_fdopen)

    with pytest.raises(OSError, match="injected fdopen failure"):
        tunnel._write_record(record_path, record)

    with pytest.raises(OSError):
        tunnel.os.fstat(captured["descriptor"])
    assert not tunnel._temporary_record_path(record_path, token).exists()


def test_repeated_start_reuses_matching_owned_tunnel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _config(tmp_path)
    command = tunnel.build_ssh_command(config)
    record = tunnel.TunnelRecord(
        version=1,
        pid=321,
        start_ticks=9876,
        token="4953d5d2-34c5-443c-a19a-898630d75bc7",
        ssh_executable=str(config.ssh_executable),
        command_sha256=tunnel.command_sha256(command),
        target=config.target,
        local_endpoint="127.0.0.1:18193",
        remote_endpoint="127.0.0.1:8193",
        health_url=config.health_url,
        created_at_epoch=1.0,
    )
    monkeypatch.setattr(tunnel, "_require_wsl", lambda: None)
    monkeypatch.setattr(tunnel, "validate_start_files", lambda value: None)
    monkeypatch.setattr(
        tunnel,
        "lifecycle_lock",
        lambda value: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        tunnel,
        "inspect_record",
        lambda path: tunnel.RecordInspection("owned", record, "owned"),
    )
    monkeypatch.setattr(
        tunnel,
        "_wait_for_health",
        lambda config, record, timeout: (True, "HTTP 200"),
    )
    monkeypatch.setattr(
        tunnel.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("idempotent start spawned SSH"),
    )

    assert tunnel.start_tunnel(config) == 0


def test_unsafe_record_is_never_stopped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = _config(tmp_path)
    monkeypatch.setattr(tunnel, "_require_wsl", lambda: None)
    monkeypatch.setattr(
        tunnel,
        "lifecycle_lock",
        lambda value: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        tunnel,
        "inspect_record",
        lambda path: tunnel.RecordInspection(
            "unsafe",
            None,
            "Recorded PID failed ownership validation.",
        ),
    )
    monkeypatch.setattr(
        tunnel,
        "_terminate_owned_process",
        lambda *args, **kwargs: pytest.fail("unsafe record was signalled"),
    )

    with pytest.raises(tunnel.UnsafeStateError, match="ownership validation"):
        tunnel.stop_tunnel(config)


class _FakeSpawnedProcess:
    def __init__(self, pid: int = 4321) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminate_calls += 1

    def kill(self) -> None:
        self.kill_calls += 1

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self.terminate_calls:
            self.returncode = -15
        elif self.kill_calls:
            self.returncode = -9
        else:
            raise tunnel.subprocess.TimeoutExpired("ssh", timeout)
        return self.returncode


def _prepare_spawn_fault(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[object, _FakeSpawnedProcess, str, dict[str, object]]:
    config = _config(tmp_path)
    token = "4953d5d2-34c5-443c-a19a-898630d75bc7"
    process = _FakeSpawnedProcess()
    spawned: dict[str, object] = {}

    monkeypatch.setattr(tunnel, "_require_wsl", lambda: None)
    monkeypatch.setattr(tunnel, "validate_start_files", lambda value: None)
    monkeypatch.setattr(
        tunnel,
        "lifecycle_lock",
        lambda value: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        tunnel,
        "inspect_record",
        lambda path: tunnel.RecordInspection("missing", None, "missing"),
    )
    monkeypatch.setattr(tunnel, "_local_port_available", lambda host, port: True)
    monkeypatch.setattr(tunnel.uuid, "uuid4", lambda: token)

    def popen(*args: object, **kwargs: object) -> _FakeSpawnedProcess:
        spawned["stdout"] = kwargs["stdout"]
        return process

    monkeypatch.setattr(tunnel.subprocess, "Popen", popen)
    return config, process, token, spawned


def test_identity_inspection_fault_reaps_just_spawned_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, process, token, spawned = _prepare_spawn_fault(monkeypatch, tmp_path)
    monkeypatch.setattr(
        tunnel,
        "_read_process_identity",
        lambda pid: (_ for _ in ()).throw(OSError("injected proc read failure")),
    )

    with pytest.raises(tunnel.OperationError, match="after SSH spawn"):
        tunnel.start_tunnel(config)

    assert process.terminate_calls == 1
    assert process.wait_calls == 1
    assert process.returncode == -15
    assert spawned["stdout"].closed
    assert not config.record_path.exists()
    assert not tunnel._temporary_record_path(config.record_path, token).exists()


@pytest.mark.parametrize("failure_point", ("temporary", "committed"))
def test_record_write_fault_reaps_process_and_removes_owned_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_point: str,
) -> None:
    config, process, token, spawned = _prepare_spawn_fault(monkeypatch, tmp_path)
    config.run_dir.mkdir(mode=0o700, parents=True)
    command = tunnel.build_ssh_command(config)
    identity = tunnel.ProcessIdentity(
        pid=process.pid,
        start_ticks=9876,
        state="S",
        executable=str(config.ssh_executable),
        command=command,
        environment=frozenset({f"{tunnel.TOKEN_ENV}={token}"}),
    )
    monkeypatch.setattr(tunnel, "_read_process_identity", lambda pid: identity)
    original_write_record = tunnel._write_record

    def fail_record_write(path: Path, record: object) -> None:
        if failure_point == "temporary":
            temporary = tunnel._temporary_record_path(path, token)
            temporary.write_text("incomplete", encoding="utf-8")
        else:
            original_write_record(path, record)
        raise OSError(f"injected {failure_point} record failure")

    monkeypatch.setattr(tunnel, "_write_record", fail_record_write)

    with pytest.raises(tunnel.OperationError, match="after SSH spawn"):
        tunnel.start_tunnel(config)

    assert process.terminate_calls == 1
    assert process.wait_calls == 1
    assert process.returncode == -15
    assert spawned["stdout"].closed
    assert not config.record_path.exists()
    assert not tunnel._temporary_record_path(config.record_path, token).exists()


def test_public_tunnel_ignores_original_target_and_trust_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    config = tunnel.config_from_args(
        _namespace(ssh_executable=str(tmp_path / "ssh")),
        {"MAYA_GEMMA_TUNNEL_TARGET": "private@example.invalid",
         "MAYA_GEMMA_TUNNEL_STATE_ROOT": str(tmp_path / "private-state"),
         "MAYA_GEMMA_TUNNEL_IDENTITY_FILE": str(tmp_path / "private-key")},
    )
    assert config.target == "demo@192.0.2.10"
    assert config.state_root.name == "maya-public-gemma-tunnel"
    assert config.identity_file == config.state_root / "ssh" / "id_ed25519"
    assert config.local_port == 18193
    assert config.remote_port == 8193
