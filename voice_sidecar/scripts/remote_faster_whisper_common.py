#!/usr/bin/env python3
"""Pins and integrity helpers for Maya's remote Faster Whisper runtime."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL_ID = "dropbox-dash/faster-whisper-large-v3-turbo"
MODEL_REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
DEVICE = "cuda"
COMPUTE_TYPE = "int8_float16"
LISTEN_HOST = "127.0.0.1"
LISTEN_PORT = 8195
SYSTEMD_UNIT = "maya-public-remote-faster-whisper.service"
DEFAULT_STATE_ROOT = Path.home() / ".local" / "share" / "maya-public-remote-faster-whisper"
RUN_TOKEN_ENV = "MAYA_PUBLIC_REMOTE_FASTER_WHISPER_RUN_TOKEN"
SERVICE_FILENAME = "remote_faster_whisper_service.py"
COMMON_FILENAME = "remote_faster_whisper_common.py"
MANIFEST_FILENAME = "faster_whisper_manifest.json"

MAX_AUDIO_SECONDS = 240
SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
MAX_PCM_BYTES = MAX_AUDIO_SECONDS * SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH_BYTES
MAX_JOBS = 2

PACKAGE_PINS = {
    "av": "18.0.0",
    "ctranslate2": "4.8.1",
    "fastapi": "0.141.1",
    "faster-whisper": "1.2.1",
    "huggingface-hub": "1.26.0",
    "numpy": "2.5.1",
    "nvidia-cublas-cu12": "12.9.2.10",
    "nvidia-cudnn-cu12": "9.24.0.43",
    "onnxruntime": "1.28.0",
    "tokenizers": "0.23.1",
    "uvicorn": "0.52.1",
}

MODEL_FILES = {
    "config.json": {
        "size": 2_263,
        "sha256": "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e",
    },
    "model.bin": {
        "size": 1_617_884_929,
        "sha256": "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
    },
    "preprocessor_config.json": {
        "size": 340,
        "sha256": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
    },
    "tokenizer.json": {
        "size": 2_710_337,
        "sha256": "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
    },
    "vocabulary.json": {
        "size": 1_068_114,
        "sha256": "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
    },
}

_RUN_TOKEN_PATTERN = re.compile(r"^[0-9a-f-]{36}$")


class IntegrityError(RuntimeError):
    """A provisioned runtime artifact no longer matches its recorded pin."""


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    state_root: Path
    model_path: Path
    runtime_dir: Path
    service_path: Path
    common_path: Path
    manifest_path: Path
    venv_python: Path
    run_dir: Path
    log_path: Path
    pid_path: Path
    lock_path: Path


def normalize_state_root(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser().resolve(strict=False)
    home = Path.home().resolve(strict=False)
    if path in {Path("/"), home}:
        raise ValueError("state root must be a dedicated child directory")
    if path == Path("/mnt") or Path("/mnt") in path.parents:
        raise ValueError("state root must live on WSL's ext4 filesystem")
    if path.exists() and not path.is_dir():
        raise ValueError(f"state root exists but is not a directory: {path}")
    return path


def runtime_paths(state_root: Path) -> RuntimePaths:
    state_root = normalize_state_root(state_root)
    runtime_dir = state_root / "runtime"
    return RuntimePaths(
        state_root=state_root,
        model_path=(
            state_root
            / "models"
            / "faster-whisper-large-v3-turbo"
            / MODEL_REVISION
        ),
        runtime_dir=runtime_dir,
        service_path=runtime_dir / SERVICE_FILENAME,
        common_path=runtime_dir / COMMON_FILENAME,
        manifest_path=state_root / MANIFEST_FILENAME,
        venv_python=state_root / "venvs" / "runtime" / "bin" / "python",
        run_dir=state_root / "run",
        log_path=state_root / "logs" / "faster-whisper.log",
        pid_path=state_root / "run" / "faster-whisper.pid",
        lock_path=state_root / "run" / "remote-faster-whisper.lock",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_snapshot(model_path: Path) -> None:
    for filename, expected in MODEL_FILES.items():
        path = model_path / filename
        if not path.is_file():
            raise IntegrityError(f"pinned Faster Whisper file is missing: {filename}")
        if path.stat().st_size != expected["size"]:
            raise IntegrityError(f"pinned Faster Whisper size mismatch: {filename}")
        if sha256_file(path) != expected["sha256"]:
            raise IntegrityError(f"pinned Faster Whisper checksum mismatch: {filename}")


def read_manifest(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise IntegrityError(f"runtime manifest is missing: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"runtime manifest is not readable JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise IntegrityError("runtime manifest must be a JSON object")
    return payload


def verify_manifest(paths: RuntimePaths) -> dict[str, Any]:
    import pwd

    manifest = read_manifest(paths.manifest_path)
    service_identity = pwd.getpwuid(os.geteuid())
    expected: dict[str, Any] = {
        "schema_version": 1,
        "deployment_role": "remote-faster-whisper-only",
        "listen_host": LISTEN_HOST,
        "listen_port": LISTEN_PORT,
        "state_root": str(paths.state_root),
        "service_user": service_identity.pw_name,
        "service_uid": service_identity.pw_uid,
        "service_gid": service_identity.pw_gid,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "max_audio_seconds": MAX_AUDIO_SECONDS,
        "max_jobs": MAX_JOBS,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise IntegrityError(f"runtime manifest {field} does not match its pin")

    expected_paths = {
        "model_path": paths.model_path,
        "service_path": paths.service_path,
        "common_path": paths.common_path,
        "venv_python": paths.venv_python,
    }
    for field, expected_path in expected_paths.items():
        recorded = Path(str(manifest.get(field) or "")).resolve(strict=False)
        if recorded != expected_path.resolve(strict=False):
            raise IntegrityError(f"runtime manifest {field} does not match its pin")

    if manifest.get("package_versions") != PACKAGE_PINS:
        raise IntegrityError("runtime manifest package versions do not match their pins")
    if manifest.get("model_files") != MODEL_FILES:
        raise IntegrityError("runtime manifest model files do not match their pins")

    for path_field, digest_field in (
        ("service_path", "service_sha256"),
        ("common_path", "common_sha256"),
    ):
        artifact = Path(str(manifest[path_field]))
        if not artifact.is_file() or sha256_file(artifact) != manifest.get(digest_field):
            raise IntegrityError(f"runtime {path_field} checksum does not match")

    verify_model_snapshot(paths.model_path)
    return manifest


def valid_run_token(value: str) -> bool:
    return bool(_RUN_TOKEN_PATTERN.fullmatch(value))
