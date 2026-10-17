from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import (
    TRANSCRIPT_SUPERVISOR_COMPUTE_TYPE,
    TRANSCRIPT_SUPERVISOR_MODEL_ID,
    TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
    TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION,
    TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION,
)

_TRANSCRIPT_SUPERVISOR_REQUIRED_FILES = {
    "config.json",
    "model.bin",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _require_ext4_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if str(resolved).startswith("/mnt/"):
        raise ValueError(f"state root must be on the WSL ext4 filesystem, not {resolved}")
    return resolved


def _snapshot_digest_manifest(
    *,
    state_root: Path,
    model_path: Path,
) -> Path:
    digest_path = state_root / "provenance" / "faster-whisper-large-v3-turbo-files.sha256"
    digest_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[str] = []
    for path in sorted(model_path.rglob("*")):
        if not path.is_file() or ".cache" in path.parts:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        rows.append(f"{digest.hexdigest()}  {path.relative_to(model_path).as_posix()}")

    temporary = digest_path.with_name(f".{digest_path.name}.{os.getpid()}.tmp")
    temporary.write_text("\n".join(rows) + "\n", encoding="utf-8")
    temporary.replace(digest_path)
    return digest_path.resolve()


def _provision_transcript_supervisor(state_root: Path) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    package_version = _package_version("faster-whisper")
    runtime_version = _package_version("ctranslate2")
    if package_version != TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION:
        raise RuntimeError(
            "faster-whisper must be pinned at "
            f"{TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION}, found {package_version}"
        )
    if runtime_version != TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION:
        raise RuntimeError(
            "ctranslate2 must be pinned at "
            f"{TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION}, found {runtime_version}"
        )

    model_path = (
        state_root
        / "models"
        / "faster-whisper-large-v3-turbo"
        / TRANSCRIPT_SUPERVISOR_MODEL_REVISION
    )
    model_path.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        token=False,
        repo_id=TRANSCRIPT_SUPERVISOR_MODEL_ID,
        revision=TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
        local_dir=model_path,
        allow_patterns=sorted(_TRANSCRIPT_SUPERVISOR_REQUIRED_FILES),
    )

    missing = sorted(
        name for name in _TRANSCRIPT_SUPERVISOR_REQUIRED_FILES if not (model_path / name).is_file()
    )
    if missing:
        raise FileNotFoundError(
            "transcript supervisor snapshot is incomplete; missing " + ", ".join(missing)
        )

    digest_manifest = _snapshot_digest_manifest(
        state_root=state_root,
        model_path=model_path,
    )
    return {
        "status": "ready",
        "role": "post_turn_transcript_correction",
        "language": "en",
        "package": "faster-whisper",
        "package_version": package_version,
        "runtime_package": "ctranslate2",
        "runtime_package_version": runtime_version,
        "model_id": TRANSCRIPT_SUPERVISOR_MODEL_ID,
        "revision": TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
        "model_path": str(model_path.resolve()),
        "digest_manifest": str(digest_manifest),
        "required_files": sorted(_TRANSCRIPT_SUPERVISOR_REQUIRED_FILES),
        "device": "cpu",
        "compute_type": TRANSCRIPT_SUPERVISOR_COMPUTE_TYPE,
    }


def _check_silero() -> dict[str, Any]:
    from silero_vad import VADIterator, load_silero_vad

    model = load_silero_vad(onnx=True)
    VADIterator(model, sampling_rate=16_000)
    return {
        "status": "ready",
        "backend": "onnx",
        "package": "silero-vad",
        "package_version": _package_version("silero-vad"),
    }


def _check_smart_turn() -> dict[str, Any]:
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import (
        LocalSmartTurnAnalyzerV3,
    )

    analyzer = LocalSmartTurnAnalyzerV3(sample_rate=16_000, cpu_count=1)
    asyncio.run(analyzer.cleanup())
    return {
        "status": "ready",
        "variant": "local_smart_turn_v3",
        "package": "pipecat-ai",
        "package_version": _package_version("pipecat-ai"),
    }


def _capture(
    name: str,
    provisioner: Any,
) -> dict[str, Any]:
    try:
        result = provisioner()
        print(f"{name}: ready")
        return result
    except Exception as exc:
        print(f"{name}: unavailable ({type(exc).__name__}: {exc})")
        return {
            "status": "unavailable",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Provision local turn detection and optional transcript refinement"
    )
    parser.add_argument("--state-root", required=True, type=Path)
    args = parser.parse_args()

    state_root = _require_ext4_path(args.state_root)

    manifest = {
        "schema_version": 3,
        "created_at": datetime.now(UTC).isoformat(),
        "created_by_pid": os.getpid(),
        "transcript_supervisor": _capture(
            "transcript_supervisor",
            lambda: _provision_transcript_supervisor(state_root),
        ),
        "silero_vad": _capture("silero_vad", _check_silero),
        "smart_turn": _capture("smart_turn", _check_smart_turn),
    }

    destination = state_root / "input_models.json"
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
