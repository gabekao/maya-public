from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from voice_sidecar.config import (
    GEMMA_MMPROJ_FILENAME,
    GEMMA_MMPROJ_SHA256,
    GEMMA_MMPROJ_SIZE,
    GEMMA_MODEL_FILENAME,
    GEMMA_MODEL_ID,
    GEMMA_MODEL_REVISION,
    GEMMA_MODEL_SHA256,
    GEMMA_MODEL_SIZE,
    LLAMA_CPP_COMMIT,
    LLAMA_CPP_RELEASE,
    TRANSCRIPT_SUPERVISOR_MODEL_ID,
    TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
    TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION,
    TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION,
)

from voice_sidecar import provision_input


def test_official_gemma_4_12b_runtime_pin_is_exact() -> None:
    assert GEMMA_MODEL_ID == "google/gemma-4-12B-it-qat-q4_0-gguf"
    assert GEMMA_MODEL_REVISION == "29d097773436b69ff9feafd636ab4cf873786537"
    assert GEMMA_MODEL_FILENAME == "gemma-4-12b-it-qat-q4_0.gguf"
    assert GEMMA_MODEL_SIZE == 6_975_879_296
    assert (
        GEMMA_MODEL_SHA256
        == "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b"
    )
    assert GEMMA_MMPROJ_FILENAME == "mmproj-gemma-4-12b-it-qat-q4_0.gguf"
    assert GEMMA_MMPROJ_SIZE == 175_115_616
    assert (
        GEMMA_MMPROJ_SHA256
        == "cb018338a7538a9814d994bfe54644c71eb7ed54e31eae2f721e45fd3c260da7"
    )


def test_wsl_launcher_is_restart_safe_and_uses_the_current_checkout() -> None:
    launcher = (
        Path(__file__).resolve().parents[1] / "scripts" / "start_wsl.sh"
    ).read_text(encoding="utf-8")

    assert "socket.SO_REUSEADDR" in launcher
    assert 'SIDECAR_SOURCE="${SIDECAR_DIR}/src"' in launcher
    assert 'export PYTHONPATH="${SIDECAR_SOURCE}' in launcher
    assert "voice-sidecar source mismatch" in launcher


def test_gemma_and_qwen_runtime_provisioning_is_pinned() -> None:
    root = Path(__file__).resolve().parents[1]
    provisioner = (root / "scripts" / "provision_wsl.sh").read_text(encoding="utf-8")
    launcher = (root / "scripts" / "start_wsl.sh").read_text(encoding="utf-8")
    stopper = (root / "scripts" / "stop_wsl.sh").read_text(encoding="utf-8")
    deploy = (root / "deploy" / "qwen3_tts_maya.yaml").read_text(encoding="utf-8")

    for pinned in (
        GEMMA_MODEL_ID,
        GEMMA_MODEL_REVISION,
        GEMMA_MODEL_FILENAME,
        str(GEMMA_MODEL_SIZE),
        GEMMA_MODEL_SHA256,
        GEMMA_MMPROJ_FILENAME,
        str(GEMMA_MMPROJ_SIZE),
        GEMMA_MMPROJ_SHA256,
        LLAMA_CPP_RELEASE,
        LLAMA_CPP_COMMIT,
    ):
        assert pinned in provisioner
        assert pinned in launcher
    assert "models/gemma-4-12b-official-qat-q4_0" in provisioner
    assert "models/gemma-4-12b-official-qat-q4_0" in launcher
    assert "snapshot_download(" in provisioner
    assert "Gemma size mismatch" in provisioner
    assert "checksum mismatch" in provisioner
    assert '"setuptools>=77.0.3,<81"' in provisioner
    assert '"${CUDA_TOOLKIT_HOME}/lib/libcublas.so"' in provisioner
    assert '"${CUDA_TOOLKIT_HOME}/lib/libcublasLt.so"' in provisioner
    assert '-DCMAKE_CUDA_COMPILER="${CUDA_COMPILER}"' in provisioner
    assert '-DCUDAToolkit_ROOT="${CUDA_TOOLKIT_HOME}"' in provisioner
    assert "-DGGML_CUDA=ON" in provisioner
    assert "--target llama-server" in provisioner
    assert 'cd -- "${LLAMA_SOURCE}"' in provisioner
    assert "moonshine" not in provisioner.casefold()
    assert (
        "moonshine"
        not in Path(provision_input.__file__).read_text(encoding="utf-8").casefold()
    )

    assert "qwen3_tts_maya.yaml" in launcher
    assert "gemma.pid" in launcher
    assert "gemma-llama.log" in launcher
    assert "127.0.0.1:8193" in launcher
    assert "--ctx-size 4096" in launcher
    assert "--parallel 1" in launcher
    assert '"${CUDA_HOME}/lib64/libcublas.so"' in launcher
    assert '"${CUDA_HOME}/lib64/libcublasLt.so"' in launcher
    assert "Qwen checksum mismatch" in launcher
    assert "checksum does not match the pin" in launcher
    assert "llama-server checksum does not match its provisioned binary" in launcher
    assert "gemma.pid" in stopper

    assert "kv_cache_memory_bytes: 1073741824" in deploy
    assert deploy.count("gpu_memory_utilization: 0.3") == 1
    assert deploy.count("max_num_seqs: 1") == 2
    assert "max_num_batched_tokens: 1024" in deploy
    assert "max_num_batched_tokens: 65536" in deploy
    assert "max_model_len: 65536" in deploy


def test_input_manifest_omits_removed_live_recognizer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        provision_input,
        "_provision_transcript_supervisor",
        lambda _state_root: {"status": "ready", "role": "optional_refinement"},
    )
    monkeypatch.setattr(
        provision_input,
        "_check_silero",
        lambda: {"status": "ready", "backend": "onnx"},
    )
    monkeypatch.setattr(
        provision_input,
        "_check_smart_turn",
        lambda: {"status": "ready", "variant": "local_smart_turn_v3"},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["maya-voice-provision-input", "--state-root", str(tmp_path)],
    )

    provision_input.main()

    manifest = json.loads((tmp_path / "input_models.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 3
    assert set(manifest) == {
        "schema_version",
        "created_at",
        "created_by_pid",
        "transcript_supervisor",
        "silero_vad",
        "smart_turn",
    }


def test_transcript_supervisor_provisioning_is_pinned_and_digestible(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setenv("HF_TOKEN", "private-token-must-not-be-used")

    def package_version(name: str) -> str | None:
        return {
            "faster-whisper": TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION,
            "ctranslate2": TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION,
        }.get(name)

    def snapshot_download(**kwargs: Any) -> None:
        captured.update(kwargs)
        destination = Path(kwargs["local_dir"])
        for name in kwargs["allow_patterns"]:
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode("utf-8"))
        ignored = destination / ".cache" / "ignored.bin"
        ignored.parent.mkdir(parents=True, exist_ok=True)
        ignored.write_bytes(b"not provenance")

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(provision_input, "_package_version", package_version)

    result = provision_input._provision_transcript_supervisor(tmp_path)

    assert captured["token"] is False
    assert captured["repo_id"] == TRANSCRIPT_SUPERVISOR_MODEL_ID
    assert captured["revision"] == TRANSCRIPT_SUPERVISOR_MODEL_REVISION
    assert captured["allow_patterns"] == sorted(
        provision_input._TRANSCRIPT_SUPERVISOR_REQUIRED_FILES
    )
    assert result["status"] == "ready"
    assert result["package_version"] == TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION
    assert result["runtime_package_version"] == TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION
    assert result["device"] == "cpu"
    assert result["compute_type"] == "int8"

    digest_rows = (
        Path(result["digest_manifest"]).read_text(encoding="utf-8").splitlines()
    )
    assert len(digest_rows) == len(
        provision_input._TRANSCRIPT_SUPERVISOR_REQUIRED_FILES
    )
    assert all(".cache" not in row for row in digest_rows)


def test_transcript_supervisor_rejects_incomplete_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        provision_input,
        "_package_version",
        lambda name: {
            "faster-whisper": TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION,
            "ctranslate2": TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION,
        }[name],
    )

    def snapshot_download(**kwargs: Any) -> None:
        destination = Path(kwargs["local_dir"])
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "config.json").write_text("{}", encoding="utf-8")

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    with pytest.raises(FileNotFoundError, match="snapshot is incomplete"):
        provision_input._provision_transcript_supervisor(tmp_path)
