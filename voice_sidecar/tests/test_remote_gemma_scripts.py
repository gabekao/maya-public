from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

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
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REMOTE_SCRIPTS = (
    "remote_gemma_common.sh",
    "provision_remote_gemma_wsl.sh",
    "start_remote_gemma_wsl.sh",
    "status_remote_gemma_wsl.sh",
    "stop_remote_gemma_wsl.sh",
)


def _read(name: str) -> str:
    return (SCRIPTS / name).read_text(encoding="utf-8")


def test_remote_gemma_shell_scripts_are_lf_only() -> None:
    for name in REMOTE_SCRIPTS:
        assert b"\r" not in (SCRIPTS / name).read_bytes()


def test_remote_gemma_provisioning_reuses_the_runtime_pins_without_qwen() -> None:
    common = _read("remote_gemma_common.sh")
    provisioner = _read("provision_remote_gemma_wsl.sh")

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
        assert pinned in common

    assert "models/gemma-4-12b-official-qat-q4_0" in provisioner
    assert "qwen" not in provisioner.casefold()
    assert "snapshot_download(" in provisioner
    assert "allow_patterns=[sys.argv[4], sys.argv[5]]" in provisioner
    assert "Existing Gemma artifact is not valid and was left untouched" in provisioner
    assert "-DCMAKE_CUDA_ARCHITECTURES=86" in provisioner
    assert 'export LIBRARY_PATH="${CUDA_LIBRARY_DIR}' in provisioner
    assert 'export LD_LIBRARY_PATH="${CUDA_LIBRARY_DIR}' in provisioner
    assert '-DCMAKE_BUILD_RPATH="${CUDA_LIBRARY_DIR}"' in provisioner
    assert '-DCMAKE_EXE_LINKER_FLAGS="${CUDA_LINKER_FLAGS}"' in provisioner
    assert '-DCMAKE_SHARED_LINKER_FLAGS="${CUDA_LINKER_FLAGS}"' in provisioner
    assert "-Wl,-rpath-link,${CUDA_LIBRARY_DIR}" in provisioner
    assert "-DGGML_CUDA=ON" in provisioner
    assert "--target llama-server" in provisioner
    assert '"deployment_role": "remote-gemma-only"' in provisioner
    assert '"listen_host": "127.0.0.1"' in provisioner
    assert '"listen_port": 8193' in provisioner
    assert '"service_user": service_identity.pw_name' in provisioner
    assert '"service_uid": service_identity.pw_uid' in provisioner
    assert '"service_gid": service_identity.pw_gid' in provisioner
    assert "Full remote Gemma provisioning must run as its non-root service user" in (
        provisioner
    )
    assert "remote_gemma_require_user_linger" in provisioner


def test_remote_gemma_lifecycle_is_loopback_only_and_process_owned() -> None:
    common = _read("remote_gemma_common.sh")
    launcher = _read("start_remote_gemma_wsl.sh")
    stopper = _read("stop_remote_gemma_wsl.sh")
    status = _read("status_remote_gemma_wsl.sh")

    assert 'readonly REMOTE_GEMMA_HOST="127.0.0.1"' in common
    assert 'readonly REMOTE_GEMMA_PORT="8193"' in common
    assert "maya-public-remote-gemma" in common
    for script in (common, launcher, stopper, status):
        assert "0.0.0.0" not in script

    assert launcher.index("Verifying the pinned Gemma artifacts") < launcher.index(
        "systemd-run --user"
    )
    assert '--host "${REMOTE_GEMMA_HOST}"' in launcher
    assert '--port "${REMOTE_GEMMA_PORT}"' in launcher
    assert 'GEMMA_CTX_SIZE="4096"' in launcher
    assert '--ctx-size "${GEMMA_CTX_SIZE}"' in launcher
    assert 'GEMMA_GPU_LAYERS="99"' in launcher
    assert "--parallel 1" in launcher
    assert '--n-gpu-layers "${GEMMA_GPU_LAYERS}"' in launcher
    assert launcher.count("--n-gpu-layers") == 1
    assert "--offline" in launcher
    assert "--no-webui" in launcher
    assert "systemd-run --user" in launcher
    assert "--collect" in launcher
    assert '--setenv="LD_LIBRARY_PATH=${GEMMA_LD_LIBRARY_PATH}"' in launcher
    assert '--setenv="MAYA_PUBLIC_REMOTE_GEMMA_RUN_TOKEN=${RUN_TOKEN}"' in launcher
    assert 'export XDG_RUNTIME_DIR="/run/user/${SERVICE_UID}"' in launcher
    assert "remote_gemma_require_user_linger" in launcher
    assert "remote_gemma_model_is_ready" in launcher
    assert "models/gemma-4-12b-official-qat-q4_0" in launcher
    assert "/v1/models" in common
    assert "REMOTE_GEMMA_MODEL_ID" in common
    assert "nohup" not in launcher
    assert "setsid" not in launcher
    assert "gemma-llama.log" in launcher
    assert "gemma.pid" in launcher
    assert "remote_gemma_listener_is_loopback_only" in launcher

    assert "remote_gemma_record_is_authorized" in stopper
    assert 'systemctl --user stop "${REMOTE_GEMMA_SYSTEMD_UNIT}"' in stopper
    assert "kill -TERM" not in stopper
    assert "kill -KILL" not in stopper
    assert "refusing to signal it" in stopper
    assert 'systemctl --user show "${REMOTE_GEMMA_SYSTEMD_UNIT}"' in status
    assert "remote_gemma_model_is_ready" in status
    assert "remote_gemma_listener_is_loopback_only" in status
    assert '"listener_scope"' in status


def test_remote_gemma_launcher_allows_only_the_approved_context_rungs() -> None:
    launcher = _read("start_remote_gemma_wsl.sh")
    context_case = re.search(
        r'case "\$\{GEMMA_CTX_SIZE\}" in\n\s+([0-9|]+)\)',
        launcher,
    )

    assert context_case is not None
    assert set(context_case.group(1).split("|")) == {
        "4096",
        "16384",
        "32768",
        "65536",
    }
    assert "[--ctx-size 4096|16384|32768|65536]" in launcher


def test_remote_gemma_launcher_rejects_missing_invalid_or_unapproved_contexts() -> None:
    launcher = _read("start_remote_gemma_wsl.sh")
    option_handler = """        --ctx-size)
            if (($# < 2)); then
                echo "Missing value for --ctx-size." >&2
                usage >&2
                exit 2
            fi
            GEMMA_CTX_SIZE="$2"
            shift 2
            ;;"""
    validation_block = """case "${GEMMA_CTX_SIZE}" in
    4096|16384|32768|65536)
        ;;
    *)
        echo "--ctx-size must be one of: 4096, 16384, 32768, or 65536." >&2
        exit 2
        ;;
esac"""

    assert option_handler in launcher
    assert validation_block in launcher
    assert launcher.index(validation_block) < launcher.index(
        "remote_gemma_require_wsl_ubuntu"
    )

    bash = shutil.which("bash")
    if bash is None:
        return
    repository_root = SCRIPTS.parents[1]
    script_path = "voice_sidecar/scripts/start_remote_gemma_wsl.sh"
    for invalid_value in ("", "4096x", "8192", "-1", "65537"):
        result = subprocess.run(
            [bash, script_path, "--ctx-size", invalid_value],
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2
        assert "--ctx-size must be one of" in result.stderr

    missing = subprocess.run(
        [bash, script_path, "--ctx-size"],
        cwd=repository_root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 2
    assert "Missing value for --ctx-size." in missing.stderr


def test_remote_gemma_launcher_accepts_only_canonical_gpu_layer_integers() -> None:
    launcher = _read("start_remote_gemma_wsl.sh")
    option_handler = """        --gpu-layers)
            if (($# < 2)); then
                echo "Missing value for --gpu-layers." >&2
                usage >&2
                exit 2
            fi
            GEMMA_GPU_LAYERS="$2"
            shift 2
            ;;"""
    validation_block = """if [[ ! "${GEMMA_GPU_LAYERS}" =~ ^(0|[1-9][0-9]?)$ ]]; then
    echo "--gpu-layers must be an integer from 0 through 99." >&2
    exit 2
fi"""

    assert 'GEMMA_GPU_LAYERS="99"' in launcher
    assert "[--gpu-layers 0..99]" in launcher
    assert option_handler in launcher
    assert validation_block in launcher
    assert launcher.index(validation_block) < launcher.index(
        "remote_gemma_require_wsl_ubuntu"
    )

    bash = shutil.which("bash")
    if bash is None:
        return
    repository_root = SCRIPTS.parents[1]
    script_path = "voice_sidecar/scripts/start_remote_gemma_wsl.sh"
    for allowed_value in ("0", "1", "50", "99"):
        result = subprocess.run(
            [
                bash,
                script_path,
                "--gpu-layers",
                allowed_value,
                "--ctx-size",
                "invalid-test-sentinel",
            ],
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2
        assert "--ctx-size must be one of" in result.stderr
        assert "--gpu-layers must be" not in result.stderr

    for invalid_value in ("", "-1", "100", "99.0", "01", "abc", "1e1", " 1"):
        result = subprocess.run(
            [bash, script_path, "--gpu-layers", invalid_value],
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2
        assert "--gpu-layers must be an integer from 0 through 99." in result.stderr

    missing = subprocess.run(
        [bash, script_path, "--gpu-layers"],
        cwd=repository_root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 2
    assert "Missing value for --gpu-layers." in missing.stderr


def test_remote_gemma_context_tuning_keeps_reasoning_disabled_without_a_budget() -> None:
    launcher = _read("start_remote_gemma_wsl.sh")

    assert "--reasoning off" in launcher
    assert "--reasoning on" not in launcher
    assert "--reasoning-budget" not in launcher
    assert 'echo "Context: ${GEMMA_CTX_SIZE}"' in launcher
    assert 'echo "GPU layers: ${GEMMA_GPU_LAYERS}"' in launcher
