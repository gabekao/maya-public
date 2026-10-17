#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=remote_gemma_common.sh
source "${SCRIPT_DIR}/remote_gemma_common.sh"

STATE_ROOT="${REMOTE_GEMMA_DEFAULT_STATE_ROOT}"
GEMMA_CTX_SIZE="4096"
GEMMA_GPU_LAYERS="99"

usage() {
    echo "Usage: $0 [--state-root PATH] [--ctx-size 4096|16384|32768|65536] [--gpu-layers 0..99]"
}

while (($#)); do
    case "$1" in
        --state-root)
            STATE_ROOT="${2:?missing --state-root value}"
            shift 2
            ;;
        --ctx-size)
            if (($# < 2)); then
                echo "Missing value for --ctx-size." >&2
                usage >&2
                exit 2
            fi
            GEMMA_CTX_SIZE="$2"
            shift 2
            ;;
        --gpu-layers)
            if (($# < 2)); then
                echo "Missing value for --gpu-layers." >&2
                usage >&2
                exit 2
            fi
            GEMMA_GPU_LAYERS="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! "${GEMMA_GPU_LAYERS}" =~ ^(0|[1-9][0-9]?)$ ]]; then
    echo "--gpu-layers must be an integer from 0 through 99." >&2
    exit 2
fi

case "${GEMMA_CTX_SIZE}" in
    4096|16384|32768|65536)
        ;;
    *)
        echo "--ctx-size must be one of: 4096, 16384, 32768, or 65536." >&2
        exit 2
        ;;
esac

remote_gemma_require_wsl_ubuntu "The remote Gemma launcher"
remote_gemma_require_systemd
if [[ "${EUID}" -eq 0 ]]; then
    echo "Start remote Gemma as the non-root user recorded by provisioning." >&2
    exit 2
fi
remote_gemma_require_user_linger
STATE_ROOT="$(remote_gemma_normalize_state_root "${STATE_ROOT}")"

SERVICE_UID="$(id -u)"
export XDG_RUNTIME_DIR="/run/user/${SERVICE_UID}"
export DBUS_SESSION_BUS_ADDRESS="unix:path=${XDG_RUNTIME_DIR}/bus"
if [[ ! -S "${XDG_RUNTIME_DIR}/bus" ]] \
    || ! systemctl --user show-environment >/dev/null 2>&1; then
    echo "The persistent systemd user manager is unavailable." >&2
    echo "Run as root: loginctl enable-linger $(id -un)" >&2
    exit 1
fi

if [[ -d /usr/lib/wsl/lib ]]; then
    export PATH="/usr/lib/wsl/lib:${PATH}"
fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "An NVIDIA GPU visible inside WSL is required for remote Gemma." >&2
    exit 1
fi

TOOLS_VENV="${STATE_ROOT}/venvs/gemma-tools"
GEMMA_MODEL_DIR="${STATE_ROOT}/models/gemma-4-12b-official-qat-q4_0/${REMOTE_GEMMA_MODEL_REVISION}"
GEMMA_MODEL_PATH="${GEMMA_MODEL_DIR}/${REMOTE_GEMMA_MODEL_FILE}"
GEMMA_MMPROJ_PATH="${GEMMA_MODEL_DIR}/${REMOTE_GEMMA_MMPROJ_FILE}"
LLAMA_SOURCE="${STATE_ROOT}/runtimes/llama.cpp/${REMOTE_GEMMA_LLAMA_CPP_COMMIT}"
LLAMA_SERVER="${LLAMA_SOURCE}/build-maya/bin/llama-server"
GEMMA_MANIFEST="${STATE_ROOT}/gemma_manifest.json"
RUN_DIR="${STATE_ROOT}/run"
GEMMA_PID_FILE="${RUN_DIR}/gemma.pid"
GEMMA_LOG="${STATE_ROOT}/logs/gemma-llama.log"

for executable in "${TOOLS_VENV}/bin/python" "${LLAMA_SERVER}"; do
    if [[ ! -x "${executable}" ]]; then
        echo "Missing ${executable}; run the remote Gemma provisioner first." >&2
        exit 1
    fi
done
for artifact in "${GEMMA_MODEL_PATH}" "${GEMMA_MMPROJ_PATH}" "${GEMMA_MANIFEST}"; do
    if [[ ! -f "${artifact}" ]]; then
        echo "Missing ${artifact}; run the remote Gemma provisioner first." >&2
        exit 1
    fi
done

echo "Verifying the pinned Gemma artifacts and llama.cpp binary..."
"${TOOLS_VENV}/bin/python" - \
    "${GEMMA_MANIFEST}" \
    "${STATE_ROOT}" \
    "$(id -un)" \
    "${SERVICE_UID}" \
    "$(id -g)" \
    "${REMOTE_GEMMA_MODEL_ID}" \
    "${REMOTE_GEMMA_MODEL_REVISION}" \
    "${GEMMA_MODEL_PATH}" \
    "${REMOTE_GEMMA_MODEL_SIZE}" \
    "${REMOTE_GEMMA_MODEL_SHA256}" \
    "${GEMMA_MMPROJ_PATH}" \
    "${REMOTE_GEMMA_MMPROJ_SIZE}" \
    "${REMOTE_GEMMA_MMPROJ_SHA256}" \
    "${REMOTE_GEMMA_LLAMA_CPP_RELEASE}" \
    "${REMOTE_GEMMA_LLAMA_CPP_COMMIT}" \
    "${LLAMA_SERVER}" \
    "${REMOTE_GEMMA_HUGGINGFACE_HUB_VERSION}" \
    "${REMOTE_GEMMA_CUDA_CCCL_VERSION}" \
    "${REMOTE_GEMMA_CUDA_CRT_VERSION}" \
    "${REMOTE_GEMMA_CUDA_NVCC_VERSION}" \
    "${REMOTE_GEMMA_CUDA_RUNTIME_VERSION}" \
    "${REMOTE_GEMMA_CUBLAS_VERSION}" \
    "${REMOTE_GEMMA_NVVM_VERSION}" <<'PY'
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if manifest.get("schema_version") != 1:
    raise SystemExit("Gemma manifest schema is not supported")
checks = {
    "deployment_role": "remote-gemma-only",
    "listen_host": "127.0.0.1",
    "listen_port": 8193,
    "state_root": str(Path(sys.argv[2]).resolve()),
    "service_user": sys.argv[3],
    "service_uid": int(sys.argv[4]),
    "service_gid": int(sys.argv[5]),
    "model_id": sys.argv[6],
    "model_revision": sys.argv[7],
    "model_size": int(sys.argv[9]),
    "model_sha256": sys.argv[10],
    "mmproj_size": int(sys.argv[12]),
    "mmproj_sha256": sys.argv[13],
    "llama_cpp_release": sys.argv[14],
    "llama_cpp_commit": sys.argv[15],
}
for field, expected in checks.items():
    if manifest.get(field) != expected:
        raise SystemExit(f"Gemma manifest {field} does not match the pin")

path_checks = {
    "model_path": Path(sys.argv[8]).resolve(),
    "mmproj_path": Path(sys.argv[11]).resolve(),
    "llama_server_path": Path(sys.argv[16]).resolve(),
}
for field, expected in path_checks.items():
    if Path(manifest.get(field, "")).resolve() != expected:
        raise SystemExit(f"Gemma manifest {field} does not match the pinned path")

for path, expected_size, expected_digest, label in (
    (path_checks["model_path"], int(sys.argv[9]), sys.argv[10], "Gemma decoder"),
    (path_checks["mmproj_path"], int(sys.argv[12]), sys.argv[13], "Gemma projector"),
):
    if not path.is_file() or path.stat().st_size != expected_size:
        raise SystemExit(f"{label} size does not match the pin")
    if sha256_file(path) != expected_digest:
        raise SystemExit(f"{label} checksum does not match the pin")

server = path_checks["llama_server_path"]
if not server.is_file():
    raise SystemExit("llama-server binary is missing")
if sha256_file(server) != manifest.get("llama_server_sha256"):
    raise SystemExit("llama-server checksum does not match its provisioned binary")

tool_names = (
    "huggingface-hub",
    "nvidia-cuda-cccl",
    "nvidia-cuda-crt",
    "nvidia-cuda-nvcc",
    "nvidia-cuda-runtime",
    "nvidia-cublas",
    "nvidia-nvvm",
)
expected_versions = sys.argv[17:24]
manifest_versions = manifest.get("tool_versions")
if not isinstance(manifest_versions, dict):
    raise SystemExit("Gemma manifest tool versions are missing")
for name, expected in zip(tool_names, expected_versions, strict=True):
    if manifest_versions.get(name) != expected:
        raise SystemExit(f"Gemma manifest {name} version does not match the pin")
    if importlib.metadata.version(name) != expected:
        raise SystemExit(f"Installed {name} version does not match the pin")
PY

if [[ "$(git -C "${LLAMA_SOURCE}" rev-parse HEAD)" \
      != "${REMOTE_GEMMA_LLAMA_CPP_COMMIT}" ]]; then
    echo "llama.cpp checkout moved away from the pinned commit." >&2
    exit 1
fi
if [[ "$(git -C "${LLAMA_SOURCE}" rev-parse \
        "refs/tags/${REMOTE_GEMMA_LLAMA_CPP_RELEASE}^{commit}")" \
      != "${REMOTE_GEMMA_LLAMA_CPP_COMMIT}" ]]; then
    echo "llama.cpp release tag no longer resolves to the pinned commit." >&2
    exit 1
fi

CUDA_HOME="$("${TOOLS_VENV}/bin/python" - <<'PY'
from pathlib import Path
import site

for site_root in site.getsitepackages():
    candidates = sorted(Path(site_root).glob("nvidia/cu*/bin/nvcc"))
    if candidates:
        print(candidates[-1].parent.parent)
        break
PY
)"
if [[ -z "${CUDA_HOME}" || ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
    echo "The pinned Gemma CUDA compiler toolchain is missing." >&2
    exit 1
fi
if [[ ! -e "${CUDA_HOME}/lib64/libcudart.so" \
      || ! -e "${CUDA_HOME}/lib64/libcublas.so" \
      || ! -e "${CUDA_HOME}/lib64/libcublasLt.so" \
      || ! -e "${CUDA_HOME}/lib64/stubs/libcuda.so" ]]; then
    echo "The pinned Gemma CUDA linker layout is incomplete." >&2
    exit 1
fi
GEMMA_LD_LIBRARY_PATH="${CUDA_HOME}/lib:/usr/lib/wsl/lib"

mkdir -p "${RUN_DIR}" "${STATE_ROOT}/logs"
exec 9>"${RUN_DIR}/remote-gemma.lock"
if ! flock -n 9; then
    echo "Another remote Gemma lifecycle command owns the run lock." >&2
    exit 1
fi

unit_property() {
    systemctl --user show "${REMOTE_GEMMA_SYSTEMD_UNIT}" \
        --property="$1" --value 2>/dev/null || true
}

RECORDED_PID=""
RECORDED_START=""
RECORDED_TOKEN=""
remote_gemma_read_pid_record \
    "${GEMMA_PID_FILE}" RECORDED_PID RECORDED_START RECORDED_TOKEN
UNIT_LOAD_STATE="$(unit_property LoadState)"
UNIT_ACTIVE_STATE="$(unit_property ActiveState)"
UNIT_MAIN_PID="$(unit_property MainPID)"
UNIT_TRANSIENT="$(unit_property Transient)"

if [[ "${UNIT_ACTIVE_STATE}" == "active" || "${UNIT_ACTIVE_STATE}" == "activating" ]]; then
    if [[ "${UNIT_TRANSIENT}" != "yes" \
          || "${UNIT_MAIN_PID}" != "${RECORDED_PID}" ]] \
        || ! remote_gemma_record_is_authorized \
            "${RECORDED_PID}" "${RECORDED_START}" "${RECORDED_TOKEN}"; then
        echo "The active ${REMOTE_GEMMA_SYSTEMD_UNIT} is not owned by this launcher." >&2
        exit 1
    fi
    if curl --fail --silent --max-time 2 \
        "http://${REMOTE_GEMMA_HOST}:${REMOTE_GEMMA_PORT}/health" >/dev/null \
        && remote_gemma_model_is_ready \
        && remote_gemma_listener_is_loopback_only; then
        echo "Remote Gemma is already healthy at http://${REMOTE_GEMMA_HOST}:${REMOTE_GEMMA_PORT}"
        exit 0
    fi
    echo "The systemd-owned Gemma process is running but not healthy; stop it before retrying." >&2
    exit 1
fi

if remote_gemma_process_matches "${RECORDED_PID}" "${RECORDED_START}"; then
    echo "The live process in ${GEMMA_PID_FILE} is not owned by the active systemd unit." >&2
    exit 1
fi
rm -f -- "${GEMMA_PID_FILE}"

if [[ -n "${UNIT_LOAD_STATE}" && "${UNIT_LOAD_STATE}" != "not-found" ]]; then
    if [[ "${UNIT_TRANSIENT}" != "yes" ]]; then
        echo "${REMOTE_GEMMA_SYSTEMD_UNIT} exists but is not the transient Maya unit." >&2
        exit 1
    fi
    systemctl --user reset-failed "${REMOTE_GEMMA_SYSTEMD_UNIT}" >/dev/null 2>&1 || true
    for _attempt in $(seq 1 50); do
        [[ "$(unit_property LoadState)" == "not-found" ]] && break
        sleep 0.1
    done
    if [[ "$(unit_property LoadState)" != "not-found" ]]; then
        echo "The previous transient Gemma unit has not unloaded yet." >&2
        exit 1
    fi
fi

if ! "${TOOLS_VENV}/bin/python" - "${REMOTE_GEMMA_HOST}" "${REMOTE_GEMMA_PORT}" <<'PY'
import socket
import sys

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((sys.argv[1], int(sys.argv[2])))
PY
then
    echo "Loopback port ${REMOTE_GEMMA_PORT} is already in use." >&2
    exit 1
fi

RUN_TOKEN=""
IFS= read -r RUN_TOKEN </proc/sys/kernel/random/uuid
if [[ ! "${RUN_TOKEN}" =~ ^[0-9a-f-]{36}$ ]]; then
    echo "Could not create a valid remote Gemma run token." >&2
    exit 1
fi
printf '\n[%s] Starting %s at revision %s under %s\n' \
    "$(date --iso-8601=seconds)" \
    "${REMOTE_GEMMA_MODEL_ID}" \
    "${REMOTE_GEMMA_MODEL_REVISION}" \
    "${REMOTE_GEMMA_SYSTEMD_UNIT}" >>"${GEMMA_LOG}"

systemd-run --user \
    --quiet \
    --collect \
    --unit="${REMOTE_GEMMA_SYSTEMD_UNIT}" \
    --description="Maya remote Gemma bridge runtime" \
    --service-type=exec \
    --working-directory="${STATE_ROOT}" \
    --setenv="MAYA_PUBLIC_REMOTE_GEMMA_RUN_TOKEN=${RUN_TOKEN}" \
    --setenv="LD_LIBRARY_PATH=${GEMMA_LD_LIBRARY_PATH}" \
    --setenv="NO_PROXY=127.0.0.1,localhost,::1" \
    --property="KillMode=control-group" \
    --property="Restart=no" \
    --property="TimeoutStopSec=10s" \
    --property="UMask=0077" \
    --property="NoNewPrivileges=yes" \
    --property="PrivateTmp=yes" \
    --property="StandardOutput=append:${GEMMA_LOG}" \
    --property="StandardError=append:${GEMMA_LOG}" \
    "${LLAMA_SERVER}" \
    --model "${GEMMA_MODEL_PATH}" \
    --mmproj "${GEMMA_MMPROJ_PATH}" \
    --alias "${REMOTE_GEMMA_MODEL_ID}" \
    --host "${REMOTE_GEMMA_HOST}" \
    --port "${REMOTE_GEMMA_PORT}" \
    --ctx-size "${GEMMA_CTX_SIZE}" \
    --parallel 1 \
    --n-gpu-layers "${GEMMA_GPU_LAYERS}" \
    --flash-attn on \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --jinja \
    --reasoning off \
    --offline \
    --no-webui

cleanup_failed_start() {
    set +e
    local main_pid
    main_pid="$(unit_property MainPID)"
    if [[ -n "${main_pid}" ]] \
        && remote_gemma_process_has_token "${main_pid}" "${RUN_TOKEN}"; then
        systemctl --user stop "${REMOTE_GEMMA_SYSTEMD_UNIT}" >/dev/null 2>&1 || true
    fi
    if [[ -f "${GEMMA_PID_FILE}" ]]; then
        read -r _pid _start token <"${GEMMA_PID_FILE}" || true
        if [[ "${token:-}" == "${RUN_TOKEN}" ]]; then
            rm -f -- "${GEMMA_PID_FILE}"
        fi
    fi
}
START_SUCCEEDED=0
trap 'if ((START_SUCCEEDED == 0)); then cleanup_failed_start; fi' EXIT

GEMMA_PID=""
for _attempt in $(seq 1 100); do
    GEMMA_PID="$(unit_property MainPID)"
    if [[ "${GEMMA_PID}" =~ ^[1-9][0-9]*$ ]] \
        && remote_gemma_process_has_token "${GEMMA_PID}" "${RUN_TOKEN}"; then
        break
    fi
    sleep 0.05
done
if [[ ! "${GEMMA_PID}" =~ ^[1-9][0-9]*$ ]] \
    || ! remote_gemma_process_has_token "${GEMMA_PID}" "${RUN_TOKEN}"; then
    echo "systemd did not retain a token-owned Gemma process." >&2
    tail -n 80 "${GEMMA_LOG}" >&2 || true
    exit 1
fi
START_TICKS="$(remote_gemma_process_start_ticks "${GEMMA_PID}")"
TEMPORARY_PID_FILE="${GEMMA_PID_FILE}.${RUN_TOKEN}.tmp"
printf '%s %s %s\n' "${GEMMA_PID}" "${START_TICKS}" "${RUN_TOKEN}" \
    >"${TEMPORARY_PID_FILE}"
mv -f -- "${TEMPORARY_PID_FILE}" "${GEMMA_PID_FILE}"

for _attempt in $(seq 1 300); do
    if [[ "$(unit_property MainPID)" != "${GEMMA_PID}" ]] \
        || ! remote_gemma_process_matches "${GEMMA_PID}" "${START_TICKS}"; then
        echo "Gemma exited during startup. Recent log output:" >&2
        tail -n 80 "${GEMMA_LOG}" >&2 || true
        exit 1
    fi
    if curl --fail --silent --max-time 2 \
        "http://${REMOTE_GEMMA_HOST}:${REMOTE_GEMMA_PORT}/health" >/dev/null \
        && remote_gemma_model_is_ready; then
        break
    fi
    sleep 1
done
if ! curl --fail --silent --max-time 2 \
    "http://${REMOTE_GEMMA_HOST}:${REMOTE_GEMMA_PORT}/health" >/dev/null \
    || ! remote_gemma_model_is_ready; then
    echo "Gemma did not become healthy within 5 minutes." >&2
    tail -n 80 "${GEMMA_LOG}" >&2 || true
    exit 1
fi
if ! remote_gemma_listener_is_loopback_only; then
    echo "Gemma listener scope is not exclusively 127.0.0.1; stopping it." >&2
    exit 1
fi

START_SUCCEEDED=1
trap - EXIT
echo "Remote Gemma is healthy at http://${REMOTE_GEMMA_HOST}:${REMOTE_GEMMA_PORT}"
echo "Context: ${GEMMA_CTX_SIZE}"
echo "GPU layers: ${GEMMA_GPU_LAYERS}"
echo "Owner: systemd --user ${REMOTE_GEMMA_SYSTEMD_UNIT}"
echo "PID record: ${GEMMA_PID_FILE}"
echo "Log: ${GEMMA_LOG}"
