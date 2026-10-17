#!/usr/bin/env bash
set -Eeuo pipefail

MODEL_ID="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
MODEL_REVISION="0c0e3051f131929182e2c023b9537f8b1c68adfe"
GEMMA_MODEL_ID="google/gemma-4-12B-it-qat-q4_0-gguf"
GEMMA_MODEL_REVISION="29d097773436b69ff9feafd636ab4cf873786537"
GEMMA_MODEL_FILE="gemma-4-12b-it-qat-q4_0.gguf"
GEMMA_MODEL_SIZE="6975879296"
GEMMA_MODEL_SHA256="93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b"
GEMMA_MMPROJ_FILE="mmproj-gemma-4-12b-it-qat-q4_0.gguf"
GEMMA_MMPROJ_SIZE="175115616"
GEMMA_MMPROJ_SHA256="cb018338a7538a9814d994bfe54644c71eb7ed54e31eae2f721e45fd3c260da7"
LLAMA_CPP_RELEASE="b10280"
LLAMA_CPP_COMMIT="61881b1f7f0b13d9e46d561fc25afcd6bbaec479"
STATE_ROOT="${HOME}/.local/share/maya-public-voice-sidecar"
GEMMA_RUNTIME="external"
GEMMA_HTTP_URL=""
FASTER_WHISPER_ENABLED="true"
FASTER_WHISPER_EMBEDDED="true"
FASTER_WHISPER_HTTP_URL="http://127.0.0.1:18195"
FASTER_WHISPER_TIMEOUT_SECONDS="30.0"
TRANSCRIPT_REFINEMENT_ENABLED="false"
GEMMA_TRANSCRIPTION_ENABLED="false"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SIDECAR_DIR="$(readlink -m "${SCRIPT_DIR}/..")"
SIDECAR_SOURCE="${SIDECAR_DIR}/src"

usage() {
    echo "Usage: $0 [--state-root PATH] [--gemma-runtime disabled|managed-local|external] [--gemma-url LOOPBACK_URL] [--faster-whisper-enabled true|false] [--faster-whisper-embedded true|false] [--disable-faster-whisper] [--faster-whisper-url LOOPBACK_URL] [--faster-whisper-timeout-seconds SECONDS] [--transcript-refinement-enabled true|false] [--gemma-transcription-enabled true|false]"
}

while (($#)); do
    case "$1" in
        --state-root)
            STATE_ROOT="${2:?missing --state-root value}"
            shift 2
            ;;
        --gemma-runtime)
            GEMMA_RUNTIME="${2:?missing --gemma-runtime value}"
            shift 2
            ;;
        --gemma-url)
            GEMMA_HTTP_URL="${2:?missing --gemma-url value}"
            shift 2
            ;;
        --faster-whisper-enabled)
            FASTER_WHISPER_ENABLED="${2:?missing --faster-whisper-enabled value}"
            shift 2
            ;;
        --faster-whisper-embedded)
            FASTER_WHISPER_EMBEDDED="${2:?missing --faster-whisper-embedded value}"
            shift 2
            ;;
        --disable-faster-whisper)
            FASTER_WHISPER_ENABLED="false"
            shift
            ;;
        --faster-whisper-url)
            FASTER_WHISPER_HTTP_URL="${2:?missing --faster-whisper-url value}"
            shift 2
            ;;
        --faster-whisper-timeout-seconds)
            FASTER_WHISPER_TIMEOUT_SECONDS="${2:?missing --faster-whisper-timeout-seconds value}"
            shift 2
            ;;
        --transcript-refinement-enabled)
            TRANSCRIPT_REFINEMENT_ENABLED="${2:?missing --transcript-refinement-enabled value}"
            shift 2
            ;;
        --gemma-transcription-enabled)
            GEMMA_TRANSCRIPTION_ENABLED="${2:?missing --gemma-transcription-enabled value}"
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

if [[ "${GEMMA_RUNTIME}" != "disabled" \
      && "${GEMMA_RUNTIME}" != "managed-local" \
      && "${GEMMA_RUNTIME}" != "external" ]]; then
    echo "--gemma-runtime must be disabled, managed-local, or external." >&2
    exit 2
fi
if [[ "${FASTER_WHISPER_ENABLED}" != "true" \
      && "${FASTER_WHISPER_ENABLED}" != "false" ]]; then
    echo "--faster-whisper-enabled must be true or false." >&2
    exit 2
fi
if [[ "${FASTER_WHISPER_EMBEDDED}" != "true" \
      && "${FASTER_WHISPER_EMBEDDED}" != "false" ]]; then
    echo "--faster-whisper-embedded must be true or false." >&2
    exit 2
fi
if [[ "${GEMMA_TRANSCRIPTION_ENABLED}" != "true" \
      && "${GEMMA_TRANSCRIPTION_ENABLED}" != "false" ]]; then
    echo "--gemma-transcription-enabled must be true or false." >&2
    exit 2
fi
if [[ "${TRANSCRIPT_REFINEMENT_ENABLED}" != "true" \
      && "${TRANSCRIPT_REFINEMENT_ENABLED}" != "false" ]]; then
    echo "--transcript-refinement-enabled must be true or false." >&2
    exit 2
fi
if [[ -z "${GEMMA_HTTP_URL}" ]]; then
    if [[ "${GEMMA_RUNTIME}" == "external" ]]; then
        GEMMA_HTTP_URL="http://127.0.0.1:18193"
    else
        GEMMA_HTTP_URL="http://127.0.0.1:8193"
    fi
fi

if [[ "$(uname -s)" != "Linux" ]] || ! grep -qi microsoft /proc/version; then
    echo "This launcher must run inside WSL." >&2
    exit 2
fi
DISTRO_RELEASE="$(. /etc/os-release; printf '%s:%s' "${ID}" "${VERSION_ID}")"
if [[ "${DISTRO_RELEASE}" != "ubuntu:24.04" ]]; then
    echo "This launcher requires Ubuntu 24.04, found ${DISTRO_RELEASE}." >&2
    exit 2
fi

if [[ "${STATE_ROOT}" == "~" || "${STATE_ROOT}" == "~/"* ]]; then
    STATE_ROOT="${HOME}${STATE_ROOT:1}"
fi
STATE_ROOT="$(readlink -m "${STATE_ROOT}")"
if [[ "${STATE_ROOT}" == / || "${STATE_ROOT}" == "${HOME}" ]]; then
    echo "State root must be a dedicated child directory, not / or the home directory." >&2
    exit 2
fi
if [[ "${STATE_ROOT}" == /mnt/* || "${STATE_ROOT}" == /mnt ]]; then
    echo "State root must be on WSL's ext4 filesystem, not under /mnt." >&2
    exit 2
fi
if [[ ! -f "${SIDECAR_SOURCE}/voice_sidecar/__main__.py" ]]; then
    echo "The checked-out voice-sidecar source is missing from ${SIDECAR_SOURCE}." >&2
    exit 1
fi

if [[ -d /usr/lib/wsl/lib ]]; then
    export PATH="/usr/lib/wsl/lib:${PATH}"
fi
QWEN_VENV="${STATE_ROOT}/venvs/qwen"
GATEWAY_VENV="${STATE_ROOT}/venvs/gateway"
MODEL_DIR="${STATE_ROOT}/models/qwen3-tts-12hz-1.7b-customvoice/${MODEL_REVISION}"
MODEL_MANIFEST="${STATE_ROOT}/model_manifest.json"
GEMMA_MODEL_DIR="${STATE_ROOT}/models/gemma-4-12b-official-qat-q4_0/${GEMMA_MODEL_REVISION}"
GEMMA_MODEL_PATH="${GEMMA_MODEL_DIR}/${GEMMA_MODEL_FILE}"
GEMMA_MMPROJ_PATH="${GEMMA_MODEL_DIR}/${GEMMA_MMPROJ_FILE}"
GEMMA_MANIFEST="${STATE_ROOT}/gemma_manifest.json"
LLAMA_SERVER="${STATE_ROOT}/runtimes/llama.cpp/${LLAMA_CPP_COMMIT}/build-maya/bin/llama-server"

required_executables=(
    "${QWEN_VENV}/bin/python"
    "${QWEN_VENV}/bin/vllm"
    "${GATEWAY_VENV}/bin/python"
)
if [[ "${GEMMA_RUNTIME}" == "managed-local" ]]; then
    required_executables+=("${LLAMA_SERVER}")
fi
for executable in "${required_executables[@]}"; do
    if [[ ! -x "${executable}" ]]; then
        echo "Missing ${executable}; run the provisioner first." >&2
        exit 1
    fi
done
if [[ ! -f "${MODEL_DIR}/config.json" || ! -f "${MODEL_MANIFEST}" ]]; then
    echo "The pinned model snapshot or manifest is missing; run the provisioner." >&2
    exit 1
fi
if [[ "${GEMMA_RUNTIME}" == "managed-local" ]] && {
    [[ ! -f "${GEMMA_MODEL_PATH}" ]] ||
        [[ ! -f "${GEMMA_MMPROJ_PATH}" ]] ||
        [[ ! -f "${GEMMA_MANIFEST}" ]]
}; then
    echo "The pinned Gemma snapshot, projector, or manifest is missing; run the provisioner." >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "An NVIDIA GPU visible inside WSL is required for Qwen3-TTS." >&2
    exit 1
fi

GEMMA_HTTP_URL="$("${GATEWAY_VENV}/bin/python" - "${GEMMA_HTTP_URL}" <<'PY'
import ipaddress
import sys
from urllib.parse import urlsplit

value = sys.argv[1]
parsed = urlsplit(value)
if (
    parsed.scheme != "http"
    or parsed.username
    or parsed.password
    or parsed.hostname is None
    or parsed.path not in {"", "/"}
    or parsed.query
    or parsed.fragment
):
    raise SystemExit("--gemma-url must be a loopback HTTP origin")
try:
    address = ipaddress.ip_address(parsed.hostname)
    port = parsed.port
except ValueError as exc:
    raise SystemExit("--gemma-url must contain a valid loopback IP and port") from exc
if not address.is_loopback or port is None:
    raise SystemExit("--gemma-url must contain a loopback IP and explicit port")
print(value.rstrip("/"))
PY
)"
if [[ "${GEMMA_RUNTIME}" == "managed-local" \
      && "${GEMMA_HTTP_URL}" != "http://127.0.0.1:8193" ]]; then
    echo "Managed-local Gemma requires --gemma-url http://127.0.0.1:8193." >&2
    exit 2
fi
if [[ "${FASTER_WHISPER_ENABLED}" == "true" ]]; then
    FASTER_WHISPER_HTTP_URL="$("${GATEWAY_VENV}/bin/python" - \
        "${FASTER_WHISPER_HTTP_URL}" <<'PY'
import ipaddress
import sys
from urllib.parse import urlsplit

value = sys.argv[1]
parsed = urlsplit(value)
if (
    parsed.scheme != "http"
    or parsed.username
    or parsed.password
    or parsed.hostname is None
    or parsed.path not in {"", "/"}
    or parsed.query
    or parsed.fragment
):
    raise SystemExit("--faster-whisper-url must be a loopback HTTP origin")
try:
    address = ipaddress.ip_address(parsed.hostname)
    port = parsed.port
except ValueError as exc:
    raise SystemExit(
        "--faster-whisper-url must contain a valid loopback IP and port"
    ) from exc
if not address.is_loopback or port is None:
    raise SystemExit(
        "--faster-whisper-url must contain a loopback IP and explicit port"
    )
print(value.rstrip("/"))
PY
)"
    FASTER_WHISPER_TIMEOUT_SECONDS="$("${GATEWAY_VENV}/bin/python" - \
        "${FASTER_WHISPER_TIMEOUT_SECONDS}" <<'PY'
import math
import sys

try:
    value = float(sys.argv[1])
except ValueError as exc:
    raise SystemExit(
        "--faster-whisper-timeout-seconds must be a number"
    ) from exc
if not math.isfinite(value) or not 0.25 <= value <= 30.0:
    raise SystemExit(
        "--faster-whisper-timeout-seconds must be between 0.25 and 30.0"
    )
print(format(value, ".15g"))
PY
)"
else
    # A disabled recognizer never inspects inactive remote-only values.
    FASTER_WHISPER_HTTP_URL="http://127.0.0.1:18195"
    FASTER_WHISPER_TIMEOUT_SECONDS="30"
fi

"${QWEN_VENV}/bin/python" - \
    "${MODEL_MANIFEST}" "${MODEL_ID}" "${MODEL_REVISION}" "${MODEL_DIR}" \
    "${GEMMA_MANIFEST}" "${GEMMA_MODEL_ID}" "${GEMMA_MODEL_REVISION}" \
    "${GEMMA_MODEL_PATH}" "${GEMMA_MODEL_SIZE}" "${GEMMA_MODEL_SHA256}" \
    "${GEMMA_MMPROJ_PATH}" "${GEMMA_MMPROJ_SIZE}" "${GEMMA_MMPROJ_SHA256}" \
    "${LLAMA_CPP_RELEASE}" "${LLAMA_CPP_COMMIT}" "${LLAMA_SERVER}" \
    "${GEMMA_RUNTIME}" <<'PY'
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
expected_model = sys.argv[2]
expected_revision = sys.argv[3]
expected_path = Path(sys.argv[4]).resolve()
if manifest.get("model_id") != expected_model:
    raise SystemExit("model manifest ID does not match the pinned model")
if manifest.get("revision") != expected_revision:
    raise SystemExit("model manifest revision does not match the pinned revision")
if Path(manifest.get("model_path", "")).resolve() != expected_path:
    raise SystemExit("model manifest path does not match the configured snapshot")
expected_qwen_digest_path = (
    expected_path.parents[2] / "provenance" / "qwen-model-files.sha256"
).resolve()
qwen_digest_path = Path(manifest.get("digest_manifest", "")).resolve()
if qwen_digest_path != expected_qwen_digest_path or not qwen_digest_path.is_file():
    raise SystemExit("Qwen digest manifest is missing or outside its pinned location")
expected_qwen_files: dict[str, str] = {}
for line in qwen_digest_path.read_text(encoding="utf-8").splitlines():
    digest, separator, relative = line.partition("  ")
    relative_path = Path(relative)
    if (
        not separator
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or relative_path.is_absolute()
        or ".." in relative_path.parts
        or not relative
    ):
        raise SystemExit("Qwen digest manifest contains an invalid row")
    expected_qwen_files[relative_path.as_posix()] = digest
actual_qwen_files = {
    path.relative_to(expected_path).as_posix()
    for path in expected_path.rglob("*")
    if path.is_file() and ".cache" not in path.parts
}
if actual_qwen_files != set(expected_qwen_files):
    raise SystemExit("Qwen snapshot files do not match the provisioned digest manifest")
for relative, expected_digest in sorted(expected_qwen_files.items()):
    if sha256_file(expected_path / relative) != expected_digest:
        raise SystemExit(f"Qwen checksum mismatch for {relative}")
if importlib.metadata.version("vllm") != "0.26.0":
    raise SystemExit("vllm is not pinned at 0.26.0")
if importlib.metadata.version("vllm-omni") != "0.26.0":
    raise SystemExit("vllm-omni is not pinned at 0.26.0")

if sys.argv[17] != "managed-local":
    raise SystemExit(0)

gemma = json.loads(Path(sys.argv[5]).read_text(encoding="utf-8"))
checks = {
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
    if gemma.get(field) != expected:
        raise SystemExit(f"Gemma manifest {field} is not pinned correctly")
path_checks = {
    "model_path": Path(sys.argv[8]).resolve(),
    "mmproj_path": Path(sys.argv[11]).resolve(),
    "llama_server_path": Path(sys.argv[16]).resolve(),
}
for field, expected in path_checks.items():
    if Path(gemma.get(field, "")).resolve() != expected:
        raise SystemExit(f"Gemma manifest {field} does not match the runtime")
model_path = path_checks["model_path"]
mmproj_path = path_checks["mmproj_path"]
server_path = path_checks["llama_server_path"]
for path, expected_size, expected_digest, label in (
    (model_path, int(sys.argv[9]), sys.argv[10], "Gemma decoder"),
    (mmproj_path, int(sys.argv[12]), sys.argv[13], "Gemma projector"),
):
    if not path.is_file() or path.stat().st_size != expected_size:
        raise SystemExit(f"{label} size does not match the pin")
    if sha256_file(path) != expected_digest:
        raise SystemExit(f"{label} checksum does not match the pin")
if not server_path.is_file():
    raise SystemExit("llama-server binary is missing")
if sha256_file(server_path) != gemma.get("llama_server_sha256"):
    raise SystemExit("llama-server checksum does not match its provisioned binary")
PY

RUN_DIR="${STATE_ROOT}/run"
SUPERVISOR_PID_FILE="${RUN_DIR}/supervisor.pid"
QWEN_PID_FILE="${RUN_DIR}/qwen.pid"
GEMMA_PID_FILE="${RUN_DIR}/gemma.pid"
GATEWAY_PID_FILE="${RUN_DIR}/gateway.pid"
mkdir -p "${RUN_DIR}"

process_start_ticks() {
    local pid="$1"
    local stat_line
    local stat_tail
    local -a stat_fields
    [[ "${pid}" =~ ^[0-9]+$ && -r "/proc/${pid}/stat" ]] || return 1
    stat_line="$(<"/proc/${pid}/stat")"
    stat_tail="${stat_line##*) }"
    read -r -a stat_fields <<<"${stat_tail}"
    ((${#stat_fields[@]} > 19)) || return 1
    printf '%s\n' "${stat_fields[19]}"
}

record_is_live() {
    local record="$1"
    local pid
    local expected_start
    local token
    local actual_start
    [[ -f "${record}" ]] || return 1
    read -r pid expected_start token <"${record}" || return 1
    [[ "${pid}" =~ ^[0-9]+$ && "${expected_start}" =~ ^[0-9]+$ ]] || return 1
    actual_start="$(process_start_ticks "${pid}")" || return 1
    [[ "${actual_start}" == "${expected_start}" ]]
}

exec 9>"${RUN_DIR}/supervisor.lock"
if ! flock -n 9; then
    echo "Another Maya voice-sidecar supervisor still owns the run lock." >&2
    exit 1
fi

stale_records=(
    "${SUPERVISOR_PID_FILE}"
    "${QWEN_PID_FILE}"
    "${GATEWAY_PID_FILE}"
)
if [[ "${GEMMA_RUNTIME}" == "managed-local" ]]; then
    stale_records+=("${GEMMA_PID_FILE}")
fi
for stale_record in "${stale_records[@]}"; do
    if record_is_live "${stale_record}"; then
        echo "A recorded voice-sidecar process is still active. Run Stop-VoiceSidecar.ps1 first." >&2
        exit 1
    fi
    rm -f -- "${stale_record}"
done

RUN_TOKEN=""
IFS= read -r RUN_TOKEN </proc/sys/kernel/random/uuid
if [[ ! "${RUN_TOKEN}" =~ ^[0-9a-f-]{36}$ ]]; then
    echo "Could not create a valid run token." >&2
    exit 1
fi
QWEN_PID=""
GEMMA_PID=""
GATEWAY_PID=""

write_pid_record() {
    local destination="$1"
    local pid="$2"
    local start_ticks
    local temporary
    start_ticks="$(process_start_ticks "${pid}")"
    temporary="${destination}.${RUN_TOKEN}.tmp"
    printf '%s %s %s\n' "${pid}" "${start_ticks}" "${RUN_TOKEN}" >"${temporary}"
    mv -f -- "${temporary}" "${destination}"
}

remove_owned_record() {
    local record="$1"
    local pid
    local start_ticks
    local token
    [[ -f "${record}" ]] || return 0
    read -r pid start_ticks token <"${record}" || return 0
    if [[ "${token}" == "${RUN_TOKEN}" ]]; then
        rm -f -- "${record}"
    fi
}

cleanup() {
    local pid
    local any_running
    local -a supervised_pids=("${GATEWAY_PID}" "${QWEN_PID}")
    if [[ "${GEMMA_RUNTIME}" == "managed-local" ]]; then
        supervised_pids=("${GATEWAY_PID}" "${GEMMA_PID}" "${QWEN_PID}")
    fi
    set +e
    for pid in "${supervised_pids[@]}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill -- "-${pid}" 2>/dev/null || kill "${pid}" 2>/dev/null || true
        fi
    done
    for _attempt in $(seq 1 40); do
        any_running=0
        for pid in "${supervised_pids[@]}"; do
            if [[ -n "${pid}" ]] && kill -0 -- "-${pid}" 2>/dev/null; then
                any_running=1
            fi
        done
        ((any_running == 0)) && break
        sleep 0.25
    done
    for pid in "${supervised_pids[@]}"; do
        if [[ -n "${pid}" ]] && kill -0 -- "-${pid}" 2>/dev/null; then
            kill -KILL -- "-${pid}" 2>/dev/null || true
        fi
    done
    for pid in "${supervised_pids[@]}"; do
        if [[ -n "${pid}" ]]; then
            wait "${pid}" 2>/dev/null || true
        fi
    done
    remove_owned_record "${GATEWAY_PID_FILE}"
    if [[ "${GEMMA_RUNTIME}" == "managed-local" ]]; then
        remove_owned_record "${GEMMA_PID_FILE}"
    fi
    remove_owned_record "${QWEN_PID_FILE}"
    remove_owned_record "${SUPERVISOR_PID_FILE}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 0' TERM
write_pid_record "${SUPERVISOR_PID_FILE}" "$$"

check_port() {
    "${GATEWAY_VENV}/bin/python" - "$1" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    # Match uvicorn's listener semantics. Without SO_REUSEADDR, a clean
    # restart can mistake a released listener's TCP shutdown state for a
    # still-running service and abort before the gateway is launched.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
PY
}

if ! check_port 8191; then
    echo "Loopback port 8191 is already in use." >&2
    exit 1
fi
if ! check_port 8192; then
    echo "Loopback port 8192 is already in use." >&2
    exit 1
fi
if [[ "${GEMMA_RUNTIME}" == "managed-local" ]] && ! check_port 8193; then
    echo "Loopback port 8193 is already in use." >&2
    exit 1
fi

export HF_HOME="${STATE_ROOT}/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export XDG_CACHE_HOME="${STATE_ROOT}/cache"
export PIP_CACHE_DIR="${STATE_ROOT}/cache/pip"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="${NO_PROXY}"
export TORCH_HOME="${STATE_ROOT}/cache/torch"
export VLLM_CACHE_ROOT="${STATE_ROOT}/cache/vllm"
export SPEAKER_SAMPLES_DIR="${STATE_ROOT}/speakers"

# vLLM's CUDA 13 wheels carry the matching compiler toolchain inside the
# environment. FlashInfer JITs its sampling kernels on first launch and only
# discovers that toolchain through CUDA_HOME/PATH.
CUDA_HOME="$("${QWEN_VENV}/bin/python" - <<'PY'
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
    echo "The Qwen environment is missing its CUDA compiler toolchain; run the provisioner again." >&2
    exit 1
fi
if [[ ! -e "${CUDA_HOME}/lib64/libcudart.so" ||
      ! -e "${CUDA_HOME}/lib64/libcublas.so" ||
      ! -e "${CUDA_HOME}/lib64/libcublasLt.so" ||
      ! -e "${CUDA_HOME}/lib64/stubs/libcuda.so" ]]; then
    echo "The Qwen CUDA linker layout is incomplete; run the provisioner again." >&2
    exit 1
fi
export CUDA_HOME
export CUDA_PATH="${CUDA_HOME}"
export PATH="${CUDA_HOME}/bin:${PATH}"

export MAYA_PUBLIC_VOICE_HOST="127.0.0.1"
export MAYA_PUBLIC_VOICE_PORT="8191"
export MAYA_PUBLIC_VOICE_VLLM_HTTP="http://127.0.0.1:8192"
export MAYA_PUBLIC_VOICE_VLLM_WS="ws://127.0.0.1:8192/v1/audio/speech/stream"
export MAYA_PUBLIC_VOICE_GEMMA_RUNTIME_MODE="${GEMMA_RUNTIME}"
export MAYA_PUBLIC_VOICE_GEMMA_HTTP="${GEMMA_HTTP_URL}"
export MAYA_PUBLIC_VOICE_FASTER_WHISPER_ENABLED="${FASTER_WHISPER_ENABLED}"
export MAYA_PUBLIC_VOICE_FASTER_WHISPER_EMBEDDED="${FASTER_WHISPER_EMBEDDED}"
export MAYA_PUBLIC_VOICE_FASTER_WHISPER_HTTP="${FASTER_WHISPER_HTTP_URL}"
export MAYA_PUBLIC_VOICE_FASTER_WHISPER_TIMEOUT_SECONDS="${FASTER_WHISPER_TIMEOUT_SECONDS}"
export MAYA_PUBLIC_VOICE_TRANSCRIPT_REFINEMENT_ENABLED="${TRANSCRIPT_REFINEMENT_ENABLED}"
export MAYA_PUBLIC_VOICE_GEMMA_TRANSCRIPTION_ENABLED="${GEMMA_TRANSCRIPTION_ENABLED}"
export MAYA_PUBLIC_VOICE_MODEL_ID="${MODEL_ID}"
export MAYA_PUBLIC_VOICE_MODEL_REVISION="${MODEL_REVISION}"
export MAYA_PUBLIC_VOICE_MODEL_PATH="${MODEL_DIR}"
export MAYA_PUBLIC_VOICE_GEMMA_MODEL_ID="${GEMMA_MODEL_ID}"
export MAYA_PUBLIC_VOICE_GEMMA_MODEL_REVISION="${GEMMA_MODEL_REVISION}"
if [[ "${GEMMA_RUNTIME}" == "managed-local" ]]; then
    export MAYA_PUBLIC_VOICE_GEMMA_MODEL_PATH="${GEMMA_MODEL_PATH}"
    export MAYA_PUBLIC_VOICE_GEMMA_MMPROJ_PATH="${GEMMA_MMPROJ_PATH}"
else
    unset MAYA_PUBLIC_VOICE_GEMMA_MODEL_PATH MAYA_PUBLIC_VOICE_GEMMA_MMPROJ_PATH
fi
export MAYA_PUBLIC_VOICE_DEFAULT_VOICE="Ryan"
export MAYA_PUBLIC_VOICE_DEFAULT_LANGUAGE="English"
export MAYA_PUBLIC_VOICE_STATE_ROOT="${STATE_ROOT}"
export MAYA_PUBLIC_VOICE_INPUT_MODELS_MANIFEST="${STATE_ROOT}/input_models.json"
export MAYA_PUBLIC_VOICE_MAX_TURN_SECONDS="240"
export MAYA_PUBLIC_VOICE_RUN_TOKEN="${RUN_TOKEN}"
export MAYA_PUBLIC_VOICE_STARTED_AT_EPOCH="$(date +%s)"
# Dependencies remain pinned in the ext4 virtual environment, while gateway
# code comes from the current checkout. This prevents start/restart from
# silently running an older wheel after the repository protocol changes.
export PYTHONPATH="${SIDECAR_SOURCE}${PYTHONPATH:+:${PYTHONPATH}}"

"${GATEWAY_VENV}/bin/python" - "${SIDECAR_SOURCE}" <<'PY'
import sys
from pathlib import Path

import voice_sidecar

expected = (Path(sys.argv[1]) / "voice_sidecar").resolve()
loaded = Path(voice_sidecar.__file__).resolve().parent
if loaded != expected:
    raise SystemExit(
        f"voice-sidecar source mismatch: expected {expected}, loaded {loaded}"
    )
PY

DEPLOY_CONFIG="${SIDECAR_DIR}/deploy/qwen3_tts_maya.yaml"
if [[ ! -f "${DEPLOY_CONFIG}" ]]; then
    echo "Repository-owned Qwen deploy config is missing: ${DEPLOY_CONFIG}" >&2
    exit 1
fi

mkdir -p "${STATE_ROOT}/logs"
QWEN_LOG="${STATE_ROOT}/logs/qwen-vllm.log"
GEMMA_LOG="${STATE_ROOT}/logs/gemma-llama.log"
GATEWAY_LOG="${STATE_ROOT}/logs/gateway.log"

echo "Starting pinned Qwen3-TTS on 127.0.0.1:8192..."
setsid "${QWEN_VENV}/bin/vllm" serve "${MODEL_DIR}" \
    --served-model-name "${MODEL_ID}" \
    --deploy-config "${DEPLOY_CONFIG}" \
    --omni \
    --host 127.0.0.1 \
    --port 8192 \
    --trust-remote-code \
    >"${QWEN_LOG}" 2>&1 &
QWEN_PID=$!
write_pid_record "${QWEN_PID_FILE}" "${QWEN_PID}"

echo "Starting Maya voice gateway on 127.0.0.1:8191..."
GATEWAY_SITE_PACKAGES="$(${GATEWAY_VENV}/bin/python - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"
GATEWAY_CUDA12_LD_LIBRARY_PATH="${GATEWAY_SITE_PACKAGES}/nvidia/cublas/lib:${GATEWAY_SITE_PACKAGES}/nvidia/cudnn/lib:/usr/lib/wsl/lib"
setsid env LD_LIBRARY_PATH="${GATEWAY_CUDA12_LD_LIBRARY_PATH}" \
    "${GATEWAY_VENV}/bin/python" -m voice_sidecar \
    >"${GATEWAY_LOG}" 2>&1 &
GATEWAY_PID=$!
write_pid_record "${GATEWAY_PID_FILE}" "${GATEWAY_PID}"

for _attempt in $(seq 1 900); do
    if ! kill -0 "${QWEN_PID}" 2>/dev/null; then
        echo "Qwen runtime exited during startup. Recent log output:" >&2
        tail -n 80 "${QWEN_LOG}" >&2 || true
        exit 1
    fi
    if ! kill -0 "${GATEWAY_PID}" 2>/dev/null; then
        echo "Voice gateway exited during Qwen startup. Recent log output:" >&2
        tail -n 80 "${GATEWAY_LOG}" >&2 || true
        exit 1
    fi
    if curl --fail --silent --max-time 2 \
        "http://127.0.0.1:8192/health" >/dev/null; then
        break
    fi
    sleep 1
done
if ! curl --fail --silent --max-time 2 \
    "http://127.0.0.1:8192/health" >/dev/null; then
    echo "Qwen runtime did not become healthy within 15 minutes." >&2
    tail -n 80 "${QWEN_LOG}" >&2 || true
    exit 1
fi

if [[ "${GEMMA_RUNTIME}" == "managed-local" ]]; then
    echo "Starting pinned official Gemma 4 12B QAT Q4_0 on 127.0.0.1:8193..."
    setsid "${LLAMA_SERVER}" \
        --model "${GEMMA_MODEL_PATH}" \
        --mmproj "${GEMMA_MMPROJ_PATH}" \
        --alias "${GEMMA_MODEL_ID}" \
        --host 127.0.0.1 \
        --port 8193 \
        --ctx-size 4096 \
        --parallel 1 \
        --n-gpu-layers 99 \
        --flash-attn on \
        --cache-type-k q8_0 \
        --cache-type-v q8_0 \
        --jinja \
        --reasoning off \
        --offline \
        --no-webui \
        >"${GEMMA_LOG}" 2>&1 &
    GEMMA_PID=$!
    write_pid_record "${GEMMA_PID_FILE}" "${GEMMA_PID}"

    for _attempt in $(seq 1 300); do
        if ! kill -0 "${GEMMA_PID}" 2>/dev/null; then
            echo "Gemma runtime exited during startup. Recent log output:" >&2
            tail -n 80 "${GEMMA_LOG}" >&2 || true
            exit 1
        fi
        if ! kill -0 "${GATEWAY_PID}" 2>/dev/null; then
            echo "Voice gateway exited during Gemma startup. Recent log output:" >&2
            tail -n 80 "${GATEWAY_LOG}" >&2 || true
            exit 1
        fi
        if curl --fail --silent --max-time 2 \
            "${GEMMA_HTTP_URL}/health" >/dev/null; then
            break
        fi
        sleep 1
    done
    if ! curl --fail --silent --max-time 2 \
        "${GEMMA_HTTP_URL}/health" >/dev/null; then
        echo "Gemma runtime did not become healthy within 5 minutes." >&2
        tail -n 80 "${GEMMA_LOG}" >&2 || true
        exit 1
    fi
elif [[ "${GEMMA_RUNTIME}" == "external" ]]; then
    echo "Using optional external Gemma runtime at ${GEMMA_HTTP_URL}."
    if ! curl --fail --silent --max-time 2 \
        "${GEMMA_HTTP_URL}/health" >/dev/null; then
        echo "External Gemma is not reachable; continuing with Qwen ready and preamble service degraded." >&2
    fi
else
    echo "Gemma preamble runtime is disabled for this voice-sidecar run."
fi

for _attempt in $(seq 1 60); do
    if ! kill -0 "${GATEWAY_PID}" 2>/dev/null; then
        echo "Voice gateway exited during startup. Recent log output:" >&2
        tail -n 80 "${GATEWAY_LOG}" >&2 || true
        exit 1
    fi
    if curl --fail --silent --max-time 2 \
        "http://127.0.0.1:8191/readyz" >/dev/null; then
        break
    fi
    sleep 1
done
if ! curl --fail --silent --max-time 2 \
    "http://127.0.0.1:8191/readyz" >/dev/null; then
    echo "Voice gateway did not become ready. Recent log output:" >&2
    tail -n 80 "${GATEWAY_LOG}" >&2 || true
    exit 1
fi

echo "Maya voice sidecar is ready at http://127.0.0.1:8191"
if [[ "${GEMMA_RUNTIME}" == "managed-local" ]]; then
    echo "Logs: ${QWEN_LOG}, ${GEMMA_LOG}, and ${GATEWAY_LOG}"
elif [[ "${GEMMA_RUNTIME}" == "external" ]]; then
    echo "Logs: ${QWEN_LOG} and ${GATEWAY_LOG}; external Gemma is not supervised here."
else
    echo "Logs: ${QWEN_LOG} and ${GATEWAY_LOG}; Gemma is disabled."
fi

set +e
if [[ "${GEMMA_RUNTIME}" == "managed-local" ]]; then
    wait -n "${QWEN_PID}" "${GEMMA_PID}" "${GATEWAY_PID}"
else
    wait -n "${QWEN_PID}" "${GATEWAY_PID}"
fi
EXIT_CODE=$?
set -e
exit "${EXIT_CODE}"
