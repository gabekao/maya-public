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
SIDECAR_DIR=""
STATE_ROOT="${HOME}/.local/share/maya-public-voice-sidecar"
SKIP_INPUT_MODELS=0
SKIP_PREREQUISITES=0
INSTALL_PREREQUISITES_ONLY=0

usage() {
    echo "Usage: $0 --sidecar-dir PATH [--state-root PATH] [--skip-input-models] [--skip-prerequisites] [--install-prerequisites-only]"
}

while (($#)); do
    case "$1" in
        --sidecar-dir)
            SIDECAR_DIR="${2:?missing --sidecar-dir value}"
            shift 2
            ;;
        --state-root)
            STATE_ROOT="${2:?missing --state-root value}"
            shift 2
            ;;
        --skip-input-models)
            SKIP_INPUT_MODELS=1
            shift
            ;;
        --skip-prerequisites)
            SKIP_PREREQUISITES=1
            shift
            ;;
        --install-prerequisites-only)
            INSTALL_PREREQUISITES_ONLY=1
            shift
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

if [[ -z "${SIDECAR_DIR}" || ! -f "${SIDECAR_DIR}/pyproject.toml" ]]; then
    echo "--sidecar-dir must identify the voice_sidecar source directory." >&2
    exit 2
fi
if [[ "$(uname -s)" != "Linux" ]] || ! grep -qi microsoft /proc/version; then
    echo "This provisioner must run inside WSL." >&2
    exit 2
fi
DISTRO_RELEASE="$(. /etc/os-release; printf '%s:%s' "${ID}" "${VERSION_ID}")"
if [[ "${DISTRO_RELEASE}" != "ubuntu:24.04" ]]; then
    echo "This provisioner requires Ubuntu 24.04, found ${DISTRO_RELEASE}." >&2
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

if [[ -d /usr/lib/wsl/lib ]]; then
    export PATH="/usr/lib/wsl/lib:${PATH}"
fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "An NVIDIA GPU visible inside WSL is required for Qwen3-TTS." >&2
    exit 1
fi

if ((SKIP_PREREQUISITES == 0)); then
    echo "Installing Ubuntu prerequisites..."
    if [[ "${EUID}" -eq 0 ]]; then
        APT_PREFIX=()
    else
        APT_PREFIX=(sudo)
    fi
    "${APT_PREFIX[@]}" apt-get update
    "${APT_PREFIX[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        ffmpeg \
        git \
        libsndfile1 \
        ninja-build \
        portaudio19-dev \
        procps \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        util-linux
fi

if ((INSTALL_PREREQUISITES_ONLY == 1)); then
    echo "Ubuntu prerequisites installed."
    exit 0
fi

mkdir -p \
    "${STATE_ROOT}/cache/huggingface" \
    "${STATE_ROOT}/cache/pip" \
    "${STATE_ROOT}/logs" \
    "${STATE_ROOT}/models/faster-whisper-large-v3-turbo" \
    "${STATE_ROOT}/models/gemma-4-12b-official-qat-q4_0" \
    "${STATE_ROOT}/models/qwen3-tts-12hz-1.7b-customvoice" \
    "${STATE_ROOT}/provenance" \
    "${STATE_ROOT}/runtimes" \
    "${STATE_ROOT}/speakers" \
    "${STATE_ROOT}/venvs"

QWEN_VENV="${STATE_ROOT}/venvs/qwen"
GATEWAY_VENV="${STATE_ROOT}/venvs/gateway"
if [[ ! -x "${QWEN_VENV}/bin/python" ]]; then
    python3.12 -m venv "${QWEN_VENV}"
fi
if [[ ! -x "${GATEWAY_VENV}/bin/python" ]]; then
    python3.12 -m venv "${GATEWAY_VENV}"
fi

export PIP_CACHE_DIR="${STATE_ROOT}/cache/pip"
export HF_HOME="${STATE_ROOT}/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export XDG_CACHE_HOME="${STATE_ROOT}/cache"

echo "Installing pinned Qwen runtime..."
"${QWEN_VENV}/bin/python" -m pip install --upgrade \
    pip \
    "setuptools>=77.0.3,<81" \
    wheel
"${QWEN_VENV}/bin/python" -m pip install \
    "vllm==0.26.0" \
    "vllm-omni==0.26.0" \
    "huggingface-hub>=0.34,<2"
# vLLM 0.26 installs PyTorch's CUDA 13.0 runtime, but the compiler packages
# have open-ended dependencies and otherwise drift to the newest CUDA minor.
# Keep all JIT-facing toolkit pieces in the same family as torch 2.11/cu130.
"${QWEN_VENV}/bin/python" -m pip install \
    "nvidia-cuda-cccl==13.0.85" \
    "nvidia-cuda-crt==13.0.88" \
    "nvidia-cuda-nvcc==13.0.88" \
    "nvidia-nvvm==13.0.88"

CUDA_COMPILER="$("${QWEN_VENV}/bin/python" - <<'PY'
from pathlib import Path
import site

for site_root in site.getsitepackages():
    candidates = sorted(Path(site_root).glob("nvidia/cu*/bin/nvcc"))
    if candidates:
        print(candidates[-1])
        break
PY
)"
if [[ -z "${CUDA_COMPILER}" || ! -x "${CUDA_COMPILER}" ]]; then
    echo "The pinned Qwen runtime did not install its CUDA compiler toolchain." >&2
    exit 1
fi
CUDA_TOOLKIT_HOME="$(dirname "$(dirname "${CUDA_COMPILER}")")"
CUDART_LIBRARY="$(find "${CUDA_TOOLKIT_HOME}/lib" -maxdepth 1 -type f \
    -name 'libcudart.so.*' -print -quit)"
CUBLAS_LIBRARY="$(find "${CUDA_TOOLKIT_HOME}/lib" -maxdepth 1 -type f \
    -name 'libcublas.so.*' -print -quit)"
CUBLASLT_LIBRARY="$(find "${CUDA_TOOLKIT_HOME}/lib" -maxdepth 1 -type f \
    -name 'libcublasLt.so.*' -print -quit)"
WSL_CUDA_DRIVER="/usr/lib/wsl/lib/libcuda.so"
if [[ -z "${CUDART_LIBRARY}" \
      || -z "${CUBLAS_LIBRARY}" \
      || -z "${CUBLASLT_LIBRARY}" \
      || ! -f "${WSL_CUDA_DRIVER}" ]]; then
    echo "The Qwen CUDA runtime or WSL NVIDIA driver library is missing." >&2
    exit 1
fi
# NVIDIA's pip toolkit uses lib/ and versioned library names. FlashInfer's JIT
# follows the conventional CUDA lib64/{,stubs} layout and unversioned linker
# names, so provide that layout inside the isolated Qwen environment.
mkdir -p "${CUDA_TOOLKIT_HOME}/lib/stubs"
ln -sfn lib "${CUDA_TOOLKIT_HOME}/lib64"
ln -sfn "$(basename "${CUDART_LIBRARY}")" \
    "${CUDA_TOOLKIT_HOME}/lib/libcudart.so"
ln -sfn "$(basename "${CUBLAS_LIBRARY}")" \
    "${CUDA_TOOLKIT_HOME}/lib/libcublas.so"
ln -sfn "$(basename "${CUBLASLT_LIBRARY}")" \
    "${CUDA_TOOLKIT_HOME}/lib/libcublasLt.so"
ln -sfn "${WSL_CUDA_DRIVER}" \
    "${CUDA_TOOLKIT_HOME}/lib/stubs/libcuda.so"
echo "Using the Qwen wheel CUDA compiler at ${CUDA_COMPILER}."

echo "Installing loopback gateway..."
"${GATEWAY_VENV}/bin/python" -m pip install --upgrade pip setuptools wheel
"${GATEWAY_VENV}/bin/python" -m pip install "${SIDECAR_DIR}"

if ((SKIP_INPUT_MODELS == 0)); then
    echo "Installing turn detection and optional transcript-refinement components..."
    if ! "${GATEWAY_VENV}/bin/python" -m pip install "silero-vad==6.2.1"; then
        echo "WARNING: Silero installation failed; energy VAD will be used." >&2
    fi
    if ! "${GATEWAY_VENV}/bin/python" -m pip install "pipecat-ai[local-smart-turn]==1.7.0"; then
        echo "WARNING: Smart Turn installation failed; VAD silence will close turns." >&2
    fi
    if ! "${GATEWAY_VENV}/bin/python" -m pip install \
        "faster-whisper==1.2.1" \
        "ctranslate2==4.8.1" \
        "nvidia-cublas-cu12==12.9.2.10" \
        "nvidia-cudnn-cu12==9.24.0.43"; then
        echo "WARNING: Faster Whisper installation failed; post-turn transcript refinement will be unavailable." >&2
    fi
fi

MODEL_DIR="${STATE_ROOT}/models/qwen3-tts-12hz-1.7b-customvoice/${MODEL_REVISION}"
mkdir -p "${MODEL_DIR}"
echo "Downloading the pinned Qwen snapshot to ext4 storage..."
"${QWEN_VENV}/bin/python" - "${MODEL_DIR}" "${MODEL_ID}" "${MODEL_REVISION}" <<'PY'
import sys
from pathlib import Path
import os
from huggingface_hub import snapshot_download

destination = Path(sys.argv[1])
repo_id = sys.argv[2]
revision = sys.argv[3]
snapshot_download(
    token=False,
    repo_id=repo_id,
    revision=revision,
    local_dir=destination,
)
if not (destination / "config.json").is_file():
    raise RuntimeError("downloaded snapshot does not contain config.json")
PY

echo "Recording model provenance and file digests..."
"${QWEN_VENV}/bin/python" - \
    "${STATE_ROOT}" "${MODEL_DIR}" "${MODEL_ID}" "${MODEL_REVISION}" <<'PY'
import hashlib
import importlib.metadata
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

state_root = Path(sys.argv[1])
model_dir = Path(sys.argv[2])
model_id = sys.argv[3]
revision = sys.argv[4]
digest_path = state_root / "provenance" / "qwen-model-files.sha256"

rows = []
for path in sorted(model_dir.rglob("*")):
    if not path.is_file() or ".cache" in path.parts:
        continue
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    rows.append(f"{digest.hexdigest()}  {path.relative_to(model_dir).as_posix()}")

temporary_digest = digest_path.with_suffix(".tmp")
temporary_digest.write_text("\n".join(rows) + "\n", encoding="utf-8")
os.replace(temporary_digest, digest_path)

manifest = {
    "schema_version": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "model_id": model_id,
    "revision": revision,
    "model_path": str(model_dir.resolve()),
    "digest_manifest": str(digest_path.resolve()),
    "vllm_version": importlib.metadata.version("vllm"),
    "vllm_omni_version": importlib.metadata.version("vllm-omni"),
}
destination = state_root / "model_manifest.json"
temporary = destination.with_suffix(".tmp")
temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
os.replace(temporary, destination)
PY

GEMMA_MODEL_DIR="${STATE_ROOT}/models/gemma-4-12b-official-qat-q4_0/${GEMMA_MODEL_REVISION}"
mkdir -p "${GEMMA_MODEL_DIR}"
echo "Downloading the pinned official Gemma 4 12B QAT Q4_0 decoder and audio projector..."
"${QWEN_VENV}/bin/python" - \
    "${GEMMA_MODEL_DIR}" \
    "${GEMMA_MODEL_ID}" \
    "${GEMMA_MODEL_REVISION}" \
    "${GEMMA_MODEL_FILE}" \
    "${GEMMA_MODEL_SIZE}" \
    "${GEMMA_MODEL_SHA256}" \
    "${GEMMA_MMPROJ_FILE}" \
    "${GEMMA_MMPROJ_SIZE}" \
    "${GEMMA_MMPROJ_SHA256}" <<'PY'
import hashlib
import sys
from pathlib import Path

import os
from huggingface_hub import snapshot_download

destination = Path(sys.argv[1])
repo_id = sys.argv[2]
revision = sys.argv[3]
expected = {
    sys.argv[4]: (int(sys.argv[5]), sys.argv[6]),
    sys.argv[7]: (int(sys.argv[8]), sys.argv[9]),
}
snapshot_download(
    token=os.environ.get("MAYA_PUBLIC_HF_TOKEN") or False,
    repo_id=repo_id,
    revision=revision,
    local_dir=destination,
    allow_patterns=sorted(expected),
)
for name, (expected_size, expected_digest) in expected.items():
    path = destination / name
    if not path.is_file():
        raise FileNotFoundError(f"Gemma snapshot is missing {name}")
    if path.stat().st_size != expected_size:
        raise RuntimeError(f"Gemma size mismatch for {name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_digest:
        raise RuntimeError(f"Gemma checksum mismatch for {name}")
PY

LLAMA_SOURCE="${STATE_ROOT}/runtimes/llama.cpp/${LLAMA_CPP_COMMIT}"
LLAMA_BUILD="${LLAMA_SOURCE}/build-maya"
LLAMA_SERVER="${LLAMA_BUILD}/bin/llama-server"
if [[ ! -d "${LLAMA_SOURCE}/.git" ]]; then
    if [[ -e "${LLAMA_SOURCE}" ]]; then
        echo "Incomplete llama.cpp runtime directory: ${LLAMA_SOURCE}" >&2
        echo "Move that directory aside and rerun provisioning." >&2
        exit 1
    fi
    mkdir -p "$(dirname "${LLAMA_SOURCE}")"
    echo "Cloning pinned llama.cpp ${LLAMA_CPP_RELEASE}..."
    git clone --filter=blob:none --no-checkout \
        https://github.com/ggml-org/llama.cpp.git \
        "${LLAMA_SOURCE}"
    git -C "${LLAMA_SOURCE}" fetch --depth 1 origin \
        "refs/tags/${LLAMA_CPP_RELEASE}:refs/tags/${LLAMA_CPP_RELEASE}"
    git -C "${LLAMA_SOURCE}" checkout --detach "${LLAMA_CPP_COMMIT}"
fi
if [[ "$(git -C "${LLAMA_SOURCE}" rev-parse HEAD)" != "${LLAMA_CPP_COMMIT}" ]]; then
    echo "llama.cpp checkout is not pinned to ${LLAMA_CPP_COMMIT}." >&2
    exit 1
fi

echo "Building pinned llama.cpp CUDA server..."
(
    cd -- "${LLAMA_SOURCE}"
    CUDACXX="${CUDA_COMPILER}" cmake \
        -S "${LLAMA_SOURCE}" \
        -B "${LLAMA_BUILD}" \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER="${CUDA_COMPILER}" \
        -DCMAKE_CUDA_ARCHITECTURES=86 \
        -DCUDAToolkit_ROOT="${CUDA_TOOLKIT_HOME}" \
        -DGGML_CUDA=ON \
        -DLLAMA_CURL=OFF
    cmake --build "${LLAMA_BUILD}" --target llama-server --parallel
)
if [[ ! -x "${LLAMA_SERVER}" ]]; then
    echo "Pinned llama.cpp build did not produce llama-server." >&2
    exit 1
fi

echo "Recording Gemma and llama.cpp provenance..."
"${QWEN_VENV}/bin/python" - \
    "${STATE_ROOT}" \
    "${GEMMA_MODEL_DIR}" \
    "${GEMMA_MODEL_ID}" \
    "${GEMMA_MODEL_REVISION}" \
    "${GEMMA_MODEL_FILE}" \
    "${GEMMA_MODEL_SIZE}" \
    "${GEMMA_MODEL_SHA256}" \
    "${GEMMA_MMPROJ_FILE}" \
    "${GEMMA_MMPROJ_SIZE}" \
    "${GEMMA_MMPROJ_SHA256}" \
    "${LLAMA_CPP_RELEASE}" \
    "${LLAMA_CPP_COMMIT}" \
    "${LLAMA_SERVER}" <<'PY'
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

state_root = Path(sys.argv[1])
model_dir = Path(sys.argv[2]).resolve()
server = Path(sys.argv[13]).resolve()
server_hash = hashlib.sha256()
with server.open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        server_hash.update(chunk)
server_digest = server_hash.hexdigest()
manifest = {
    "schema_version": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "model_id": sys.argv[3],
    "model_revision": sys.argv[4],
    "model_path": str(model_dir / sys.argv[5]),
    "model_size": int(sys.argv[6]),
    "model_sha256": sys.argv[7],
    "mmproj_path": str(model_dir / sys.argv[8]),
    "mmproj_size": int(sys.argv[9]),
    "mmproj_sha256": sys.argv[10],
    "llama_cpp_release": sys.argv[11],
    "llama_cpp_commit": sys.argv[12],
    "llama_server_path": str(server),
    "llama_server_sha256": server_digest,
}
destination = state_root / "gemma_manifest.json"
temporary = destination.with_suffix(".tmp")
temporary.write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
os.replace(temporary, destination)
PY

if ((SKIP_INPUT_MODELS == 0)); then
    echo "Provisioning and checking local input support..."
    "${GATEWAY_VENV}/bin/python" -m voice_sidecar.provision_input \
        --state-root "${STATE_ROOT}"
else
    echo "CPU input-model provisioning was skipped."
fi

cat <<EOF

Maya voice sidecar provisioning completed.
State root: ${STATE_ROOT}
Model:      ${MODEL_ID}
Revision:   ${MODEL_REVISION}
Gemma:      ${GEMMA_MODEL_ID}
Revision:   ${GEMMA_MODEL_REVISION}
llama.cpp:  ${LLAMA_CPP_RELEASE} (${LLAMA_CPP_COMMIT})

Start it from PowerShell with:
  .\\voice_sidecar\\scripts\\Start-VoiceSidecar.ps1
EOF
