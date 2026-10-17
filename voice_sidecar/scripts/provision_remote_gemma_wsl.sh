#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=remote_gemma_common.sh
source "${SCRIPT_DIR}/remote_gemma_common.sh"

STATE_ROOT="${REMOTE_GEMMA_DEFAULT_STATE_ROOT}"
SKIP_PREREQUISITES=0
INSTALL_PREREQUISITES_ONLY=0

usage() {
    echo "Usage: $0 [--state-root PATH] [--skip-prerequisites] [--install-prerequisites-only]"
}

while (($#)); do
    case "$1" in
        --state-root)
            STATE_ROOT="${2:?missing --state-root value}"
            shift 2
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

remote_gemma_require_wsl_ubuntu "The remote Gemma provisioner"
STATE_ROOT="$(remote_gemma_normalize_state_root "${STATE_ROOT}")"

if [[ -d /usr/lib/wsl/lib ]]; then
    export PATH="/usr/lib/wsl/lib:${PATH}"
fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "An NVIDIA GPU visible inside WSL is required for remote Gemma." >&2
    exit 1
fi

if ((SKIP_PREREQUISITES == 0)); then
    echo "Installing Ubuntu prerequisites for Gemma and llama.cpp..."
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
        git \
        ninja-build \
        procps \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        util-linux
fi

if ((INSTALL_PREREQUISITES_ONLY == 1)); then
    echo "Remote Gemma prerequisites installed."
    exit 0
fi
if [[ "${EUID}" -eq 0 ]]; then
    echo "Full remote Gemma provisioning must run as its non-root service user." >&2
    echo "Use root only with --install-prerequisites-only." >&2
    exit 2
fi
remote_gemma_require_systemd
remote_gemma_require_user_linger

mkdir -p \
    "${STATE_ROOT}/cache/huggingface" \
    "${STATE_ROOT}/cache/pip" \
    "${STATE_ROOT}/logs" \
    "${STATE_ROOT}/models/gemma-4-12b-official-qat-q4_0" \
    "${STATE_ROOT}/provenance" \
    "${STATE_ROOT}/run" \
    "${STATE_ROOT}/runtimes" \
    "${STATE_ROOT}/venvs"

TOOLS_VENV="${STATE_ROOT}/venvs/gemma-tools"
if [[ ! -x "${TOOLS_VENV}/bin/python" ]]; then
    python3.12 -m venv "${TOOLS_VENV}"
fi

export PIP_CACHE_DIR="${STATE_ROOT}/cache/pip"
export HF_HOME="${STATE_ROOT}/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export XDG_CACHE_HOME="${STATE_ROOT}/cache"

echo "Installing the pinned Gemma download and CUDA build tools..."
"${TOOLS_VENV}/bin/python" -m pip install --upgrade pip setuptools wheel
"${TOOLS_VENV}/bin/python" -m pip install \
    "huggingface-hub==${REMOTE_GEMMA_HUGGINGFACE_HUB_VERSION}" \
    "nvidia-cublas==${REMOTE_GEMMA_CUBLAS_VERSION}" \
    "nvidia-cuda-cccl==${REMOTE_GEMMA_CUDA_CCCL_VERSION}" \
    "nvidia-cuda-crt==${REMOTE_GEMMA_CUDA_CRT_VERSION}" \
    "nvidia-cuda-nvcc==${REMOTE_GEMMA_CUDA_NVCC_VERSION}" \
    "nvidia-cuda-runtime==${REMOTE_GEMMA_CUDA_RUNTIME_VERSION}" \
    "nvidia-nvvm==${REMOTE_GEMMA_NVVM_VERSION}"

CUDA_COMPILER="$("${TOOLS_VENV}/bin/python" - <<'PY'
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
    echo "The pinned Gemma tool environment did not install nvcc." >&2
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
    echo "The pinned CUDA toolkit or WSL NVIDIA driver library is incomplete." >&2
    exit 1
fi
if [[ -e "${CUDA_TOOLKIT_HOME}/lib64" && ! -L "${CUDA_TOOLKIT_HOME}/lib64" ]]; then
    echo "CUDA lib64 exists but is not the provisioner-owned symlink." >&2
    exit 1
fi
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

# NVIDIA's wheel toolkit is intentionally isolated from the system linker
# cache. CMake resolves the direct CUDA targets from CUDAToolkit_ROOT, but the
# final host link must also resolve versioned transitive dependencies such as
# libcudart.so.13 and libcublas.so.13 from that same nonstandard directory.
# Export both compiler- and loader-facing search paths, and persist an explicit
# rpath/rpath-link in CMake so a resumed Ninja build does not depend on ambient
# shell configuration.
CUDA_LIBRARY_DIR="${CUDA_TOOLKIT_HOME}/lib"
export LIBRARY_PATH="${CUDA_LIBRARY_DIR}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export LD_LIBRARY_PATH="${CUDA_LIBRARY_DIR}:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
CUDA_LINKER_FLAGS="-Wl,-rpath-link,${CUDA_LIBRARY_DIR} -Wl,-rpath,${CUDA_LIBRARY_DIR}"

GEMMA_MODEL_DIR="${STATE_ROOT}/models/gemma-4-12b-official-qat-q4_0/${REMOTE_GEMMA_MODEL_REVISION}"
GEMMA_MODEL_PATH="${GEMMA_MODEL_DIR}/${REMOTE_GEMMA_MODEL_FILE}"
GEMMA_MMPROJ_PATH="${GEMMA_MODEL_DIR}/${REMOTE_GEMMA_MMPROJ_FILE}"
mkdir -p "${GEMMA_MODEL_DIR}"

verify_existing_artifact() {
    "${TOOLS_VENV}/bin/python" - "$1" "$2" "$3" <<'PY'
import hashlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file() or path.stat().st_size != int(sys.argv[2]):
    raise SystemExit(1)
digest = hashlib.sha256()
with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        digest.update(chunk)
raise SystemExit(0 if digest.hexdigest() == sys.argv[3] else 1)
PY
}

for artifact_spec in \
    "${GEMMA_MODEL_PATH}|${REMOTE_GEMMA_MODEL_SIZE}|${REMOTE_GEMMA_MODEL_SHA256}" \
    "${GEMMA_MMPROJ_PATH}|${REMOTE_GEMMA_MMPROJ_SIZE}|${REMOTE_GEMMA_MMPROJ_SHA256}"; do
    IFS='|' read -r artifact expected_size expected_digest <<<"${artifact_spec}"
    if [[ -e "${artifact}" || -L "${artifact}" ]]; then
        if ! verify_existing_artifact \
            "${artifact}" "${expected_size}" "${expected_digest}"; then
            echo "Existing Gemma artifact is not valid and was left untouched: ${artifact}" >&2
            echo "Move it aside, then rerun provisioning." >&2
            exit 1
        fi
    fi
done

if [[ ! -f "${GEMMA_MODEL_PATH}" || ! -f "${GEMMA_MMPROJ_PATH}" ]]; then
    echo "Downloading the pinned Gemma decoder and audio projector..."
    if ! "${TOOLS_VENV}/bin/python" - \
        "${GEMMA_MODEL_DIR}" \
        "${REMOTE_GEMMA_MODEL_ID}" \
        "${REMOTE_GEMMA_MODEL_REVISION}" \
        "${REMOTE_GEMMA_MODEL_FILE}" \
        "${REMOTE_GEMMA_MMPROJ_FILE}" <<'PY'
import sys
from pathlib import Path

import os
from huggingface_hub import snapshot_download

destination = Path(sys.argv[1])
snapshot_download(
    token=os.environ.get("MAYA_PUBLIC_HF_TOKEN") or False,
    repo_id=sys.argv[2],
    revision=sys.argv[3],
    local_dir=destination,
    allow_patterns=[sys.argv[4], sys.argv[5]],
)
PY
    then
        echo "Gemma download failed. If the repository requires access, set MAYA_PUBLIC_HF_TOKEN and retry." >&2
        exit 1
    fi
fi

"${TOOLS_VENV}/bin/python" - \
    "${GEMMA_MODEL_PATH}" "${REMOTE_GEMMA_MODEL_SIZE}" "${REMOTE_GEMMA_MODEL_SHA256}" \
    "${GEMMA_MMPROJ_PATH}" "${REMOTE_GEMMA_MMPROJ_SIZE}" "${REMOTE_GEMMA_MMPROJ_SHA256}" <<'PY'
import hashlib
import sys
from pathlib import Path

for path_arg, size_arg, digest_arg, label in (
    (sys.argv[1], sys.argv[2], sys.argv[3], "Gemma decoder"),
    (sys.argv[4], sys.argv[5], sys.argv[6], "Gemma projector"),
):
    path = Path(path_arg)
    expected_size = int(size_arg)
    if not path.is_file():
        raise SystemExit(f"{label} is missing")
    if path.stat().st_size != expected_size:
        raise SystemExit(f"{label} size does not match the pin")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != digest_arg:
        raise SystemExit(f"{label} checksum does not match the pin")
PY

LLAMA_SOURCE="${STATE_ROOT}/runtimes/llama.cpp/${REMOTE_GEMMA_LLAMA_CPP_COMMIT}"
LLAMA_BUILD="${LLAMA_SOURCE}/build-maya"
LLAMA_SERVER="${LLAMA_BUILD}/bin/llama-server"
if [[ ! -d "${LLAMA_SOURCE}/.git" ]]; then
    if [[ -e "${LLAMA_SOURCE}" ]]; then
        echo "Incomplete llama.cpp runtime directory: ${LLAMA_SOURCE}" >&2
        echo "Move that directory aside and rerun provisioning." >&2
        exit 1
    fi
    mkdir -p "$(dirname "${LLAMA_SOURCE}")"
    echo "Cloning pinned llama.cpp ${REMOTE_GEMMA_LLAMA_CPP_RELEASE}..."
    git clone --filter=blob:none --no-checkout \
        https://github.com/ggml-org/llama.cpp.git \
        "${LLAMA_SOURCE}"
    git -C "${LLAMA_SOURCE}" fetch --depth 1 origin \
        "refs/tags/${REMOTE_GEMMA_LLAMA_CPP_RELEASE}:refs/tags/${REMOTE_GEMMA_LLAMA_CPP_RELEASE}"
    git -C "${LLAMA_SOURCE}" checkout --detach "${REMOTE_GEMMA_LLAMA_CPP_COMMIT}"
fi
if [[ "$(git -C "${LLAMA_SOURCE}" rev-parse HEAD)" \
      != "${REMOTE_GEMMA_LLAMA_CPP_COMMIT}" ]]; then
    echo "llama.cpp checkout is not pinned to ${REMOTE_GEMMA_LLAMA_CPP_COMMIT}." >&2
    exit 1
fi
if [[ "$(git -C "${LLAMA_SOURCE}" rev-parse \
        "refs/tags/${REMOTE_GEMMA_LLAMA_CPP_RELEASE}^{commit}")" \
      != "${REMOTE_GEMMA_LLAMA_CPP_COMMIT}" ]]; then
    echo "llama.cpp release ${REMOTE_GEMMA_LLAMA_CPP_RELEASE} does not resolve to the pinned commit." >&2
    exit 1
fi

echo "Building the pinned llama.cpp CUDA server for RTX 3080 (sm_86)..."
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
        -DCMAKE_BUILD_RPATH="${CUDA_LIBRARY_DIR}" \
        -DCMAKE_EXE_LINKER_FLAGS="${CUDA_LINKER_FLAGS}" \
        -DCMAKE_MODULE_LINKER_FLAGS="${CUDA_LINKER_FLAGS}" \
        -DCMAKE_SHARED_LINKER_FLAGS="${CUDA_LINKER_FLAGS}" \
        -DGGML_CUDA=ON \
        -DLLAMA_CURL=OFF
    cmake --build "${LLAMA_BUILD}" --target llama-server --parallel
)
if [[ ! -x "${LLAMA_SERVER}" ]]; then
    echo "Pinned llama.cpp build did not produce llama-server." >&2
    exit 1
fi

echo "Recording the remote Gemma provenance manifest..."
"${TOOLS_VENV}/bin/python" - \
    "${STATE_ROOT}" \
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
import json
import os
import pwd
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


state_root = Path(sys.argv[1]).resolve()
server = Path(sys.argv[12]).resolve()
service_identity = pwd.getpwuid(os.getuid())
manifest = {
    "schema_version": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "deployment_role": "remote-gemma-only",
    "listen_host": "127.0.0.1",
    "listen_port": 8193,
    "state_root": str(state_root),
    "service_user": service_identity.pw_name,
    "service_uid": service_identity.pw_uid,
    "service_gid": service_identity.pw_gid,
    "service_home": service_identity.pw_dir,
    "model_id": sys.argv[2],
    "model_revision": sys.argv[3],
    "model_path": str(Path(sys.argv[4]).resolve()),
    "model_size": int(sys.argv[5]),
    "model_sha256": sys.argv[6],
    "mmproj_path": str(Path(sys.argv[7]).resolve()),
    "mmproj_size": int(sys.argv[8]),
    "mmproj_sha256": sys.argv[9],
    "llama_cpp_release": sys.argv[10],
    "llama_cpp_commit": sys.argv[11],
    "llama_server_path": str(server),
    "llama_server_sha256": sha256_file(server),
    "tool_versions": {
        "huggingface-hub": sys.argv[13],
        "nvidia-cuda-cccl": sys.argv[14],
        "nvidia-cuda-crt": sys.argv[15],
        "nvidia-cuda-nvcc": sys.argv[16],
        "nvidia-cuda-runtime": sys.argv[17],
        "nvidia-cublas": sys.argv[18],
        "nvidia-nvvm": sys.argv[19],
    },
}
destination = state_root / "gemma_manifest.json"
temporary = destination.with_suffix(".tmp")
temporary.write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
os.replace(temporary, destination)
PY

cat <<EOF

Remote Gemma provisioning completed.
State root: ${STATE_ROOT}
Model:      ${REMOTE_GEMMA_MODEL_ID}
Revision:   ${REMOTE_GEMMA_MODEL_REVISION}
llama.cpp:  ${REMOTE_GEMMA_LLAMA_CPP_RELEASE} (${REMOTE_GEMMA_LLAMA_CPP_COMMIT})
Endpoint:   http://${REMOTE_GEMMA_HOST}:${REMOTE_GEMMA_PORT} (loopback only)

Start it inside the remote Ubuntu WSL distribution with:
  bash ${SCRIPT_DIR}/start_remote_gemma_wsl.sh
EOF
