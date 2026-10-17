#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SOURCE_COMMON="${SCRIPT_DIR}/remote_faster_whisper_common.py"
SOURCE_SERVICE="${SCRIPT_DIR}/remote_faster_whisper_service.py"

MODEL_ID="dropbox-dash/faster-whisper-large-v3-turbo"
MODEL_REVISION="0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
SYSTEMD_UNIT="maya-public-remote-faster-whisper.service"
STATE_ROOT="${HOME}/.local/share/maya-public-remote-faster-whisper"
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

if [[ "$(uname -s)" != "Linux" ]] || ! grep -qi microsoft /proc/version; then
    echo "The remote Faster Whisper provisioner must run inside WSL." >&2
    exit 2
fi
DISTRO_RELEASE="$(. /etc/os-release; printf '%s:%s' "${ID}" "${VERSION_ID}")"
if [[ "${DISTRO_RELEASE}" != "ubuntu:24.04" ]]; then
    echo "The provisioner requires Ubuntu 24.04, found ${DISTRO_RELEASE}." >&2
    exit 2
fi
if [[ ! -f "${SOURCE_COMMON}" || ! -f "${SOURCE_SERVICE}" ]]; then
    echo "The repository-owned Faster Whisper service sources are missing." >&2
    exit 1
fi

if [[ "${STATE_ROOT}" == "~" || "${STATE_ROOT}" == "~/"* ]]; then
    STATE_ROOT="${HOME}${STATE_ROOT:1}"
fi
STATE_ROOT="$(readlink -m -- "${STATE_ROOT}")"
if [[ "${STATE_ROOT}" == / || "${STATE_ROOT}" == "${HOME}" ]]; then
    echo "State root must be a dedicated child directory, not / or the home directory." >&2
    exit 2
fi
if [[ "${STATE_ROOT}" == /mnt || "${STATE_ROOT}" == /mnt/* ]]; then
    echo "State root must be on WSL's ext4 filesystem, not under /mnt." >&2
    exit 2
fi
if [[ -e "${STATE_ROOT}" && ! -d "${STATE_ROOT}" ]]; then
    echo "State root exists but is not a directory: ${STATE_ROOT}" >&2
    exit 2
fi
if (
    ((${INSTALL_PREREQUISITES_ONLY} == 0)) &&
    [[ "${EUID}" -ne 0 ]] &&
    systemctl --user is-active --quiet "${SYSTEMD_UNIT}"
); then
    echo "Refusing to provision while ${SYSTEMD_UNIT} is active." >&2
    echo "Stop the owned service, provision, then start it again." >&2
    exit 1
fi

if [[ -d /usr/lib/wsl/lib ]]; then
    export PATH="/usr/lib/wsl/lib:${PATH}"
fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "An NVIDIA GPU visible inside WSL is required for remote Faster Whisper." >&2
    exit 1
fi

if ((SKIP_PREREQUISITES == 0)); then
    echo "Installing Ubuntu prerequisites for remote Faster Whisper..."
    if [[ "${EUID}" -eq 0 ]]; then
        APT_PREFIX=()
    else
        APT_PREFIX=(sudo)
    fi
    "${APT_PREFIX[@]}" apt-get update
    "${APT_PREFIX[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y \
        ca-certificates \
        curl \
        libgomp1 \
        procps \
        python3.12 \
        python3.12-venv \
        util-linux
fi

if ((INSTALL_PREREQUISITES_ONLY == 1)); then
    echo "Remote Faster Whisper prerequisites installed."
    exit 0
fi
if [[ "${EUID}" -eq 0 ]]; then
    echo "Full provisioning must run as its non-root service user." >&2
    echo "Use root only with --install-prerequisites-only." >&2
    exit 2
fi
if [[ "$(ps -p 1 -o comm= | tr -d '[:space:]')" != "systemd" ]]; then
    echo "Persistent remote Faster Whisper requires systemd as WSL PID 1." >&2
    exit 1
fi
if ! systemctl --user show-environment >/dev/null 2>&1; then
    echo "The persistent systemd user manager is unavailable." >&2
    exit 1
fi
LINGER="$(loginctl show-user "$(id -u)" --property=Linger --value 2>/dev/null || true)"
if [[ "${LINGER}" != "yes" ]]; then
    echo "Persistent remote Faster Whisper requires systemd linger for $(id -un)." >&2
    echo "Run as root: loginctl enable-linger $(id -un)" >&2
    exit 1
fi

mkdir -p \
    "${STATE_ROOT}/cache/huggingface" \
    "${STATE_ROOT}/cache/pip" \
    "${STATE_ROOT}/logs" \
    "${STATE_ROOT}/models/faster-whisper-large-v3-turbo/${MODEL_REVISION}" \
    "${STATE_ROOT}/provenance" \
    "${STATE_ROOT}/run" \
    "${STATE_ROOT}/runtime" \
    "${STATE_ROOT}/venvs"

RUNTIME_VENV="${STATE_ROOT}/venvs/runtime"
if [[ ! -x "${RUNTIME_VENV}/bin/python" ]]; then
    python3.12 -m venv "${RUNTIME_VENV}"
fi

export PIP_CACHE_DIR="${STATE_ROOT}/cache/pip"
export HF_HOME="${STATE_ROOT}/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export XDG_CACHE_HOME="${STATE_ROOT}/cache"

echo "Installing the exact benchmarked Faster Whisper runtime..."
"${RUNTIME_VENV}/bin/python" -m pip install --upgrade \
    "pip==26.2.1" \
    "setuptools==83.0.0" \
    "wheel==0.47.0"
"${RUNTIME_VENV}/bin/python" -m pip install \
    "av==18.0.0" \
    "ctranslate2==4.8.1" \
    "fastapi==0.141.1" \
    "faster-whisper==1.2.1" \
    "huggingface-hub==1.26.0" \
    "numpy==2.5.1" \
    "nvidia-cublas-cu12==12.9.2.10" \
    "nvidia-cudnn-cu12==9.24.0.43" \
    "onnxruntime==1.28.0" \
    "tokenizers==0.23.1" \
    "uvicorn==0.52.1"

RUNTIME_DIR="${STATE_ROOT}/runtime"
SERVICE_PATH="${RUNTIME_DIR}/remote_faster_whisper_service.py"
COMMON_PATH="${RUNTIME_DIR}/remote_faster_whisper_common.py"
install -m 0600 "${SOURCE_SERVICE}" "${SERVICE_PATH}"
install -m 0600 "${SOURCE_COMMON}" "${COMMON_PATH}"

MODEL_PATH="${STATE_ROOT}/models/faster-whisper-large-v3-turbo/${MODEL_REVISION}"
echo "Checking any existing pinned model artifacts before download..."
PYTHONPATH="${RUNTIME_DIR}" "${RUNTIME_VENV}/bin/python" - "${MODEL_PATH}" <<'PY'
import sys
from pathlib import Path

from remote_faster_whisper_common import MODEL_FILES, sha256_file

model_path = Path(sys.argv[1])
for filename, expected in MODEL_FILES.items():
    path = model_path / filename
    if not path.exists():
        continue
    if (
        not path.is_file()
        or path.stat().st_size != expected["size"]
        or sha256_file(path) != expected["sha256"]
    ):
        raise SystemExit(
            "Existing Faster Whisper artifact is not valid and was left untouched: "
            f"{path}\nMove it aside, then rerun provisioning."
        )
PY

echo "Downloading the exact Faster Whisper model revision..."
PYTHONPATH="${RUNTIME_DIR}" "${RUNTIME_VENV}/bin/python" - \
    "${MODEL_PATH}" "${MODEL_ID}" "${MODEL_REVISION}" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from remote_faster_whisper_common import MODEL_FILES

destination = Path(sys.argv[1])
snapshot_download(
    token=False,
    repo_id=sys.argv[2],
    revision=sys.argv[3],
    local_dir=destination,
    allow_patterns=sorted(MODEL_FILES),
)
PY

echo "Verifying model checksums and installed package pins..."
PYTHONPATH="${RUNTIME_DIR}" "${RUNTIME_VENV}/bin/python" - "${MODEL_PATH}" <<'PY'
import importlib.metadata
import sys
from pathlib import Path

from remote_faster_whisper_common import PACKAGE_PINS, verify_model_snapshot

verify_model_snapshot(Path(sys.argv[1]))
for name, expected in PACKAGE_PINS.items():
    actual = importlib.metadata.version(name)
    if actual != expected:
        raise SystemExit(f"{name} must be {expected}, found {actual}")
PY

echo "Recording remote Faster Whisper provenance..."
PYTHONPATH="${RUNTIME_DIR}" "${RUNTIME_VENV}/bin/python" - \
    "${STATE_ROOT}" "${SERVICE_PATH}" "${COMMON_PATH}" <<'PY'
import json
import os
import pwd
import sys
from datetime import datetime, timezone
from pathlib import Path

from remote_faster_whisper_common import (
    COMMON_FILENAME,
    COMPUTE_TYPE,
    DEVICE,
    LISTEN_HOST,
    LISTEN_PORT,
    MANIFEST_FILENAME,
    MAX_AUDIO_SECONDS,
    MAX_JOBS,
    MODEL_FILES,
    MODEL_ID,
    MODEL_REVISION,
    PACKAGE_PINS,
    runtime_paths,
    sha256_file,
)

state_root = Path(sys.argv[1]).resolve()
service_path = Path(sys.argv[2]).resolve()
common_path = Path(sys.argv[3]).resolve()
paths = runtime_paths(state_root)
identity = pwd.getpwuid(os.geteuid())
manifest = {
    "schema_version": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "deployment_role": "remote-faster-whisper-only",
    "listen_host": LISTEN_HOST,
    "listen_port": LISTEN_PORT,
    "state_root": str(state_root),
    "service_user": identity.pw_name,
    "service_uid": identity.pw_uid,
    "service_gid": identity.pw_gid,
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "model_path": str(paths.model_path),
    "model_files": MODEL_FILES,
    "device": DEVICE,
    "compute_type": COMPUTE_TYPE,
    "max_audio_seconds": MAX_AUDIO_SECONDS,
    "max_jobs": MAX_JOBS,
    "package_versions": PACKAGE_PINS,
    "venv_python": str(paths.venv_python),
    "service_path": str(service_path),
    "service_sha256": sha256_file(service_path),
    "common_path": str(common_path),
    "common_filename": COMMON_FILENAME,
    "common_sha256": sha256_file(common_path),
}
destination = state_root / MANIFEST_FILENAME
temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
temporary.write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
os.replace(temporary, destination)
PY

echo "Running a non-GPU integrity check..."
RUN_TOKEN="$(< /proc/sys/kernel/random/uuid)"
MAYA_PUBLIC_REMOTE_FASTER_WHISPER_RUN_TOKEN="${RUN_TOKEN}" \
MAYA_PUBLIC_REMOTE_FASTER_WHISPER_STATE_ROOT="${STATE_ROOT}" \
PYTHONPATH="${RUNTIME_DIR}" \
"${RUNTIME_VENV}/bin/python" "${SERVICE_PATH}" --check

cat <<EOF

Remote Faster Whisper provisioning completed.
State root: ${STATE_ROOT}
Model:      ${MODEL_ID}
Revision:   ${MODEL_REVISION}
Endpoint:   http://127.0.0.1:8195

This provisioner does not start the service. Start it with:
  ${SCRIPT_DIR}/start_remote_faster_whisper_wsl.sh --state-root ${STATE_ROOT}
EOF
