#!/usr/bin/env bash

# Shared pins and process-safety helpers for the Gemma-only WSL runtime.
# This file is sourced by the remote Gemma lifecycle scripts.

readonly REMOTE_GEMMA_MODEL_ID="google/gemma-4-12B-it-qat-q4_0-gguf"
readonly REMOTE_GEMMA_MODEL_REVISION="29d097773436b69ff9feafd636ab4cf873786537"
readonly REMOTE_GEMMA_MODEL_FILE="gemma-4-12b-it-qat-q4_0.gguf"
readonly REMOTE_GEMMA_MODEL_SIZE="6975879296"
readonly REMOTE_GEMMA_MODEL_SHA256="93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b"
readonly REMOTE_GEMMA_MMPROJ_FILE="mmproj-gemma-4-12b-it-qat-q4_0.gguf"
readonly REMOTE_GEMMA_MMPROJ_SIZE="175115616"
readonly REMOTE_GEMMA_MMPROJ_SHA256="cb018338a7538a9814d994bfe54644c71eb7ed54e31eae2f721e45fd3c260da7"
readonly REMOTE_GEMMA_LLAMA_CPP_RELEASE="b10280"
readonly REMOTE_GEMMA_LLAMA_CPP_COMMIT="61881b1f7f0b13d9e46d561fc25afcd6bbaec479"

readonly REMOTE_GEMMA_HUGGINGFACE_HUB_VERSION="1.26.0"
readonly REMOTE_GEMMA_CUDA_CCCL_VERSION="13.0.85"
readonly REMOTE_GEMMA_CUDA_CRT_VERSION="13.0.88"
readonly REMOTE_GEMMA_CUDA_NVCC_VERSION="13.0.88"
readonly REMOTE_GEMMA_CUDA_RUNTIME_VERSION="13.0.96"
readonly REMOTE_GEMMA_CUBLAS_VERSION="13.1.0.3"
readonly REMOTE_GEMMA_NVVM_VERSION="13.0.88"

readonly REMOTE_GEMMA_HOST="127.0.0.1"
readonly REMOTE_GEMMA_PORT="8193"
readonly REMOTE_GEMMA_SYSTEMD_UNIT="maya-public-remote-gemma.service"
readonly REMOTE_GEMMA_DEFAULT_STATE_ROOT="${HOME}/.local/share/maya-public-remote-gemma"

remote_gemma_require_wsl_ubuntu() {
    local label="$1"
    local distro_release
    if [[ "$(uname -s)" != "Linux" ]] || ! grep -qi microsoft /proc/version; then
        echo "${label} must run inside WSL." >&2
        return 2
    fi
    distro_release="$(. /etc/os-release; printf '%s:%s' "${ID}" "${VERSION_ID}")"
    if [[ "${distro_release}" != "ubuntu:24.04" ]]; then
        echo "${label} requires Ubuntu 24.04, found ${distro_release}." >&2
        return 2
    fi
}

remote_gemma_normalize_state_root() {
    local candidate="$1"
    local normalized
    if [[ "${candidate}" == "~" || "${candidate}" == "~/"* ]]; then
        candidate="${HOME}${candidate:1}"
    fi
    normalized="$(readlink -m -- "${candidate}")"
    if [[ "${normalized}" == / || "${normalized}" == "${HOME}" ]]; then
        echo "State root must be a dedicated child directory, not / or the home directory." >&2
        return 2
    fi
    if [[ "${normalized}" == /mnt || "${normalized}" == /mnt/* ]]; then
        echo "State root must be on WSL's ext4 filesystem, not under /mnt." >&2
        return 2
    fi
    if [[ -e "${normalized}" && ! -d "${normalized}" ]]; then
        echo "State root exists but is not a directory: ${normalized}" >&2
        return 2
    fi
    printf '%s\n' "${normalized}"
}

remote_gemma_require_systemd() {
    if [[ "$(ps -p 1 -o comm= | tr -d '[:space:]')" != "systemd" ]]; then
        echo "Remote Gemma requires systemd as WSL PID 1." >&2
        return 1
    fi
    for executable in systemctl systemd-run; do
        if ! command -v "${executable}" >/dev/null 2>&1; then
            echo "Remote Gemma requires ${executable}." >&2
            return 1
        fi
    done
}

remote_gemma_require_user_linger() {
    local linger
    linger="$(loginctl show-user "$(id -u)" --property=Linger --value 2>/dev/null || true)"
    if [[ "${linger}" != "yes" ]]; then
        echo "Persistent remote Gemma requires systemd linger for $(id -un)." >&2
        echo "Run as root: loginctl enable-linger $(id -un)" >&2
        return 1
    fi
}

remote_gemma_process_start_ticks() {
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

remote_gemma_read_pid_record() {
    local record="$1"
    local pid_name="$2"
    local start_name="$3"
    local token_name="$4"
    local parsed_pid=""
    local parsed_start=""
    local parsed_token=""
    if [[ -f "${record}" ]]; then
        read -r parsed_pid parsed_start parsed_token <"${record}" || true
    fi
    printf -v "${pid_name}" '%s' "${parsed_pid}"
    printf -v "${start_name}" '%s' "${parsed_start}"
    printf -v "${token_name}" '%s' "${parsed_token}"
}

remote_gemma_process_matches() {
    local pid="$1"
    local expected_start="$2"
    local actual_start
    [[ "${pid}" =~ ^[0-9]+$ && "${expected_start}" =~ ^[0-9]+$ ]] || return 1
    actual_start="$(remote_gemma_process_start_ticks "${pid}")" || return 1
    [[ "${actual_start}" == "${expected_start}" ]]
}

remote_gemma_process_has_token() {
    local pid="$1"
    local expected_token="$2"
    [[ "${pid}" =~ ^[0-9]+$ && "${expected_token}" =~ ^[0-9a-f-]{36}$ ]] \
        || return 1
    [[ -r "/proc/${pid}/environ" ]] || return 1
    tr '\0' '\n' <"/proc/${pid}/environ" \
        | grep -Fqx "MAYA_PUBLIC_REMOTE_GEMMA_RUN_TOKEN=${expected_token}"
}

remote_gemma_group_owned_by_token() {
    local pgid="$1"
    local expected_token="$2"
    local member_pid
    local member_pgid
    local found=0
    [[ "${pgid}" =~ ^[0-9]+$ && "${expected_token}" =~ ^[0-9a-f-]{36}$ ]] \
        || return 1
    while read -r member_pid member_pgid; do
        [[ "${member_pgid}" == "${pgid}" ]] || continue
        found=1
        remote_gemma_process_has_token "${member_pid}" "${expected_token}" \
            || return 1
    done < <(ps -e -o pid=,pgid=)
    ((found == 1))
}

remote_gemma_record_is_authorized() {
    local pid="$1"
    local expected_start="$2"
    local expected_token="$3"
    local pgid
    remote_gemma_process_matches "${pid}" "${expected_start}" || return 1
    remote_gemma_process_has_token "${pid}" "${expected_token}" || return 1
    pgid="$(ps -o pgid= -p "${pid}" | tr -d '[:space:]')"
    [[ "${pgid}" == "${pid}" ]] || return 1
    remote_gemma_group_owned_by_token "${pgid}" "${expected_token}"
}

remote_gemma_listener_is_loopback_only() {
    python3.12 - "${REMOTE_GEMMA_PORT}" <<'PY'
import sys
from pathlib import Path

port = int(sys.argv[1])
port_hex = f"{port:04X}"
listeners: list[tuple[str, str]] = []
for table_name in ("tcp", "tcp6"):
    table = Path("/proc/net") / table_name
    if not table.is_file():
        continue
    for row in table.read_text(encoding="ascii").splitlines()[1:]:
        fields = row.split()
        if len(fields) < 4 or fields[3] != "0A":
            continue
        address, separator, row_port = fields[1].partition(":")
        if separator and row_port.upper() == port_hex:
            listeners.append((table_name, address.upper()))

if not listeners:
    raise SystemExit(1)
for table_name, address in listeners:
    if table_name != "tcp" or address != "0100007F":
        raise SystemExit(2)
PY
}

remote_gemma_model_is_ready() {
    python3.12 - \
        "${REMOTE_GEMMA_HOST}" \
        "${REMOTE_GEMMA_PORT}" \
        "${REMOTE_GEMMA_MODEL_ID}" <<'PY'
import json
import sys
import urllib.request

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(
    f"http://{sys.argv[1]}:{int(sys.argv[2])}/v1/models",
    timeout=2,
) as response:
    payload = json.load(response)
models = payload.get("data") if isinstance(payload, dict) else None
if not isinstance(models, list):
    raise SystemExit(1)
model_ids = {
    model.get("id")
    for model in models
    if isinstance(model, dict) and isinstance(model.get("id"), str)
}
raise SystemExit(0 if sys.argv[3] in model_ids else 1)
PY
}
