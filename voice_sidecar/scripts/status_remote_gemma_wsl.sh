#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=remote_gemma_common.sh
source "${SCRIPT_DIR}/remote_gemma_common.sh"

STATE_ROOT="${REMOTE_GEMMA_DEFAULT_STATE_ROOT}"
JSON_OUTPUT=0

usage() {
    echo "Usage: $0 [--state-root PATH] [--json]"
}

while (($#)); do
    case "$1" in
        --state-root)
            STATE_ROOT="${2:?missing --state-root value}"
            shift 2
            ;;
        --json)
            JSON_OUTPUT=1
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

remote_gemma_require_wsl_ubuntu "The remote Gemma status helper"
remote_gemma_require_systemd
if [[ "${EUID}" -eq 0 ]]; then
    echo "Inspect remote Gemma as its provisioned non-root service user." >&2
    exit 2
fi
STATE_ROOT="$(remote_gemma_normalize_state_root "${STATE_ROOT}")"

SERVICE_UID="$(id -u)"
export XDG_RUNTIME_DIR="/run/user/${SERVICE_UID}"
export DBUS_SESSION_BUS_ADDRESS="unix:path=${XDG_RUNTIME_DIR}/bus"
if [[ ! -S "${XDG_RUNTIME_DIR}/bus" ]] \
    || ! systemctl --user show-environment >/dev/null 2>&1; then
    echo "The persistent systemd user manager is unavailable." >&2
    exit 1
fi

GEMMA_PID_FILE="${STATE_ROOT}/run/gemma.pid"
GEMMA_MANIFEST="${STATE_ROOT}/gemma_manifest.json"
GEMMA_PID=""
GEMMA_START=""
GEMMA_TOKEN=""
remote_gemma_read_pid_record \
    "${GEMMA_PID_FILE}" GEMMA_PID GEMMA_START GEMMA_TOKEN

unit_property() {
    systemctl --user show "${REMOTE_GEMMA_SYSTEMD_UNIT}" \
        --property="$1" --value 2>/dev/null || true
}

emit_status() {
    local state="$1"
    local healthy="$2"
    local listener_scope="$3"
    local pid="$4"
    local detail="$5"
    if ((JSON_OUTPUT)); then
        python3.12 - \
            "${state}" "${healthy}" "${listener_scope}" "${pid}" "${detail}" \
            "${STATE_ROOT}" "${GEMMA_MANIFEST}" \
            "${REMOTE_GEMMA_SYSTEMD_UNIT}" <<'PY'
import json
import sys
from pathlib import Path

print(
    json.dumps(
        {
            "state": sys.argv[1],
            "healthy": sys.argv[2] == "true",
            "listener_scope": sys.argv[3],
            "pid": int(sys.argv[4]) if sys.argv[4].isdigit() else None,
            "detail": sys.argv[5],
            "endpoint": "http://127.0.0.1:8193",
            "state_root": sys.argv[6],
            "manifest_present": Path(sys.argv[7]).is_file(),
            "systemd_unit": sys.argv[8],
        },
        sort_keys=True,
    )
)
PY
    else
        echo "Remote Gemma: ${state}"
        echo "Health: ${healthy}"
        echo "Listener: ${listener_scope}"
        echo "Owner: systemd --user ${REMOTE_GEMMA_SYSTEMD_UNIT}"
        [[ -z "${pid}" ]] || echo "PID: ${pid}"
        echo "${detail}"
    fi
}

UNIT_LOAD_STATE="$(unit_property LoadState)"
UNIT_ACTIVE_STATE="$(unit_property ActiveState)"
UNIT_MAIN_PID="$(unit_property MainPID)"
UNIT_TRANSIENT="$(unit_property Transient)"

if [[ "${UNIT_ACTIVE_STATE}" != "active" \
      && "${UNIT_ACTIVE_STATE}" != "activating" ]]; then
    if remote_gemma_process_matches "${GEMMA_PID}" "${GEMMA_START}"; then
        emit_status "unowned" "false" "unknown" "${GEMMA_PID}" \
            "The PID record is live but its systemd user unit is inactive."
        exit 1
    fi
    if [[ -f "${GEMMA_PID_FILE}" ]]; then
        emit_status "stale" "false" "none" "${GEMMA_PID}" \
            "The PID record does not identify a live systemd-owned process."
        exit 1
    fi
    emit_status "stopped" "false" "none" "" \
        "No active transient unit or PID record exists."
    exit 3
fi

if [[ "${UNIT_LOAD_STATE}" == "not-found" \
      || "${UNIT_TRANSIENT}" != "yes" \
      || "${UNIT_MAIN_PID}" != "${GEMMA_PID}" ]] \
    || ! remote_gemma_record_is_authorized \
        "${GEMMA_PID}" "${GEMMA_START}" "${GEMMA_TOKEN}"; then
    emit_status "unauthorized" "false" "unknown" "${UNIT_MAIN_PID}" \
        "The active user unit is not provably owned by the Maya launcher."
    exit 1
fi

HEALTHY=false
if curl --fail --silent --max-time 2 \
    "http://${REMOTE_GEMMA_HOST}:${REMOTE_GEMMA_PORT}/health" >/dev/null \
    && remote_gemma_model_is_ready; then
    HEALTHY=true
fi

LISTENER_SCOPE="missing"
set +e
remote_gemma_listener_is_loopback_only
LISTENER_RESULT=$?
set -e
case "${LISTENER_RESULT}" in
    0)
        LISTENER_SCOPE="loopback-only"
        ;;
    1)
        LISTENER_SCOPE="missing"
        ;;
    *)
        LISTENER_SCOPE="unsafe"
        ;;
esac

if [[ "${HEALTHY}" == true && "${LISTENER_SCOPE}" == "loopback-only" ]]; then
    emit_status "running" "true" "${LISTENER_SCOPE}" "${GEMMA_PID}" \
        "Gemma is healthy and owned by the persistent systemd user manager."
    exit 0
fi
emit_status "degraded" "${HEALTHY}" "${LISTENER_SCOPE}" "${GEMMA_PID}" \
    "The systemd-owned process is running but health or listener verification failed."
exit 1
