#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=remote_gemma_common.sh
source "${SCRIPT_DIR}/remote_gemma_common.sh"

STATE_ROOT="${REMOTE_GEMMA_DEFAULT_STATE_ROOT}"

usage() {
    echo "Usage: $0 [--state-root PATH]"
}

while (($#)); do
    case "$1" in
        --state-root)
            STATE_ROOT="${2:?missing --state-root value}"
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

remote_gemma_require_wsl_ubuntu "The remote Gemma stop helper"
remote_gemma_require_systemd
if [[ "${EUID}" -eq 0 ]]; then
    echo "Stop remote Gemma as its provisioned non-root service user." >&2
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

RUN_DIR="${STATE_ROOT}/run"
GEMMA_PID_FILE="${RUN_DIR}/gemma.pid"
mkdir -p "${RUN_DIR}"
exec 9>"${RUN_DIR}/remote-gemma.lock"
if ! flock -n 9; then
    echo "Another remote Gemma lifecycle command owns the run lock." >&2
    exit 1
fi

unit_property() {
    systemctl --user show "${REMOTE_GEMMA_SYSTEMD_UNIT}" \
        --property="$1" --value 2>/dev/null || true
}

GEMMA_PID=""
GEMMA_START=""
GEMMA_TOKEN=""
remote_gemma_read_pid_record \
    "${GEMMA_PID_FILE}" GEMMA_PID GEMMA_START GEMMA_TOKEN
UNIT_LOAD_STATE="$(unit_property LoadState)"
UNIT_ACTIVE_STATE="$(unit_property ActiveState)"
UNIT_MAIN_PID="$(unit_property MainPID)"
UNIT_TRANSIENT="$(unit_property Transient)"

if [[ "${UNIT_ACTIVE_STATE}" == "active" || "${UNIT_ACTIVE_STATE}" == "activating" ]]; then
    if [[ "${UNIT_TRANSIENT}" != "yes" \
          || "${UNIT_MAIN_PID}" != "${GEMMA_PID}" ]] \
        || ! remote_gemma_record_is_authorized \
            "${GEMMA_PID}" "${GEMMA_START}" "${GEMMA_TOKEN}"; then
        echo "The active ${REMOTE_GEMMA_SYSTEMD_UNIT} is not provably owned by Maya; refusing to stop it." >&2
        exit 1
    fi
    systemctl --user stop "${REMOTE_GEMMA_SYSTEMD_UNIT}"
    for _attempt in $(seq 1 100); do
        if ! remote_gemma_process_matches "${GEMMA_PID}" "${GEMMA_START}"; then
            break
        fi
        sleep 0.1
    done
    if remote_gemma_process_matches "${GEMMA_PID}" "${GEMMA_START}"; then
        echo "systemd did not stop the recorded Gemma process; its PID record was retained." >&2
        exit 1
    fi
elif remote_gemma_process_matches "${GEMMA_PID}" "${GEMMA_START}"; then
    echo "The recorded live process is not owned by the active systemd unit; refusing to signal it." >&2
    exit 1
fi

if [[ -f "${GEMMA_PID_FILE}" ]]; then
    read -r _pid _start recorded_token <"${GEMMA_PID_FILE}" || true
    if [[ -z "${GEMMA_TOKEN}" || "${recorded_token:-}" == "${GEMMA_TOKEN}" ]]; then
        rm -f -- "${GEMMA_PID_FILE}"
    fi
fi
if [[ -n "${UNIT_LOAD_STATE}" \
      && "${UNIT_LOAD_STATE}" != "not-found" \
      && "${UNIT_TRANSIENT}" == "yes" ]]; then
    systemctl --user reset-failed "${REMOTE_GEMMA_SYSTEMD_UNIT}" >/dev/null 2>&1 || true
fi
echo "Remote Gemma has been stopped."
