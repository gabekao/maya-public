#!/usr/bin/env bash
set -Eeuo pipefail

STATE_ROOT="${HOME}/.local/share/maya-public-voice-sidecar"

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

if [[ "$(uname -s)" != "Linux" ]] || ! grep -qi microsoft /proc/version; then
    echo "This stop helper must run inside WSL." >&2
    exit 2
fi
DISTRO_RELEASE="$(. /etc/os-release; printf '%s:%s' "${ID}" "${VERSION_ID}")"
if [[ "${DISTRO_RELEASE}" != "ubuntu:24.04" ]]; then
    echo "This stop helper requires Ubuntu 24.04, found ${DISTRO_RELEASE}." >&2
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

RUN_DIR="${STATE_ROOT}/run"
SUPERVISOR_PID_FILE="${RUN_DIR}/supervisor.pid"
QWEN_PID_FILE="${RUN_DIR}/qwen.pid"
GEMMA_PID_FILE="${RUN_DIR}/gemma.pid"
GATEWAY_PID_FILE="${RUN_DIR}/gateway.pid"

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

read_record() {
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

process_matches() {
    local pid="$1"
    local expected_start="$2"
    local actual_start
    [[ "${pid}" =~ ^[0-9]+$ && "${expected_start}" =~ ^[0-9]+$ ]] || return 1
    actual_start="$(process_start_ticks "${pid}")" || return 1
    [[ "${actual_start}" == "${expected_start}" ]]
}

group_owned_by_token() {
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
        if [[ ! -r "/proc/${member_pid}/environ" ]] \
            || ! tr '\0' '\n' <"/proc/${member_pid}/environ" \
                | grep -Fqx "MAYA_PUBLIC_VOICE_RUN_TOKEN=${expected_token}"; then
            return 1
        fi
    done < <(ps -e -o pid=,pgid=)
    ((found == 1))
}

authorize_group() {
    local pid="$1"
    local expected_start="$2"
    local expected_token="$3"
    local supervisor_token="$4"
    local pgid
    [[ -n "${expected_token}" && "${expected_token}" == "${supervisor_token}" ]] \
        || return 1
    if process_matches "${pid}" "${expected_start}"; then
        pgid="$(ps -o pgid= -p "${pid}" | tr -d '[:space:]')"
        [[ "${pgid}" == "${pid}" ]] && return 0
    fi
    group_owned_by_token "${pid}" "${expected_token}"
}

remove_record_if_token() {
    local record="$1"
    local expected_token="$2"
    local pid
    local start
    local token
    [[ -f "${record}" ]] || return 0
    read -r pid start token <"${record}" || return 0
    if [[ -n "${expected_token}" && "${token}" == "${expected_token}" ]]; then
        rm -f -- "${record}"
    fi
}

SUPERVISOR_PID=""
SUPERVISOR_START=""
SUPERVISOR_TOKEN=""
QWEN_PID=""
QWEN_START=""
QWEN_TOKEN=""
GEMMA_PID=""
GEMMA_START=""
GEMMA_TOKEN=""
GATEWAY_PID=""
GATEWAY_START=""
GATEWAY_TOKEN=""
read_record \
    "${SUPERVISOR_PID_FILE}" \
    SUPERVISOR_PID SUPERVISOR_START SUPERVISOR_TOKEN
read_record "${QWEN_PID_FILE}" QWEN_PID QWEN_START QWEN_TOKEN
read_record "${GEMMA_PID_FILE}" GEMMA_PID GEMMA_START GEMMA_TOKEN
read_record "${GATEWAY_PID_FILE}" GATEWAY_PID GATEWAY_START GATEWAY_TOKEN

RUN_TOKEN="${SUPERVISOR_TOKEN}"
if [[ -z "${RUN_TOKEN}" && -n "${QWEN_TOKEN}" ]]; then
    RUN_TOKEN="${QWEN_TOKEN}"
fi
if [[ -z "${RUN_TOKEN}" && -n "${GEMMA_TOKEN}" ]]; then
    RUN_TOKEN="${GEMMA_TOKEN}"
fi
if [[ -z "${RUN_TOKEN}" && -n "${GATEWAY_TOKEN}" ]]; then
    RUN_TOKEN="${GATEWAY_TOKEN}"
fi
if [[ ! "${RUN_TOKEN}" =~ ^[0-9a-f-]{36}$ ]]; then
    echo "No valid voice-sidecar PID record was found."
    exit 0
fi

QWEN_AUTHORIZED=0
GEMMA_AUTHORIZED=0
GATEWAY_AUTHORIZED=0
if authorize_group \
    "${QWEN_PID}" "${QWEN_START}" "${QWEN_TOKEN}" "${RUN_TOKEN}"; then
    QWEN_AUTHORIZED=1
fi
if authorize_group \
    "${GEMMA_PID}" "${GEMMA_START}" "${GEMMA_TOKEN}" "${RUN_TOKEN}"; then
    GEMMA_AUTHORIZED=1
fi
if authorize_group \
    "${GATEWAY_PID}" "${GATEWAY_START}" "${GATEWAY_TOKEN}" "${RUN_TOKEN}"; then
    GATEWAY_AUTHORIZED=1
fi

SUPERVISOR_AUTHORIZED=0
if [[ "${SUPERVISOR_TOKEN}" == "${RUN_TOKEN}" ]] \
    && process_matches "${SUPERVISOR_PID}" "${SUPERVISOR_START}"; then
    SUPERVISOR_AUTHORIZED=1
    kill -TERM "${SUPERVISOR_PID}" 2>/dev/null || true
fi
if ((GATEWAY_AUTHORIZED)); then
    kill -TERM -- "-${GATEWAY_PID}" 2>/dev/null || true
fi
if ((QWEN_AUTHORIZED)); then
    kill -TERM -- "-${QWEN_PID}" 2>/dev/null || true
fi
if ((GEMMA_AUTHORIZED)); then
    kill -TERM -- "-${GEMMA_PID}" 2>/dev/null || true
fi

for _attempt in $(seq 1 40); do
    any_running=0
    if ((SUPERVISOR_AUTHORIZED)) \
        && process_matches "${SUPERVISOR_PID}" "${SUPERVISOR_START}"; then
        any_running=1
    fi
    if ((GATEWAY_AUTHORIZED)) \
        && group_owned_by_token "${GATEWAY_PID}" "${GATEWAY_TOKEN}"; then
        any_running=1
    fi
    if ((QWEN_AUTHORIZED)) \
        && group_owned_by_token "${QWEN_PID}" "${QWEN_TOKEN}"; then
        any_running=1
    fi
    if ((GEMMA_AUTHORIZED)) \
        && group_owned_by_token "${GEMMA_PID}" "${GEMMA_TOKEN}"; then
        any_running=1
    fi
    ((any_running == 0)) && break
    sleep 0.25
done

if ((GATEWAY_AUTHORIZED)) \
    && group_owned_by_token "${GATEWAY_PID}" "${GATEWAY_TOKEN}"; then
    kill -KILL -- "-${GATEWAY_PID}" 2>/dev/null || true
fi
if ((QWEN_AUTHORIZED)) \
    && group_owned_by_token "${QWEN_PID}" "${QWEN_TOKEN}"; then
    kill -KILL -- "-${QWEN_PID}" 2>/dev/null || true
fi
if ((GEMMA_AUTHORIZED)) \
    && group_owned_by_token "${GEMMA_PID}" "${GEMMA_TOKEN}"; then
    kill -KILL -- "-${GEMMA_PID}" 2>/dev/null || true
fi
if ((SUPERVISOR_AUTHORIZED)) \
    && process_matches "${SUPERVISOR_PID}" "${SUPERVISOR_START}"; then
    kill -KILL "${SUPERVISOR_PID}" 2>/dev/null || true
fi

sleep 0.1
UNRESOLVED=0
if ((GATEWAY_AUTHORIZED)) \
    && group_owned_by_token "${GATEWAY_PID}" "${GATEWAY_TOKEN}"; then
    echo "The recorded gateway process group did not stop cleanly; its PID record was retained." >&2
    UNRESOLVED=1
else
    remove_record_if_token "${GATEWAY_PID_FILE}" "${RUN_TOKEN}"
fi
if ((QWEN_AUTHORIZED)) \
    && group_owned_by_token "${QWEN_PID}" "${QWEN_TOKEN}"; then
    echo "The recorded Qwen process group did not stop cleanly; its PID record was retained." >&2
    UNRESOLVED=1
else
    remove_record_if_token "${QWEN_PID_FILE}" "${RUN_TOKEN}"
fi
if ((GEMMA_AUTHORIZED)) \
    && group_owned_by_token "${GEMMA_PID}" "${GEMMA_TOKEN}"; then
    echo "The recorded Gemma process group did not stop cleanly; its PID record was retained." >&2
    UNRESOLVED=1
else
    remove_record_if_token "${GEMMA_PID_FILE}" "${RUN_TOKEN}"
fi
if ((SUPERVISOR_AUTHORIZED)) \
    && process_matches "${SUPERVISOR_PID}" "${SUPERVISOR_START}"; then
    echo "The recorded supervisor did not stop cleanly; its PID record was retained." >&2
    UNRESOLVED=1
else
    remove_record_if_token "${SUPERVISOR_PID_FILE}" "${RUN_TOKEN}"
fi

if ((UNRESOLVED)); then
    exit 1
fi
echo "Recorded Maya voice-sidecar processes have been stopped."
