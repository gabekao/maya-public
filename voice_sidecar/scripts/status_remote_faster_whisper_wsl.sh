#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec python3.12 "${SCRIPT_DIR}/remote_faster_whisper_admin.py" status "$@"
