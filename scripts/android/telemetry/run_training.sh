#!/system/bin/sh
# Start context collection if needed, then run an instrumented native CLI.
set -eu
base="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
[ "$#" -gt 0 ] || { echo 'Usage: run_training.sh /path/to/native_train [arguments...]' >&2; exit 2; }
"$base/phone_logger.sh" start >&2
export MFT_LOG_DIR="$(cat "$base/current_session")"
exec "$@"
