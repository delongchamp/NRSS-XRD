#!/usr/bin/env bash
# Run the measured Glados recovery in an already built, budget-bound job.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "Usage: bash scripts/run_born_recovery.sh /absolute/path/to/recovery-packet" >&2
    exit 2
fi
packet="$(cd "$1" && pwd -P)"
exec bash "$packet/tools/complete.sh"
