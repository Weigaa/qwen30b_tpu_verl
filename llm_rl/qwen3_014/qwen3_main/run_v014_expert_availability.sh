#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
exec python3 -u analysis_eval/v014_orange_completion_20261117/run_availability.py "${1:-run}"
