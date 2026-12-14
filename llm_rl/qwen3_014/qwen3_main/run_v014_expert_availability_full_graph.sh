#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
if [ "$#" -eq 0 ]; then set -- run; fi
exec python3 -u analysis_eval/v014_orange_completion_20261117/run_availability_graph.py "$@"
