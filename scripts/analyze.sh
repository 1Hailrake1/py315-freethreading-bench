#!/usr/bin/env bash
# Tables and figures for one run: ./scripts/analyze.sh <run_id>
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. exec .venvs/analysis/bin/python -m analysis.analyze "results/$1"
