#!/usr/bin/env bash
# Runs the benchmark runner (stdlib only) with the 3.15 venv. Arguments go to bench.runner.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venvs/3.15/bin/python -m bench.runner "$@"
