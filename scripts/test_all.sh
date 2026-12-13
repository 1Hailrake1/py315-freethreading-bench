#!/usr/bin/env bash
# Runs the correctness tests on every benchmark interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
for v in 3.15 3.15t 3.14 3.14t; do
    echo "== $v"
    PYTHONPATH=. ".venvs/$v/bin/python" -m pytest -q
done
