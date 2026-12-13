#!/usr/bin/env bash
# Runs bench.diag_w5_gc on every build (pinned to one CPU) into results/<UTC>_diag_w5_gc/.
set -euo pipefail
cd "$(dirname "$0")/.."
out="results/$(date -u +%Y%m%dT%H%M%SZ)_diag_w5_gc"
mkdir -p "$out"
git rev-parse HEAD > "$out/git_commit.txt"
for v in 3.14 3.14t 3.15 3.15t; do
    echo "== $v"
    PYTHONHASHSEED=0 PYTHONPATH=. taskset -c 0 ".venvs/$v/bin/python" -m bench.diag_w5_gc | tee -a "$out/records.jsonl"
done
(cd "$out" && sha256sum git_commit.txt records.jsonl > SHA256SUMS)
echo "written to $out"
