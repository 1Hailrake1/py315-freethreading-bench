#!/usr/bin/env bash
# After filling results/<run_id>/server.json: verify raw files against SHA256SUMS, then rewrite it.
set -euo pipefail
cd "$(dirname "$0")/../results/$1"
echo "verify (server.json is expected to differ after you fill it):"
sha256sum -c SHA256SUMS | grep -v ": OK$" || echo "all files unchanged"
if sha256sum -c SHA256SUMS 2>/dev/null | grep -v ": OK$" | grep -qv "^server.json:"; then
    echo "a file other than server.json changed; not rewriting SHA256SUMS" >&2
    exit 1
fi
find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs sha256sum > SHA256SUMS
echo "SHA256SUMS rewritten"
