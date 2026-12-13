#!/usr/bin/env bash
# Installs the pinned interpreters with uv and creates one locked venv per interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."

PY315=$(python3 -c "import re;print(re.search(r'PY315 = \"(.+)\"', open('bench/config.py').read())[1])")
PY314=$(python3 -c "import re;print(re.search(r'PY314 = \"(.+)\"', open('bench/config.py').read())[1])")

# Interpreter builds straight from the python-build-standalone GitHub releases.
export UV_PYTHON_INSTALL_MIRROR=${UV_PYTHON_INSTALL_MIRROR:-https://github.com/astral-sh/python-build-standalone/releases/download}

uv python install "$PY315" "${PY315}t" "$PY314" "${PY314}t"

for spec in "3.15:$PY315" "3.15t:${PY315}t" "3.14:$PY314" "3.14t:${PY314}t"; do
    name=${spec%%:*}
    req=${spec#*:}
    UV_PROJECT_ENVIRONMENT=".venvs/$name" uv sync --frozen --python "$req" --group test
done
UV_PROJECT_ENVIRONMENT=".venvs/analysis" uv sync --frozen --python "$PY315" --group analysis --group perf --group test

for name in 3.15 3.15t 3.14 3.14t; do
    ".venvs/$name/bin/python" -c "import sys, numpy; print(sys.version.split()[0], 'gil' if sys._is_gil_enabled() else 'nogil', 'numpy', numpy.__version__)"
done
