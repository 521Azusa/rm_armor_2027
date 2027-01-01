#!/usr/bin/env bash
set -eu
project="$(cd -- "$(dirname -- "$0")" && pwd)"
python_bin="${ARMOR_PYTHON:-/usr/bin/python3}"
if [[ -x "$project/.venv/bin/python" && -z "${ARMOR_PYTHON:-}" ]]; then
    python_bin="$project/.venv/bin/python"
fi
exec "$python_bin" "$project/main.py" "$@"
