#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python}"
exec "$python_bin" -u collect.py --python "$python_bin" "$@"
