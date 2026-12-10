#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
solver=${1:-euler}
output_dir=${2:-results}
python_bin=${PYTHON:-python}
mkdir -p "$output_dir"
for rep in 1 2 3; do
    "$python_bin" neural_ode.py --solver "$solver" --diffrax-solver --output "$output_dir/${solver}-A${rep}.json"
    "$python_bin" neural_ode.py --solver "$solver" --unroll 1 --output "$output_dir/${solver}-B${rep}.json"
    "$python_bin" neural_ode.py --solver "$solver" --unroll 2 --output "$output_dir/${solver}-C${rep}.json"
done
