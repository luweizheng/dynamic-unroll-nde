#!/usr/bin/env bash
set -euo pipefail

dir=$(cd "$(dirname "$0")" && pwd)
factors=(1 2 4 5 8 10 16 20 99)
phases='smoke|compare|search'
usage="Usage: bash jax_run.sh {$phases} OUTPUT_DIR [euler|ralston]"
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 || $# == 3 ]] || { echo "$usage" >&2; exit 2; }
phase=$1
out=$2
solver=${3:-ralston}
[[ $phase =~ ^($phases)$ && $solver =~ ^(euler|ralston)$ ]] || { echo "$usage" >&2; exit 2; }
: "${CUDA_VISIBLE_DEVICES:?Select one GPU before running}"
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || { echo 'Select one GPU before running' >&2; exit 2; }
export OMP_NUM_THREADS=1
python_bin=${PYTHON:-python}
mkdir -p "$(dirname "$out")"
mkdir "$out"
export JAX_PLATFORM_NAME=gpu XLA_PYTHON_CLIENT_PREALLOCATE=false
if [[ $phase == smoke ]]; then
    exec "$python_bin" -u "$dir/jax_verify_ncde.py" --scale small --output-dir "$out" > "$out/smoke.log" 2>&1
fi
flags=(--solver "$solver" --seed "${NCDE_SEED:-5678}" --lr "${NCDE_LR:-0.01}")
bench="$dir/jax_neural_cde.py"
flags+=(--num-iters "${NCDE_NUM_ITERS:-1000}")

run_one() {
    local base="$out/$1"
    shift
    echo "$base.log"
    "$python_bin" -u "$bench" "${flags[@]}" "$@" --output "$base.json" > "$base.log" 2>&1
}

for repeat in 1 2 3; do
    if [[ $phase == compare ]]; then
        run_one "${solver}-A$repeat" --diffrax-solver
        run_one "${solver}-B$repeat" --unroll 1
        run_one "${solver}-C$repeat" --unroll 2
    else
        for factor in "${factors[@]}"; do
            run_one "$phase-k$factor-r$repeat" --unroll "$factor"
        done
    fi
done
