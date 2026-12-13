#!/usr/bin/env bash
set -euo pipefail

usage='Usage: [NODE_SEED=5678] [NODE_LR=0.003] [NODE_NUM_ITERS=1000] bash neural-ode/jax_run.sh {compare|search} OUTPUT_DIR [euler|ralston]'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 || $# == 3 ]] || { echo "$usage" >&2; exit 2; }
phase=$1
out=$2
solver=${3:-euler}
[[ $phase == compare || $phase == search ]] || { echo "$usage" >&2; exit 2; }
[[ $solver == euler || $solver == ralston ]] || { echo "$usage" >&2; exit 2; }
factors=(1 2 4 5 8 10 16 20 199)
seed=${NODE_SEED:-5678}
lr=${NODE_LR:-0.003}
num_iters=${NODE_NUM_ITERS:-1000}
flags=(--solver "$solver" --seed "$seed" --lr "$lr" --num-iters "$num_iters")
dir=$(cd "$(dirname "$0")" && pwd)
python_bin=${PYTHON:-python}
: "${CUDA_VISIBLE_DEVICES:?Select one GPU before running}"
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || { echo 'Select one GPU before running' >&2; exit 2; }
export OMP_NUM_THREADS=1 JAX_PLATFORM_NAME=gpu
mkdir -p "$(dirname "$out")"
mkdir "$out"

run_one() {
    local name=$1
    shift
    echo "$out/$name.log"
    "$python_bin" -u "$dir/jax_neural_ode.py" "${flags[@]}" "$@" \
        --output "$out/$name.json" > "$out/$name.log" 2>&1
}

for repeat in 1 2 3; do
    if [[ $phase == compare ]]; then
        run_one "${solver}-A$repeat" --diffrax-solver
        run_one "${solver}-B$repeat" --unroll 1
        run_one "${solver}-C$repeat" --unroll 2
    else
        for factor in "${factors[@]}"; do
            run_one "search-k$factor-r$repeat" --unroll "$factor"
        done
    fi
done
