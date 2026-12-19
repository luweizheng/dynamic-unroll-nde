#!/usr/bin/env bash
set -euo pipefail

usage='Usage: bash jax_run.sh {search|smoke|profile} OUTPUT_DIR'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 && ( $1 == search || $1 == smoke || $1 == profile ) ]] || { echo "$usage" >&2; exit 2; }
dir=$(cd "$(dirname "$0")" && pwd)
out=$2
python_bin=${PYTHON:-python}
: "${CUDA_VISIBLE_DEVICES:?Select one GPU before running}"
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || { echo 'Select one GPU before running' >&2; exit 2; }
export OMP_NUM_THREADS=1 JAX_PLATFORM_NAME=gpu XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$(dirname "$out")"
mkdir "$out"
if [[ $1 == smoke ]]; then
    exec "$python_bin" -u "$dir/jax_verify_fbsde.py" --scale small --output-dir "$out" > "$out/smoke.log" 2>&1
fi
flags=(--seed "${FBSDE_SEED:-0}" --lr "${FBSDE_LR:-0.001}")
if [[ $1 == profile ]]; then
    bench=jax_profile_fbsde.py
    repeats=(1)
else
    bench=jax_fbsde.py
    flags+=(--num-iters "${FBSDE_NUM_ITERS:-1000}")
    repeats=(1 2 3)
fi
for repeat in "${repeats[@]}"; do
    for factor in 1 2 4 5 8 10 16 20 100; do
        base="$out/$1-k$factor-r$repeat"
        echo "$base.log"
        "$python_bin" -u "$dir/$bench" --unroll "$factor" "${flags[@]}" \
            --output "$base.json" > "$base.log" 2>&1
    done
done
