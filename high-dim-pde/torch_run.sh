#!/usr/bin/env bash
set -euo pipefail

usage='Usage: bash torch_run.sh {search|smoke|profile} OUTPUT_DIR'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 ]] || { echo "$usage" >&2; exit 2; }
phase=$1
out=$2
dir=$(cd "$(dirname "$0")" && pwd)
python_bin=${PYTHON:-python}
factors=(1 2 4 5 8 10 16 20 100)
repeats=1
flags=(--seed "${FBSDE_SEED:-0}" --lr "${FBSDE_LR:-0.001}")
case "$phase" in
    smoke)
        bench=torch_verify_fbsde.py
        factors=(1 2)
        flags+=(--batch-size 4 --dim 4 --width-size 16 --depth 2 --num-timesteps 7) ;;
    search)
        bench=torch_fbsde.py
        repeats=3
        flags+=(--num-iters "${FBSDE_NUM_ITERS:-1000}")
        export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 ;;
    profile) bench=torch_profile_fbsde.py ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
: "${CUDA_VISIBLE_DEVICES:?Select one GPU before running}"
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || { echo 'Select one GPU before running' >&2; exit 2; }
export OMP_NUM_THREADS=1
mkdir -p "$(dirname "$out")"
mkdir "$out"
cache=''
trap 'if [[ -n "$cache" ]]; then rm -rf -- "$cache"; fi' EXIT
for ((repeat=1; repeat<=repeats; repeat++)); do
    for factor in "${factors[@]}"; do
        cache=$(mktemp -d "${TMPDIR:-/tmp}/fbsde-torch.XXXXXXXX")
        base="$out/$phase-k$factor-r$repeat"
        echo "$base.log"
        TORCHINDUCTOR_CACHE_DIR="$cache" TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda" \
            "$python_bin" -u "$dir/$bench" --unroll "$factor" "${flags[@]}" \
            --output "$base.json" > "$base.log" 2>&1
        rm -rf -- "$cache"; cache=''
    done
done
