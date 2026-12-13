#!/usr/bin/env bash
set -euo pipefail

usage='Usage: [NODE_SEED=5678] [NODE_LR=0.003] [NODE_NUM_ITERS=1000] bash neural-ode/torch_run.sh {smoke|search|profile} OUTPUT_DIR [euler|ralston]'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 || $# == 3 ]] || { echo "$usage" >&2; exit 2; }
phase=$1
out=$2
solver=${3:-euler}
[[ $solver == euler || $solver == ralston ]] || { echo "$usage" >&2; exit 2; }
factors=(1 2 4 5 8 10 16 20 199)
repeats=1
seed=${NODE_SEED:-5678}
lr=${NODE_LR:-0.003}
num_iters=${NODE_NUM_ITERS:-1000}
flags=(--solver "$solver" --seed "$seed" --lr "$lr")
dir=$(cd "$(dirname "$0")" && pwd)
case "$phase" in
    smoke) bench="$dir/torch_verify_node.py"; factors=(4) ;;
    search) bench="$dir/torch_neural_ode.py"; repeats=3; flags+=(--num-iters "$num_iters"); export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 ;;
    profile) bench="$dir/torch_profile_node.py" ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
python_bin=${PYTHON:-python}
: "${CUDA_VISIBLE_DEVICES:?Select one GPU before running}"
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || { echo 'Select one GPU before running' >&2; exit 2; }
export OMP_NUM_THREADS=1
mkdir -p "$(dirname "$out")"
mkdir "$out"
cache=''
trap 'if [[ -n "$cache" ]]; then rm -rf -- "$cache"; fi' EXIT
for ((repeat=1; repeat<=repeats; repeat++)); do
    for factor in "${factors[@]}"; do
        cache=$(mktemp -d "${TMPDIR:-/tmp}/node-torch.XXXXXXXX")
        log="$out/$phase-k$factor-r$repeat.log"
        echo "$log"
        TORCHINDUCTOR_CACHE_DIR="$cache" TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda" \
            "$python_bin" -u "$bench" --unroll "$factor" "${flags[@]}" --output "${log%.log}.json" > "$log" 2>&1
        rm -rf -- "$cache"; cache=''
    done
done
