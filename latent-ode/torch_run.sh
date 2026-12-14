#!/usr/bin/env bash
set -euo pipefail

dir=$(cd "$(dirname "$0")" && pwd)
factors=(1 2 4 5 8 10 16 19)
phases='smoke|search|profile'
usage="Usage: bash torch_run.sh {$phases} OUTPUT_DIR [euler|ralston]"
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
flags=(--solver "$solver" --seed "${LODE_SEED:-5678}" --lr "${LODE_LR:-0.01}")
bench="$dir/torch_latent_ode.py"
repeats=3
case "$phase" in
    smoke)
        bench="$dir/torch_verify_lode.py"
        repeats=1
        factors=(1 2)
        flags+=(--dataset-size 8 --batch-size 4 --num-timesteps 8 --width-size 8 --hidden-size 4 --latent-size 4) ;;
    profile) bench="$dir/torch_profile_lode.py"; repeats=1 ;;
    search)
        flags+=(--num-iters "${LODE_NUM_ITERS:-1000}")
        export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 ;;
esac

cache=''
trap 'if [[ -n "$cache" ]]; then rm -rf -- "$cache"; fi' EXIT
run_one() {
    local base="$out/$1"
    shift
    cache=$(mktemp -d "${TMPDIR:-/tmp}/lode-torch.XXXXXXXX")
    export TORCHINDUCTOR_CACHE_DIR="$cache" TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
    echo "$base.log"
    "$python_bin" -u "$bench" "${flags[@]}" "$@" --output "$base.json" > "$base.log" 2>&1
    if [[ -n $cache ]]; then rm -rf -- "$cache"; cache=''; fi
}

for ((repeat=1; repeat<=repeats; repeat++)); do
    for factor in "${factors[@]}"; do
        run_one "$phase-k$factor-r$repeat" --unroll "$factor"
    done
done
