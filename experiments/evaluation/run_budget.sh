#!/usr/bin/env bash
set -euo pipefail
# Run the full short-budget grid with one visible GPU from the repository root.
framework=${1:?expected jax or torch}
out=${2:-results}/raw/budgets/rtx4090/$framework-short
[[ $framework == jax || $framework == torch ]] || exit 2
: "${CUDA_VISIBLE_DEVICES:?select a single GPU}"
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || exit 2
mkdir -p "$(dirname "$out")"
mkdir "$out"
python=${PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $framework == torch ]]; then
    export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCHINDUCTOR_COMPILE_THREADS=1
fi
sha256sum neural-ode/"$framework"_neural_ode.py high-dim-pde/{"$framework"_fbsde,fbsde_common}.py > "$out/source.sha256"
for repeat in 1 2 3; do
    for task in euler ralston euler-maruyama; do
        if [[ $task == euler-maruyama ]]; then
            cmd=("high-dim-pde/${framework}_fbsde.py" --seed 0 --lr 0.001)
        else
            cmd=("neural-ode/${framework}_neural_ode.py" --solver "$task" --seed 5678 --lr 0.003)
        fi
        full=199
        if [[ $task == euler-maruyama ]]; then full=100; fi
        for factor in 1 2 4 5 8 10 16 20 "$full"; do
            stem=$out/$task-k$factor-r$repeat
            echo "$(date -Is) $stem"
            cache=$(mktemp -d)
            trap 'rm -rf -- "$cache"' EXIT
            TORCHINDUCTOR_CACHE_DIR=$cache TRITON_CACHE_DIR=$cache/triton CUDA_CACHE_PATH=$cache/cuda \
                "$python" "${cmd[@]}" --unroll "$factor" --num-iters 100 --output "$stem.json" > "$stem.log" 2>&1
            echo "$(date -Is) done $stem"
            rm -rf -- "$cache"
            trap - EXIT
        done
    done
done
date -Is
