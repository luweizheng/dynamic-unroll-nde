#!/usr/bin/env bash
# Rebuild the paper summaries and PDF panels from the recorded measurements.
set -euo pipefail
root=${1:-results}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'import sys; sys.exit("Enable Python validation (unset PYTHONOPTIMIZE)") if not __debug__ else None'
python -m experiments.search.summarize_unroll_results "$root/raw/unroll-search"
for gpu in v100 a800 rtx4090; do
    for framework in jax torch; do
        reports="$root/processed/evaluation/$gpu/$framework"
        model="$root/models/$gpu/$framework-model"
        python -m experiments.evaluation.evaluate "$root/raw/synthetic/$gpu" "$model" --output-dir "$reports" \
            --search-root "$root/raw/unroll-search"
        python -m experiments.evaluation.validate_holdout "$root/raw/synthetic/$gpu" "$model" --output-dir "$reports"
    done
    python -m experiments.evaluation.compare_diffrax "$gpu" --root "$root"
done
for module in profiling.summarize_fbsde evaluation.budget evaluation.ablation \
              evaluation.summarize_overhead figures.motivation figures.performance; do
    python -m "experiments.$module" --root "$root"
done
