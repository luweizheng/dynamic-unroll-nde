#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Select a GPU externally (or use the device allocated by Slurm).
python_bin="${PYTHON:-python}"
output_dir="${OUTPUT_DIR:-results/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$output_dir"
for solver in euler ralston; do
    for repeat in 1 2 3; do
        for group in A B C; do
            options=()
            case "$group" in
                A) options=(--diffrax-solver --unroll 1) ;;
                B) options=(--unroll 1) ;;
                C) options=(--unroll 2) ;; # Fixed k=2, not an autotuner prediction.
            esac
            name="$output_dir/${solver}-${group}-${repeat}"
            "$python_bin" -u neural_cde.py "$@" --solver "$solver" "${options[@]}" \
                --output "$name.json" > "$name.log" 2>&1
        done
    done
done
