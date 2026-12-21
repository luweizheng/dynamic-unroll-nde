# Reproducing the GADUS experiments

Run commands from the repository root. The experiment code lives here. The local
`results/` directory contains the measurement bundle and all generated reports.
A Git checkout alone does not include the bundle. The original measurements
and trained regressors are required to reproduce the reported numbers.

## Rebuild the paper results on CPU

Use a working copy of the bundle. The following command regenerates summaries,
evaluation reports, ablations and PDF panels in that copy. It leaves the measured
JSON files and saved regressors intact. It does not launch GPU training.

```bash
bash experiments/reproduce.sh results
```

The argument can be an absolute path to another bundle. Use Python 3.11 with
NumPy 1.26.3, XGBoost 2.0.3, scikit-learn 1.3.2 and Matplotlib 3.8.2 for the
tested CPU environment. Keep Python assertions enabled. The ablation step
refits regressors on synthetic records. The other steps use saved models and
traces. To redraw figures from existing summaries alone, run the two figures
commands below.

| Paper result | Input under the bundle root | Generated output |
| --- | --- | --- |
| Fig. 3 and GPU kernel analysis | `kernel-profile/rtx4090/fbsde/` and measured FBSDE sweeps | `kernel-profile/fig3.csv`, `figures/fig3_*.pdf` |
| Fig. 6 and Fig. 7(a) | `unroll-search/`, `models/`, `synthetic/` | `analysis/cases.csv`, six GPU/framework panels, legend and regret CDF |
| Table IV | `diffrax/<gpu>/results/`, application sweeps and JAX selections | `diffrax/<gpu>/summary.json` and three geometric means per GPU on stdout |
| Fig. 7(b) | `budgets/rtx4090/`, 1,000-iteration sweeps and frozen predictions | `budgets/rtx4090/{measured,budgets,means}.csv`, `figures/budgets.pdf` |
| Feature and target ablations | Six synthetic batches and the 42 application sweeps | `analysis/summary.csv` with `group=all` |
| Table V | `online-overhead/raw/` and model manifests | `online-overhead/{cases,summary}.csv` |

### Run individual stages

```bash
python -m experiments.search.summarize_unroll_results results/unroll-search
python -m experiments.evaluation.evaluate results/synthetic/v100 results/models/v100/jax-model --search-root results/unroll-search
python -m experiments.evaluation.validate_holdout results/synthetic/v100 results/models/v100/jax-model
python -m experiments.evaluation.compare_diffrax v100 --root results
python -m experiments.profiling.summarize_fbsde --root results
python -m experiments.evaluation.budget --root results
python -m experiments.evaluation.ablation --root results
python -m experiments.evaluation.summarize_overhead --root results
python -m experiments.figures.motivation --root results
python -m experiments.figures.performance --root results
```

Each platform has a `synthetic/<gpu>/` directory with per-framework fit records,
plans, graph features, holdouts and stability runs. Keep the fit plan and
timing records together because the training manifest references relative paths.
`models/<gpu>/` holds the forward traces and the `jax-model/` and `torch-model/`
directories. Each directory contains the fitted regressors, manifest and reports.
For transfer evaluation, supply both `--transfer-from results/models/a800/jax-model`
and `--transfer-graphs results/synthetic/a800` to the V100 example above.

## Collect new measurements

Use fresh output directories. Keep separate batches for different GPU types
and training budgets. The standalone application guides cover GPU environments,
verification and benchmark flags for [NODE](../neural-ode/README.md),
[NCDE](../neural-cde/README.md), [LODE](../latent-ode/README.md)
and [FBSDE](../high-dim-pde/README.md). The [configs](configs/) describe the
workloads used for tracing. Record the actual runner sources and settings
with each sweep.

### Application search

For example, on a V100 with JAX configured and a single GPU visible, run one
NODE Euler sweep and import it into a fresh bundle.

```bash
bash neural-ode/jax_run.sh search staging/node-euler euler
python -m experiments.search.import_unroll_results staging/node-euler \
  --root new-results/unroll-search --gpu v100 --run-id node-euler-01 \
  --factors 1 2 4 5 8 10 16 20 199 --repeats 3 \
  --sources neural-ode/jax_run.sh neural-ode/jax_neural_ode.py
```

The importer checks each sample and refuses to replace a populated sweep.
Each sweep lives at `unroll-search/<gpu>/<framework>/<workload>/<solver>/`.
Keep `manifest.json`, `results/k<factor>-r<repeat>.json` and the matching source
files together. The bundled sweeps include source snapshots under `sources/`.
Evaluation falls back to repository files when no snapshot is present and
checks their hashes. Diffrax uses the three JAX application directories
under `diffrax/<gpu>/sources/` or a supplied `--sources` directory.

The paper uses 7 workload/solver pairs on 3 GPUs and 2 frameworks. Full unrolling
adds the integration length N to the measured grid. LODE has 8 factors because
N=19 excludes k=20. Other sweeps have 9. The 366 configurations contain 1,100
runs. V100 PyTorch NCDE Ralston k=2 uses five replacement runs recorded in
`factor_overrides`. All other configurations use three runs each.

For the synthetic grid, follow the [collection guide](../synthetic/README.md)
and [model training guide](../cost_model/README.md). Each model pair trains on
48 workloads at 8 factors. Holdouts, stability repeats and application timings
are separate from these 384 samples. In the ablation CSV, `full` denotes the
17-feature selector, `static` denotes full unrolling and `oracle` denotes the
fastest measured candidate. The paper reports geometric mean speedup and
arithmetic mean regret.

### Training budgets and online overhead

With the relevant GPU environment active, set CUDA_VISIBLE_DEVICES to one
available RTX 4090 and run each framework in its own environment on Linux.

```bash
bash experiments/evaluation/run_budget.sh jax new-results
bash experiments/evaluation/run_budget.sh torch new-results
```

The runner measures three repeats of all nine factors at 100 iterations for
NODE Euler, NODE Ralston and FBSDE Euler–Maruyama. For the published grid,
`budgets/rtx4090/provenance.csv` identifies the 108 additional measurements
(k=5,8,10,16,20,N) and 54 replacement measurements (k=1,2,4). The earlier
small-factor trials are excluded. The 1,000-iteration comparison reuses 162
main-search records. Each of the four bars averages six regrets. The selection
budget weights the first iteration once and all remaining iterations at the
predicted steady-state cost.

For Table V, run each invocation in a fresh CPU process in the matching
framework environment on the target host. For example, collect one of the six
files with the following commands. Use a fresh destination.

```bash
mkdir -p new-results/online-overhead/raw
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORM_NAME=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for task in 0 1 2 3 4 5 6; do
  for repeat in {1..10}; do
    python -m experiments.evaluation.online_overhead v100 jax "$task" "$repeat" --base results/models/v100
  done
done > new-results/online-overhead/raw/v100-jax.jsonl
```

The summarizer checks the 420 selections against the corresponding manifests.
It takes the median of ten runs per task, then the median across seven tasks.
Model loading is measured separately and excluded from selection time.
