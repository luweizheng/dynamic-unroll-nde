# NODE: aligned Euler and third-order Ralston

The GADUS and Diffrax branches share the observation grid, initialization, data, optimizer and training budget.
`--solver euler` uses Euler in both branches; `--solver ralston` uses three-stage Ralston in GADUS and Diffrax Bosh3.
Bosh3 shares the third-order main update, but has additional error-estimation/FSAL and adjoint machinery.

```bash
# Run inside neural-ode; choose an available GPU or use an allocated Slurm GPU.
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORM_NAME=gpu
python neural_ode.py --solver euler --unroll 1 --output results/euler-B.json
python neural_ode.py --solver euler --diffrax-solver --output results/euler-A.json
python neural_ode.py --solver ralston --unroll 2 --output results/ralston-C.json
# Three independent processes per A/B/C; C is fixed k=2, NOT autotuned:
bash run.sh ralston results/ralston
```

Default configuration: FP32, MLP width64/depth2/Softplus, 2D state, dataset256/batch32/seed5678, 200 observation points on [0,10], 199 updates, AdaBelief lr0.003, 1000 training updates.
`--length` is a floating-point fraction of observations, default1.
`batch_size` must be smaller than `dataset_size`.
`--unroll` is a positive integer passed to scan.
Both branches return the initial state and all corresponding observation states.
Diffrax uses StepTo(ts), SaveAt(ts), RecursiveCheckpointAdjoint, max_steps=N-1.

Data generation (Tsit5) and precomputed batches are outside timing.
The first training step includes compilation AND execution.
Subsequent N-1 steps are measured directly, with all returned arrays synchronized at timing boundaries.
There is no extrapolation or progress output inside this timed loop.
`--print-time-use` and `--print-every` remain accepted for command compatibility; JSON results are always printed, and progress logging is intentionally disabled.
Large iteration budgets need memory for precomputed batches and loss scalars.

`verify_node.py` checks numerical consistency between GADUS and Diffrax, compares unroll factors, and tests time-grid alignment.
It also compares training updates against archived implementations, so it currently requires paths to the Euler and Ralston reference source files.
It is a GPU correctness check, not a performance benchmark.

V100 FP32 checks at the default model/data sizes (200 observations, 199 integration updates) passed the numerical tolerances atol=1e-5 and rtol=1e-4.
Comparing Diffrax with GADUS k=1, maximum absolute trajectory differences were 7.45e-9 for Euler and 5.72e-6 for the third-order method; loss differences were 0 and 1.91e-6, respectively.
Gradient relative L2 differences were 2.15e-7 and 1.92e-7, and the maximum parameter difference after one optimizer update was 7.45e-9 for both methods.
Comparing GADUS k=1 with k=2, maximum trajectory differences were 2.86e-6 for Euler and 0 for the third-order method; both passed the same tolerances.
Separate three-update regressions matched the archived implementations; these checks do not establish identical parameters across solvers over 1000 training updates.
