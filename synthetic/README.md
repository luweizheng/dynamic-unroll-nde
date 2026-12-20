# Synthetic NDE workloads

Generate matched JAX and PyTorch training workloads to measure how the unroll
factor affects first-iteration and steady-state training time. Run all commands
from the repository root. Python and NumPy suffice for planning, offline audits
and unit tests.

## Computational patterns

Each integration step reads a state and an input, then returns the next state
and an optional output. The same network weights are reused across steps.
The six patterns give eight templates because the ODE has two solvers and
the controlled equation has two readouts.

| Pattern | Computation |
| --- | --- |
| `ode` | Deterministic update with Euler or third-order Ralston |
| `additive` | Drift MLP with additive Brownian noise |
| `diagonal` | Separate drift and diffusion MLPs with element-wise noise |
| `dense` | Learned diffusion matrix applied to a vector of Brownian increments |
| `controlled` | Matrix field applied to control increments, with path or terminal readout |
| `coupled` | State, value and spatial gradient carried together, with a residual loss |

See [dynamics.py](dynamics.py) for initialization, updates and objectives.

## Workload configurations

[design.py](design.py) takes eight configurations each from
[transfer.json](configs/transfer.json) and [diversity.json](configs/diversity.json).
It adds four size profiles for each of the eight templates. For the resulting
48 workloads, it measures factors 1, 2, 4, 5, 8, 10, 16 and 20 once each,
giving 384 tasks per framework on each GPU. Each task runs 65 training iterations.

[holdout.json](configs/holdout.json) defines a separate evaluation set of four
workloads, three factors and two repetitions. Keep these measurements out of
training. Use [verify.json](configs/verify.json) for numerical checks.

## Preview a sampling plan

```bash
python -m unittest discover -s tests
mkdir -p results
python -m synthetic.design --framework jax --output results/plan.json
python -m synthetic.collect jax results/plan.json results/jax-pilot --dry-run
python -m synthetic.collect torch synthetic/configs/verify.json results/torch-check --dry-run
```

Both frameworks use the same plan. Choose a new plan filename on each run of
`synthetic.design`. Add `--stability` to generate a smaller repeat experiment.
A dry run prints one command per task without launching workers or creating
the output directory. Expect 384 commands for the full plan and seven for
verification.

## Numerical verification

For measurements, expose one NVIDIA GPU and set `JAX_PYTHON` and `TORCH_PYTHON`
to Python interpreters in the respective GPU environments. Both need NumPy.
The JAX worker uses Optax. The PyTorch worker requires `torch.compile` and
`torch._higher_order_ops.scan`. The recorded training batches used JAX 0.3.17
and PyTorch 2.14.1+cu126 or 2.15.0+cu132. The root requirements file alone
does not provide both environments.

```bash
"$JAX_PYTHON" -m synthetic.collect jax synthetic/configs/verify.json results/jax-check --verify
"$TORCH_PYTHON" -m synthetic.collect torch synthetic/configs/verify.json results/torch-check --verify
python -m synthetic.audit results --verify-only
```

The worker compares a compiled update with a reference loop. The audit
compares saved arrays across frameworks and checks directional derivatives.

## Performance measurement

Run both batches on the same GPU. The audit expects the directory names below.
Use the full plan generated above for both runs.

```bash
"$JAX_PYTHON" -m synthetic.collect jax results/plan.json results/jax-pilot
"$TORCH_PYTHON" -m synthetic.collect torch results/plan.json results/torch-pilot
python -m synthetic.audit results > results/report.json
```

Use fresh output directories. To continue an interrupted run, add `--resume`
with the original plan. To partition work, use `--num-shards N --shard-index I`
with indices from 0 to N−1. Initialize the output directory with the first
shard and use `--resume` for subsequent shards.

## Output format

Each batch contains a copy of its plan, one JSON record and log per task,
and NPZ arrays for verification tasks. The collector launches
[benchmark.py](benchmark.py) as a standalone process for each task.
The first iteration includes compilation and execution. The steady-state time
is the mean over the remaining iterations. The audit checks the plan, device,
source hashes and timing totals before exporting the paired samples.
