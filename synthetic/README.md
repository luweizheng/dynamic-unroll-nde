# Synthetic NDE workloads

Generate matched JAX and PyTorch training workloads to measure how the unroll factor affects compile and steady-state training time.
Run all commands from the repository root.

## Computational patterns

Each integration step reads a state and an input, then returns the next state and an optional output.
The same network weights are reused across steps.

| Pattern | State update | Computational characteristics |
| --- | --- | --- |
| `ode` | $y_{i+1}=y_i+f_\theta(y_i)\Delta t_i$ | Euler (shown) or third-order Ralston, with one or three field evaluations per step |
| `controlled` | $y_{i+1}=y_i+f_\theta(y_i)\Delta U_i$ | Matrix-vector product with a control increment, with path or terminal readout |
| `additive` | $y_{i+1}=y_i+\mu_\theta(y_i)\Delta t_i+a\Delta W_i$ | State-independent noise |
| `diagonal` | $y_{i+1}=y_i+\mu_\theta(y_i)\Delta t_i+a\sigma_\theta(y_i)\odot\Delta W_i$ | Element-wise scaling by a learned diffusion vector |
| `dense` | $y_{i+1}=y_i+\mu_\theta(y_i)\Delta t_i+a\sigma_\theta(y_i)\Delta W_i$ | Matrix-vector product with a learned diffusion matrix |
| `coupled` | $X_{i+1}=X_i+bX_i\odot\Delta W_i$ | Joint updates of the forward state, solution value and spatial gradient |

Here $\Delta t_i$ is the step size, $\Delta W_i$ is a Brownian increment, and $\Delta U_i$ is an increment of a synthetic sinusoidal control path.
The operator $\odot$ denotes element-wise multiplication.
Multilayer perceptrons (MLPs) parameterize the field $f_\theta$, drift $\mu_\theta$ and diffusion $\sigma_\theta$.
The noise scale is $a=0.2/\sqrt{d_{\mathrm{in}}}$, where $d_{\mathrm{in}}$ is the number of Brownian noise channels (`Problem.input_dim`).
This equals the state dimension for `additive` and `diagonal` and the configured `channels` for `dense`.

### Coupled SDE

The `coupled` pattern models the spatial gradient computations in FBSDE training.
After advancing the forward state with $b=0.4$, the solver evaluates the scalar network $u_\theta$ and its gradient at the new state.

$$
Y_{i+1}=u_\theta(X_{i+1}), \qquad Z_{i+1}=\nabla_x u_\theta(X_{i+1}).
$$

Each step carries $(X_{i+1},Y_{i+1},Z_{i+1})$ forward and emits a residual used in the training loss.

See [dynamics.py](dynamics.py) for initialization, updates and objectives.

## Workload templates

The six computational patterns yield eight templates for comparing workloads at the same scale.
The two ODE templates vary the solver, and the two controlled templates vary which states the loss uses.
Each of the four SDE patterns contributes one template.

| Pattern | Solver or readout | Templates |
| --- | --- | ---: |
| `ode` | Euler or third-order Ralston | 2 |
| `controlled` | Full trajectory or final state | 2 |
| `additive` | Euler–Maruyama | 1 |
| `diagonal` | Euler–Maruyama | 1 |
| `dense` | Euler–Maruyama | 1 |
| `coupled` | Per-step residuals and final state | 1 |
| **Total** | | **8** |

## Configuration files

[design.py](design.py) combines two workload definitions into a training plan.
[collect.py](collect.py) accepts that generated plan or either of the two standalone plans for holdout and verification.

| File | Workloads | Contents | Used by |
| --- | ---: | --- | --- |
| [shared.json](configs/shared.json) | 32 | Eight computational templates and four shared size profiles | `design.py` |
| [pattern_specific.json](configs/pattern_specific.json) | 16 | Explicit workload configurations that extend coverage of sizes, integration lengths and readouts | `design.py` |
| [holdout.json](configs/holdout.json) | 4 | Independent timing plan for evaluating cost model generalization | `collect.py` |
| [verify.json](configs/verify.json) | 7 | Numerical checks across implementations | `collect.py` |

### Configuration example

This entry from the `problems` array in `pattern_specific.json` defines a four-dimensional ODE with 159 Ralston steps.
The adjacent Euler entry uses the same dimensions, batch size and integration grid.
Together they count as two workloads.

```json
{
  "pattern": "ode",
  "dim": 4,
  "batch": 32,
  "steps": 159,
  "width": 64,
  "solver": "ralston"
}
```

### Configuration parameters

Omitted fields use the defaults in [Problem](dynamics.py).

| Field | Meaning | Default |
| --- | --- | --- |
| `pattern` | Computational pattern | Required |
| `dim` | State dimension | 8 |
| `width` | MLP hidden-layer width | 32 |
| `depth` | Number of hidden layers | 2 |
| `batch` | Batch size | 16 |
| `steps` | Number of integration steps | 19 |
| `channels` | Control channels for `controlled` or noise channels for `dense` | 3 |
| `solver` | Integration method (`ralston` is available only for `ode`) | `euler` |
| `readout` | Full trajectory (`path`) or final state (`terminal`), with `path` required for `coupled` | `path` |
| `seed` | Random seed for the workload | 5678 |

## Workload configurations

[design.py](design.py) combines 32 workloads at shared sizes with 16 pattern-specific workloads to build the training plan.

### Shared size configurations

In `shared.json`, each entry in `templates` specifies the computation and each entry in `profiles` specifies its size.
Applying each of the four size profiles to all eight templates yields $4 \times 8 = 32$ workloads.
Only `controlled` and `dense` use the channels column.

| Profile | Dimension | Width | Depth | Batch size | Steps | Channels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 16 | 1 | 32 | 199 | 2 |
| 2 | 16 | 64 | 2 | 64 | 100 | 4 |
| 3 | 32 | 128 | 4 | 128 | 21 | 8 |
| 4 | 100 | 64 | 3 | 16 | 99 | 4 |

### Pattern-specific configurations

The 16 workloads in `pattern_specific.json` specify their own sizes.
For example, the seven ODE entries cover different solver and size combinations in addition to the eight shared ODE workloads.

| Pattern | Shared | Pattern-specific | Total |
| --- | ---: | ---: | ---: |
| `ode` | 8 | 7 | 15 |
| `controlled` | 8 | 2 | 10 |
| `additive` | 4 | 1 | 5 |
| `diagonal` | 4 | 2 | 6 |
| `dense` | 4 | 2 | 6 |
| `coupled` | 4 | 2 | 6 |
| **Total** | **32** | **16** | **48** |

The generated plan lists the 16 pattern-specific workloads first, followed by the 32 shared workloads in profile order and then template order.
This preserves the workload IDs used in existing measurements.
The collector shuffles the tasks using the plan's `order_seed`.
The full plan tests factors 1, 2, 4, 5, 8, 10, 16 and 20 for all 48 workloads.
Each task runs 65 training iterations, yielding $48 \times 8 = 384$ timing samples per framework on each GPU.

## Workload generation workflow

| Script | Input | Responsibility and output |
| --- | --- | --- |
| [dynamics.py](dynamics.py) | One workload configuration | Defines the step function, initial state, inputs and training objective |
| [design.py](design.py) | `shared.json` and `pattern_specific.json` | Builds the full training plan in `plan.json` |
| [collect.py](collect.py) | A generated plan, `verify.json` or `holdout.json` | Schedules one task per workload, factor and repetition |
| [benchmark.py](benchmark.py) | Arguments supplied by the collector | Runs one task and writes a JSON record plus verification arrays when requested |
| [audit.py](audit.py) | Paired JAX and PyTorch result directories | Checks numerical agreement and validates timing records |

```mermaid
flowchart TD
    A[shared.json] --> B[design.py]
    P[pattern_specific.json] --> B
    B --> C[plan.json]
    C --> D[collect.py]
    V[verify.json] --> D
    H[holdout.json] --> D
    D --> E[benchmark.py]
    F[dynamics.py] --> E
    E --> G[Verification arrays and records]
    E --> I[Training timing records]
    E --> J[Separate holdout records]
    G --> K[audit.py]
    I --> K
    K --> L[report.json]
```

## Generate a sampling plan

Run the tests and generate a single plan for both frameworks from the repository root.
These steps require Python and NumPy and can run without a GPU. The examples use a fresh A800 bundle. Replace `a800` throughout for another platform.

```bash
python -m unittest discover -s tests
mkdir -p results/raw/synthetic/a800 results/processed/synthetic/a800
python -m synthetic.design --output results/raw/synthetic/a800/plan.json
```

The command writes the sampling plan to `results/raw/synthetic/a800/plan.json`.
Use the same file for JAX and PyTorch and select the framework when running `synthetic.collect`.
Choose a new output filename each time because the generator refuses to overwrite existing plans.
Add `--stability` to generate a smaller repeat experiment with four workloads, three factors and two repetitions.

| Field | Full plan | Meaning |
| --- | --- | --- |
| `mode` | `timing` | Measure training time |
| `order_seed` | 5678 | Seed for shuffling tasks |
| `num_iters` | 65 | Training iterations per task |
| `repeats` | 1 | Measurements per workload and factor |
| `factors` | 1, 2, 4, 5, 8, 10, 16, 20 | Candidate unroll factors |
| `problems` | 48 entries | Workloads shared by both frameworks |

### Example plan.json

This excerpt keeps the first two of the 48 workloads and all measurement settings from the generated plan.

```json
{
  "mode": "timing",
  "order_seed": 5678,
  "num_iters": 65,
  "repeats": 1,
  "factors": [1, 2, 4, 5, 8, 10, 16, 20],
  "problems": [
    {"pattern": "ode", "dim": 4, "batch": 32, "steps": 159, "width": 64},
    {"pattern": "ode", "dim": 4, "batch": 32, "steps": 159, "width": 64, "solver": "ralston"}
  ]
}
```

The first workload uses the default Euler solver, and the second uses Ralston with the same dimensions and integration grid.
The collector pairs each workload in `problems` with every candidate unroll factor in `factors` and runs each pair `repeats` times.

- Example plan — 2 workloads × 8 candidate unroll factors × 1 repeat = 16 tasks per framework.
- Full plan — 48 workloads × 8 candidate unroll factors × 1 repeat = 384 tasks per framework.

## Preview measurement tasks

```bash
python -m synthetic.collect jax results/raw/synthetic/a800/plan.json results/raw/synthetic/a800/jax-fit --dry-run
python -m synthetic.collect torch results/raw/synthetic/a800/plan.json results/raw/synthetic/a800/torch-fit --dry-run
python -m synthetic.collect torch synthetic/configs/verify.json results/raw/synthetic/a800/torch-check --dry-run
```

A dry run prints one command per task without launching workers or creating the output directory.
Expect 384 commands for each full plan and seven for verification.
During measurement, the collector launches each task in a fresh process with isolated compiler caches so earlier tasks do not warm up later measurements.

## Numerical verification

For measurements, expose one NVIDIA GPU and set `JAX_PYTHON` and `TORCH_PYTHON` to Python interpreters in the respective GPU environments.
Both need NumPy.
The JAX worker uses Optax.
The PyTorch worker requires `torch.compile` and `torch._higher_order_ops.scan`.
Use [requirements-jax.txt](../requirements-jax.txt) and [requirements-torch.txt](../requirements-torch.txt) in separate environments.
The recorded training batches used JAX 0.3.17 and PyTorch 2.14.1+cu126 or 2.15.0+cu132.
The JAX application runs used jaxlib 0.3.15, Equinox 0.7.0, Optax 0.1.2, and Diffrax 0.2.1 for the Diffrax baselines.

```bash
"$JAX_PYTHON" -m synthetic.collect jax synthetic/configs/verify.json results/raw/synthetic/a800/jax-check --verify
"$TORCH_PYTHON" -m synthetic.collect torch synthetic/configs/verify.json results/raw/synthetic/a800/torch-check --verify
python -m synthetic.audit results/raw/synthetic/a800 --verify-only
```

The worker compares a compiled update with a reference loop.
The audit compares losses, states, gradients, updated parameters and any per-step outputs across frameworks.
It also checks directional derivatives against finite differences.

## Performance measurement

Run both batches on the same GPU.
Complete numerical verification first because the full audit reads both the verification and timing directories.
Use the full plan generated above for both runs.

```bash
"$JAX_PYTHON" -m synthetic.collect jax results/raw/synthetic/a800/plan.json results/raw/synthetic/a800/jax-fit
"$TORCH_PYTHON" -m synthetic.collect torch results/raw/synthetic/a800/plan.json results/raw/synthetic/a800/torch-fit
python -m synthetic.audit results/raw/synthetic/a800 > results/processed/synthetic/a800/report.json
```

### Resume and sharding

Use fresh output directories.
To continue an interrupted run, add `--resume` with the original plan.
To partition work, use `--num-shards N --shard-index I` with indices from 0 to N−1.
Initialize the output directory with the first shard and use `--resume` for subsequent shards.

### Holdout measurements

Run the independent holdout plan directly to collect 24 measurements per framework.

```bash
"$JAX_PYTHON" -m synthetic.collect jax synthetic/configs/holdout.json results/raw/synthetic/a800/jax-holdout
"$TORCH_PYTHON" -m synthetic.collect torch synthetic/configs/holdout.json results/raw/synthetic/a800/torch-holdout
```

Keep these records separate for generalization tests.
The training audit excludes both holdout directories.

## Output format

### Directory structure

After collection and auditing, the example commands above produce the following files.

```text
results/raw/synthetic/a800/
├── plan.json
├── jax-check/
│   ├── plan.json
│   ├── p1-ode-k3-r1.json
│   ├── p1-ode-k3-r1.log
│   ├── p1-ode-k3-r1.npz
│   └── ...
├── torch-check/
├── jax-fit/
│   ├── plan.json
│   ├── p1-ode-k1-r1.json
│   ├── p1-ode-k1-r1.log
│   └── ...
├── torch-fit/
├── jax-holdout/
└── torch-holdout/

results/processed/synthetic/a800/
└── report.json
```

The top-level `plan.json` is the training plan shared by JAX and PyTorch.
Each batch directory contains a copy of the plan used for that batch.

| Directory | Purpose | Tasks per framework |
| --- | --- | ---: |
| `*-check/` | Numerical verification | 7 |
| `*-fit/` | Cost model training | 48 workloads × 8 unroll factors = 384 |
| `*-holdout/` | Independent generalization tests | 24 |

The holdout directories are optional and excluded from the training audit.

### Measurement files

The collector names each task `p{index}-{pattern}-k{factor}-r{repeat}`.
For example, `p1-ode-k1-r1` identifies the first workload in the plan, the ODE pattern, an unroll factor of 1 and the first repetition.
The collector assigns workload indices in the order of `problems` before shuffling tasks or dividing them into shards.

| Extension | Contents |
| --- | --- |
| `.json` | Workload configuration, execution environment and measurement results |
| `.log` | Standard output and standard error from the benchmark process |
| `.npz` | Arrays for cross-framework numerical comparisons, saved only in verification mode |

### Timing records

The following excerpt shows selected fields from `jax-fit/p1-ode-k1-r1.json` measured on an NVIDIA A800.

```json
{
  "mode": "timing",
  "framework": "jax",
  "device": "NVIDIA A800-SXM4-80GB",
  "problem": {
    "pattern": "ode",
    "dim": 4,
    "width": 64,
    "depth": 2,
    "batch": 32,
    "steps": 159,
    "channels": 3,
    "solver": "euler",
    "readout": "path",
    "seed": 5678
  },
  "unroll": 1,
  "num_iters": 65,
  "first_iteration_seconds": 1.3334655319340527,
  "subsequent_iterations": 64,
  "subsequent_seconds": 1.1432356447912753,
  "steady_iteration_seconds": 0.017863056949863676,
  "total_seconds": 2.476701176725328
}
```

| Field | Meaning |
| --- | --- |
| `framework` | Deep learning framework |
| `device` | GPU model |
| `problem` | Complete workload configuration, including default values |
| `unroll` | Unroll factor |
| `features` | Static workload descriptors for this unroll factor |
| `num_iters` | Total number of training iterations |
| `first_iteration_seconds` | First iteration time, including compilation and execution |
| `subsequent_iterations` | Number of iterations after the first |
| `subsequent_seconds` | Total time for all subsequent iterations |
| `steady_iteration_seconds` | Mean time per subsequent iteration |
| `total_seconds` | Total measured training time |
| `source_sha256` | SHA-256 hashes of `benchmark.py` and `dynamics.py` |

The default plan measures 65 training iterations for each workload and unroll factor.
The benchmark times the first iteration separately to capture compilation overhead and averages the remaining 64 iterations to estimate steady-state execution time.

$$
T_{\mathrm{steady}} = \frac{T_{\mathrm{subsequent}}}{64}
$$

$$
T_{\mathrm{total}} = T_{\mathrm{first}} + T_{\mathrm{subsequent}}
$$

In this example, the first iteration took about 1.333 seconds and subsequent iterations averaged 17.86 milliseconds each.
The two cost models predict $T_{\mathrm{first}}$ and $T_{\mathrm{steady}}$, respectively.

### Audit report

The audit checks numerical consistency across frameworks, validates source hashes and execution environments, and verifies timing totals.
Redirect its standard output to save the report.

```bash
python -m synthetic.audit results/raw/synthetic/a800 > results/processed/synthetic/a800/report.json
```

The full report contains two arrays, shown here with their entries omitted.

```json
{
  "checks": [],
  "samples": []
}
```

| Field | Contents | Entries in the full report |
| --- | --- | ---: |
| `checks` | One numerical comparison per matched JAX and PyTorch verification task | 7 |
| `samples` | One validated timing record per task per framework | 768 |

The full plan produces 48 workloads × 8 unroll factors × 2 frameworks = 768 timing records.
With `--verify-only`, the report contains only `checks`.

The audit adds four fields to each timing record in `samples`.

| Field | Meaning |
| --- | --- |
| `id` | Task filename without the extension, shared by both frameworks |
| `group` | SHA-256 hash of the workload configuration |
| `repeat` | Repetition index, starting at 1 |
| `sha256` | SHA-256 hash of the original timing JSON file |

Use `group` to keep all measurements of a workload in the same training or test split across unroll factors, repetitions and frameworks.
