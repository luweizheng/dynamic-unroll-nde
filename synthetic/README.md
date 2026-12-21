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
These steps require Python and NumPy and can run without a GPU.

```bash
python -m unittest discover -s tests
mkdir -p results
python -m synthetic.design --output results/plan.json
```

The command writes the sampling plan to `results/plan.json`.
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

## Preview measurement tasks

```bash
python -m synthetic.collect jax results/plan.json results/jax-fit --dry-run
python -m synthetic.collect torch results/plan.json results/torch-fit --dry-run
python -m synthetic.collect torch synthetic/configs/verify.json results/torch-check --dry-run
```

A dry run prints one command per task without launching workers or creating the output directory.
Expect 384 commands for each full plan and seven for verification.
During measurement, the collector launches each task in a fresh process with isolated compiler caches so earlier tasks do not warm up later measurements.

## Numerical verification

For measurements, expose one NVIDIA GPU and set `JAX_PYTHON` and `TORCH_PYTHON` to Python interpreters in the respective GPU environments.
Both need NumPy.
The JAX worker uses Optax.
The PyTorch worker requires `torch.compile` and `torch._higher_order_ops.scan`.
The recorded training batches used JAX 0.3.17 and PyTorch 2.14.1+cu126 or 2.15.0+cu132.
The root requirements file alone does not provide both environments.

```bash
"$JAX_PYTHON" -m synthetic.collect jax synthetic/configs/verify.json results/jax-check --verify
"$TORCH_PYTHON" -m synthetic.collect torch synthetic/configs/verify.json results/torch-check --verify
python -m synthetic.audit results --verify-only
```

The worker compares a compiled update with a reference loop.
The audit compares losses, states, gradients, updated parameters and any per-step outputs across frameworks.
It also checks directional derivatives against finite differences.

## Performance measurement

Run both batches on the same GPU.
Complete numerical verification first because the full audit reads both the verification and timing directories.
Use the full plan generated above for both runs.

```bash
"$JAX_PYTHON" -m synthetic.collect jax results/plan.json results/jax-fit
"$TORCH_PYTHON" -m synthetic.collect torch results/plan.json results/torch-fit
python -m synthetic.audit results > results/report.json
```

### Resume and sharding

Use fresh output directories.
To continue an interrupted run, add `--resume` with the original plan.
To partition work, use `--num-shards N --shard-index I` with indices from 0 to N−1.
Initialize the output directory with the first shard and use `--resume` for subsequent shards.

### Holdout measurements

Run the independent holdout plan directly to collect 24 measurements per framework.

```bash
"$JAX_PYTHON" -m synthetic.collect jax synthetic/configs/holdout.json results/jax-holdout
"$TORCH_PYTHON" -m synthetic.collect torch synthetic/configs/holdout.json results/torch-holdout
```

Keep these records separate for generalization tests.
The training audit excludes both holdout directories.

## Output format

```text
results/
├── plan.json
├── jax-check/
├── torch-check/
├── jax-fit/
│   ├── plan.json
│   ├── p1-ode-k1-r1.json
│   ├── p1-ode-k1-r1.log
│   └── ...
├── torch-fit/
└── report.json
```

Each batch contains a copy of its plan, a JSON record and log per task, and NPZ arrays for verification tasks.
The filename `p1-ode-k1-r1` identifies the first workload, its pattern, unroll factor 1 and repetition 1.
The full audit checks source hashes, device consistency and timing totals before writing paired samples to standard output.
The command above redirects this report to `results/report.json`.
For historical batches, the audit accepts a complete pair of `jax-pilot/` and `torch-pilot/` directories only when neither fit directory exists.

| Timing record field | Meaning |
| --- | --- |
| `first_iteration_seconds` | First iteration, including compilation and execution |
| `steady_iteration_seconds` | Mean execution time over the remaining iterations |
| `total_seconds` | Total measured training time |
| `source_sha256` | Hashes of the benchmark and dynamics source files |
| `features` | Static workload descriptors for this unroll factor |
