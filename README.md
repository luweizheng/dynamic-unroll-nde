# GADUS

**GPU-based Automatically Dynamic Unrolling Neural Differential Equation Solver**

GADUS chooses how many consecutive integration steps to unroll when training neural differential equations (NDEs) on GPUs.
It supports **JAX** and **PyTorch** and adapts the choice to the workload, GPU, framework, and number of training iterations.

[Download pretrained models and measurements](#download-models-and-measurements) · [Release notes](https://github.com/luweizheng/dynamic-unroll-nde/releases/tag/v0.1.0)

## Overview

Each integration step depends on the state produced by the previous step.
Unrolling several steps together lets the compiler fuse operations across steps and reduce GPU kernel launches.
Larger blocks can also take longer to compile.
Whether the faster execution pays off depends on how many times the compiled block runs.

<p align="center">
  <img src="docs/figures/overview.svg" width="650" alt="GADUS uses the step function, integration grid, training budget, GPU, and framework to select the block size for the solver.">
</p>

*The autotuner chooses the block size before training. The solver keeps the numerical method and integration grid unchanged.*

## How it works

### Dynamic unrolling

For a solve with $N$ integration steps, the inner loop unrolls $k$ consecutive steps into a block.
The outer loop reuses the compiled block. A shorter final block handles any remaining steps.
Setting $k=1$ gives the baseline without unrolling, while $k=N$ fully unrolls the solve.

The pseudocode below follows Algorithm 1 in the paper. Each call to `step` returns the next state and an optional output.

```text
DynamicUnroll(step, state, inputs, k)
    N ← length(inputs)
    B ← ⌊N/k⌋, r ← N mod k
    outputs ← []
    for b ← 0 to B − 1 do                 // Reuse the compiled block
        unroll k steps starting at b × k
    if r > 0 then
        unroll r steps starting at B × k
    return state, outputs

unroll L steps starting at i
    for j ← i to i + L − 1 do             // Statically unrolled
        state, output ← step(state, inputs[j])
        append output to outputs if requested
```

For example, with $N=10$ and $k=4$, the solver runs the four-step block twice and then executes the final two steps.

### Learning to choose a block size

<p align="center">
  <img src="docs/figures/autotuner.svg" width="720" alt="Offline training and online selection share workload, step, loop, and block features. Two cost models score each candidate unroll factor.">
</p>

*Offline training and online selection use the same 17 features.*

**Offline training.** The [synthetic workload generator](synthetic/README.md) covers six computational patterns with 48 workloads.
For each GPU and framework, we measure candidate factors and train two XGBoost regressors.
One predicts the first iteration time, including compilation. The other predicts steady-state time per integration step.

**Online selection.** The [autotuner](cost_model/README.md) traces one forward step of a user-defined workload.
For each eligible factor $k$, it estimates the compilation time $\widehat{T}_c(k)$ and the mean steady-state time per training iteration $\widehat{T}_r(k)$.
For a budget of $M$ training iterations, GADUS selects the factor with the lowest predicted total training time.

$$
\hat{k} = \arg\min_{k \in \mathcal{K}_0,\, k \leq N}
\left[\widehat{T}_c(k) + M\widehat{T}_r(k)\right].
$$

Here $\mathcal{K}_0$ is the set of candidate factors stored with the trained models.
The [implementation](cost_model/README.md#performance-modeling) uses the first iteration time as a proxy for compilation time.
Since that measurement includes execution, it adds steady-state time for only the remaining $M-1$ iterations.
Changing the training budget reuses the same two regressors.

## Getting started

### Environment

Choose one command from the repository root. For GPU training, first install a CUDA-compatible build of your chosen framework in a separate environment.
Both GPU requirements files include the [shared dependencies](requirements.txt).

| Task | Install command | Framework requirements |
| --- | --- | --- |
| CPU evaluation and plotting | `python -m pip install -r requirements.txt` | No GPU framework required |
| JAX training and tuning | `python -m pip install -r requirements-jax.txt` | JAX `>=0.3.17` and a matching GPU build of jaxlib |
| PyTorch training and tuning | `python -m pip install -r requirements-torch.txt` | PyTorch `>=2.14.1` with TorchInductor and `torch._higher_order_ops.scan` |

These lower bounds allow newer releases. For the versions used in the experiments, see the [GPU environments](synthetic/README.md#numerical-verification) and [CPU evaluation setup](experiments/README.md#rebuild-the-paper-results-on-cpu).

### Run a Neural ODE

From the repository root, choose one of the following commands.
Both train a Neural ODE for 1,000 iterations with Euler integration and four steps per block.

**JAX**

```bash
python neural-ode/jax_neural_ode.py \
    --solver euler --unroll 4 --num-iters 1000 \
    --output results/jax-euler-k4.json
```

**PyTorch**

```bash
python neural-ode/torch_neural_ode.py \
    --solver euler --unroll 4 --num-iters 1000 \
    --output results/torch-euler-k4.json
```

To measure the baseline, repeat the command with `--unroll 1` and change the output filename to end in `k1.json`.
Compare `total_seconds` across runs to include the cost of compilation.
The [Neural ODE guide](neural-ode/README.md) covers numerical verification and profiling.

### Automatic unroll factor selection

The autotuner uses two XGBoost cost models trained for a specific GPU and framework.
[Download the pretrained models](#download-models-and-measurements) or [train your own](cost_model/README.md#training-and-cross-validation).

The JAX example for the A800 reads three files from the same training run in `results/models/a800/jax-model/`.

| File | Contents |
| --- | --- |
| `forward-first.json` | XGBoost model for the first training iteration, including compilation |
| `forward-steady.json` | XGBoost model for steady-state time per integration step |
| `manifest.json` | Model metadata, including the framework, candidate unroll factors, and feature order |

```python
import jax.numpy as jnp
from cost_model.online import Autotuner

tuner = Autotuner(framework="jax", model_dir="results/models/a800/jax-model")
weights = jnp.eye(4) * 0.1

def step(state, dt):
    updated = state + dt * (state @ weights)
    return updated, updated

k = tuner.select(
    step=step,
    initial_state=jnp.ones((32, 4)),
    step_input=jnp.array(0.01),
    batch_size=32,
    num_steps=100,
    training_iteration_budget=1000,
)
print(f"Selected unroll factor: {k}")
```

Use the returned factor for the integration loop that runs this step.
See the [online selection guide](cost_model/README.md#online-unroll-factor-selection) for the PyTorch example and model inputs.

## Supported workloads

All four workloads include JAX and PyTorch implementations, training scripts, and numerical checks.

| Workload | Application | Numerical methods |
| --- | --- | --- |
| [Neural ODE (NODE)](neural-ode/README.md) | Learn the dynamics of a nonlinear oscillator | Euler, Ralston |
| [Neural CDE (NCDE)](neural-cde/README.md) | Classify spirals by direction of rotation | Euler, Ralston |
| [Latent ODE (LODE)](latent-ode/README.md) | Reconstruct irregularly sampled trajectories | Euler, Ralston |
| [Forward-backward SDE (FBSDE)](high-dim-pde/README.md) | Solve a high-dimensional Black–Scholes–Barenblatt PDE | Euler–Maruyama |

## Experimental results

We evaluated seven workload–solver pairs with two frameworks on three NVIDIA GPUs, for **42 cases**.
Each run includes compilation and 1,000 training iterations.

### Training performance

| Speedup over $k=1$ | Result |
| --- | ---: |
| Geometric mean across all 42 cases | **1.101×** |
| JAX geometric mean | 1.181× |
| PyTorch geometric mean | 1.028× |
| Maximum observed with GADUS (JAX FBSDE on RTX 4090) | **2.37×** |

![Speedups for full unrolling, fixed factors, GADUS, and exhaustive search on V100, A800, and RTX 4090 with JAX and PyTorch](docs/figures/performance.png)

*Figure 6 from the paper. Blue indicates a speedup and beige a slowdown. Full unrolls all steps. Search reports the fastest measured candidate. E, R, and EM denote Euler, Ralston, and Euler–Maruyama.*

### Autotuning accuracy

The selected factors took **1.81%** longer on average than the fastest measured candidates.
In **36 of 42 cases**, GADUS finished within 5% of the best measured time.
Fixed factors of two and four reached that threshold in 23 and 20 cases, respectively.

<p align="center">
  <img src="docs/figures/regret.png" width="560" alt="Cumulative share of cases within each percentage gap from the fastest candidate, comparing GADUS with fixed factors of two and four.">
</p>

*The dashed vertical line marks a 5% gap.*

[Per-case measurements and selections](results/processed/analysis/cases.csv) · [Aggregate results](results/processed/analysis/summary.csv)

## Reproducibility

### Redraw the evaluation figures on CPU

The checkout includes 13 CSV and JSON summaries under [results/processed/](results/processed/).
With Python 3.11 and Matplotlib 3.8.2, run these commands from the repository root.

```bash
python -m experiments.figures.motivation --root results
python -m experiments.figures.performance --root results
```

The commands write the PDF panels and legend for Figures 3, 6, and 7 to `results/figures/`.

### Download models and measurements

The [v0.1.0 release](https://github.com/luweizheng/dynamic-unroll-nde/releases/tag/v0.1.0) includes six sets of XGBoost models for JAX and PyTorch on V100, A800, and RTX 4090, along with the raw measurements, evaluation reports, and figure panels.
The 13 summaries above are already in Git.

Run these commands from the root of a fresh checkout. Extraction can overwrite existing local experiments under `results/`.

```bash
base=https://github.com/luweizheng/dynamic-unroll-nde/releases/download/v0.1.0
curl -fLO "$base/gadus-results-v0.1.0.tar.gz"
curl -fLO "$base/SHA256SUMS"
shasum -a 256 -c SHA256SUMS && tar -xzf gadus-results-v0.1.0.tar.gz
```

### Rebuild the evaluation from measurements

The release archive supplies the raw measurements in `results/raw/` and fitted models in `results/models/`.
With the [CPU evaluation dependencies](experiments/README.md#rebuild-the-paper-results-on-cpu) installed, run

```bash
bash experiments/reproduce.sh results
```

See the [experiment guide](experiments/README.md) to collect new GPU measurements or reproduce individual tables and figures.

## Repository structure

| Directory | Contents |
| --- | --- |
| [neural-ode/](neural-ode/README.md), [neural-cde/](neural-cde/README.md), [latent-ode/](latent-ode/README.md), [high-dim-pde/](high-dim-pde/README.md) | Application solvers, benchmarks, and verification |
| [synthetic/](synthetic/README.md) | Synthetic workloads and performance measurements |
| [cost_model/](cost_model/README.md) | Graph analysis, model training, and online selection |
| [experiments/](experiments/README.md) | Experiment orchestration, evaluation, and plotting |
| [results/processed/](results/processed/) | Selected summaries used to redraw the evaluation figures |
| [tests/](tests/) | Automated tests and fixtures |

## License

This project is distributed under the [MIT License](LICENSE).
