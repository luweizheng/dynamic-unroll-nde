# Cost models for unroll factor selection

GADUS predicts the training time of each eligible unroll factor and returns the factor with the lowest predicted time.
If you already have a trained model pair, start with [online selection](#online-unroll-factor-selection).
To train models, first [collect synthetic measurements](../synthetic/README.md) in a separate results directory for each GPU.

## Workflow

```mermaid
flowchart TD
    A[Synthetic steps] --> G[Trace one batched step]
    U[User-defined step] --> G
    G --> F[Build one feature row per factor]
    F --> T[Train two regressors offline]
    D[Synthetic timing records] --> T
    T --> M[Saved model pair]
    M --> P[Predict candidate times online]
    F --> P
    B[Training iteration budget] --> P
    P --> K[Recommended unroll factor]
```

Offline training and online autotuning share the same graph analysis in [graph_features.py](graph_features.py) and feature construction in [fit.py](fit.py).
This ensures that synthetic workloads and unseen user-defined workloads are represented by the same set of features.
Only synthetic measurements provide training labels.
The application sweeps are used separately to evaluate factor selection.

## Graph feature extraction

GADUS traces one batched integration step to describe its computation independently of the unroll factor.

**JAX** uses `jax.make_jaxpr()` to trace the solver and extract the JAXPR of the scan body.
For a user-defined step, GADUS constructs a one-iteration scan to preserve the offline solver's carry and output conventions.

**PyTorch** uses `make_fx()` to trace the step directly as an FX graph.
The tracing wrapper flattens the updated state first and then any per-step outputs so their element counts can be computed separately.

Both backends pass operator names, dependencies, output sizes and multiply-accumulate counts to `describe()`.
The default offline command also traces the backward computation with `jax.grad()` or `torch.func.vjp()` for the ablation study.
Online autotuning uses only the forward graph.

### Graph file example

The graph file maps synthetic identifiers such as `p1` to the corresponding entries in the sampling plan.
Application entries use keys such as `node/euler`.
This excerpt from the A800 experiment's `jax-graph.json` shows selected fields for the first synthetic workload.

```json
{
  "framework": "jax",
  "rows": {
    "p1": {
      "steps": 159,
      "batch": 32,
      "carry": 128,
      "output": 128,
      "forward": {
        "macs": 147456,
        "output_bytes": 51728,
        "ops": 13,
        "depth": 10,
        "contractions": 3,
        "reductions": 0
      }
    }
  }
}
```

## Feature definitions

Let $N$ denote the number of integration steps and $k$ a candidate unroll factor.
The table groups the 17 forward features as in the paper.

| Group | Feature | Definition |
| --- | --- | --- |
| **Workload** | `batch` | Number of examples in the batch |
|  | `steps` | Integration steps $N$ |
|  | `carry` | Total elements in the batched state passed between steps |
|  | `output` | Elements emitted per batched step, zero for a terminal-only readout |
| **Step** | `forward_macs` | Multiply-accumulate operations in supported matrix products |
|  | `forward_output_bytes` | Sum of all operator output sizes in bytes, including intermediates |
|  | `forward_ops` | Number of traced operations |
|  | `forward_depth` | Longest dependency chain in operations |
|  | `forward_contractions` | Count of recognized matrix contraction operators |
|  | `forward_reductions` | Count of recognized reduction operators |
| **Loop** | `factor` | Candidate $k$ |
|  | `blocks` | Complete blocks $\lfloor N/k \rfloor$ |
|  | `remainder` | Tail length $r=N\bmod k$ |
|  | `body_steps` | Steps in one full block plus the tail, $k+r$ |
| **Block** | `forward_block_macs` | Step multiply-accumulate count times $k$ |
|  | `forward_block_output_bytes` | Step output volume times $k$ |
|  | `forward_block_ops` | Step operation count times $k$ |

For the example above, $N=159$ and $k=4$ give 39 full blocks, a remainder of 3 and `body_steps=7`.
The estimated block contains $4\times147456=589824$ multiply-accumulate operations.
Block statistics describe the computation exposed by unrolling before compiler optimizations.

| Feature set | Columns | Use |
| --- | ---: | --- |
| `loop` | 8 | Workload and Loop features |
| `forward` | 17 | Default online model using all four groups |
| `both` | 26 | Adds the nine corresponding backward graph features for comparison |

## Performance modeling

Let $F$ be the measured first iteration time, including compilation, and $S$ the mean time of subsequent iterations in seconds.
The two XGBoost regressors learn logarithmic targets for each candidate.

$$
y_f=\log F, \qquad y_s=\log(S/N)
$$

The steady-state model learns time per integration step.
For a training iteration budget $B$, the tuner restores seconds per iteration and selects the fastest predicted candidate.

$$
\hat{T}(k,B)=\exp(\hat{y}_f(k))+(B-1)N\exp(\hat{y}_s(k))
$$

$$
\hat{k}=\arg\min_{k\in C}\hat{T}(k,B)
$$

The candidate set $C$ contains the factors in the model manifest that do not exceed $N$.
Changing $B$ reuses both regressors.

For example, the forward models for PyTorch NODE with Euler on the RTX 4090 gave the following **predicted** totals in seconds.
The table shows three of the eight candidates.

| Training iterations | $k=1$ | $k=2$ | $k=4$ | Selected across all candidates |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 21.745 | 22.715 | 24.438 | 1 |
| 1,000 | 82.143 | 77.988 | 71.904 | 4 |

At 1,000 iterations, the lower steady-state time for $k=4$ outweighs its higher first-iteration cost.

## Training and cross-validation

Run the commands from the repository root with the dependencies for the chosen framework and its four application solvers.
The original models used XGBoost 2.0.3 with the scikit-learn interface.
For PyTorch, replace `jax` with `torch` in the training commands and file names.

```bash
python -m cost_model.graph_features jax . results/raw/synthetic/a800/jax-fit/plan.json results/raw/synthetic/a800/jax-graph.json
python -m cost_model.fit results/raw/synthetic/a800 jax results/models/a800/jax-model
```

Graph extraction traces the synthetic workloads and the four applications using [their configurations](../experiments/configs/).
Training reads the individual timing records in `jax-fit/` and uses only synthetic workloads for fitting.
Use a new model directory for each run.
Each feature set (`forward`, `both`, `loop`) produces two regressors for first-iteration and steady-state costs.
The model manifest records the training data hashes, cross-validation results and predictions for the applications.

The default training batch contains 48 synthetic workloads measured at eight factors each.
The loader checks source hashes, measurement environments and factor coverage before averaging repetitions.
Each of the 48 cross-validation folds holds out all factors for one workload.
After validation, the trainer refits each pair on all 384 workload–factor combinations.
The default scoring budget is 1,000 training iterations, independent of the 65 iterations used to collect each timing record.

## Model files

```text
results/
├── raw/synthetic/a800/
│   ├── jax-fit/
│   └── jax-graph.json
└── models/a800/jax-model/
    ├── manifest.json
    ├── forward-first.json
    ├── forward-steady.json
    ├── both-first.json
    ├── both-steady.json
    ├── loop-first.json
    └── loop-steady.json
```

This excerpt shows the training settings in the A800 JAX model's `manifest.json`.

```json
{
  "framework": "jax",
  "environment": ["NVIDIA A800-SXM4-80GB", "0.3.17", 0.001, 65],
  "budget": 1000,
  "groups": 48,
  "batches": ["fit"],
  "factors": [1, 2, 4, 5, 8, 10, 16, 20],
  "xgboost": "2.0.3",
  "targets": ["log(first_seconds)", "log(steady_seconds / steps)"]
}
```

The environment lists the GPU, framework version, learning rate and measured iteration count in that order.
The full manifest also stores each feature set's ordered column names, validation folds and application predictions under `variants`.

## Online unroll factor selection

Pass the output directory from [training](#training-and-cross-validation) to `Autotuner` as `model_dir`, for example `results/models/a800/jax-model`.
Training saves the two fitted XGBoost regressors as JSON files and their metadata in `manifest.json`.
Choose a model trained for your GPU and framework. If you already have a trained model, copy these three files together from the same run.

| File | How the tuner uses it |
| --- | --- |
| `manifest.json` | Checks the framework, reads the candidate unroll factors and verifies the feature column order. |
| `forward-first.json` | Predicts the log time of the first training iteration, including compilation. |
| `forward-steady.json` | Predicts the log time per integration step in subsequent training iterations. |

`forward` refers to the graph used to build the features. Both models predict costs for training, including the backward pass.
For a budget of 100 iterations, the tuner counts the first iteration once and adds 99 steady-state iterations for each candidate.
It returns the factor with the lowest predicted total time.

Create the tuner once and reuse it across calls. Online selection requires XGBoost, scikit-learn and the chosen framework.
The `both-*` and `loop-*` models are for comparison. You can leave them, the archived graphs and the timing records out of an online deployment.

### JAX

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
```

### PyTorch

```python
import torch
from cost_model.online import Autotuner

tuner = Autotuner(framework="torch", model_dir="results/models/a800/torch-model")
weights = torch.eye(4) * 0.1

def step(state, dt):
    updated = state + dt * (state @ weights)
    return updated, None

k = tuner.select(
    step=step,
    initial_state=torch.ones((32, 4)),
    step_input=torch.tensor(0.01),
    batch_size=32,
    num_steps=100,
    training_iteration_budget=1000,
)
```

### Step inputs and outputs

Pass one representative batched state and one step's input, such as a time increment or a tuple of control values.
The step must return the next state with the same structure and shapes, plus either a per-step output or `None`.
Use a pure step that the framework can trace and that contains a supported matrix product.
The batch size describes the supplied state, and the step count describes the full integration loop.
The tuner considers trained factors up to the step count and returns the integer minimizing predicted total training time.
Apply the returned factor in your solver, for example as `unroll=k` in `jax.lax.scan`.

## Prediction replay

```bash
python -m cost_model.replay results/raw/synthetic/a800 results/models/a800/jax-model --budget 100
```

Replay verifies the saved predictions at the original training iteration budget before scoring candidates at the requested budget.

Replay prints predictions as JSON for every saved feature set and application.

## Evaluation

```bash
python -m experiments.evaluation.evaluate results/raw/synthetic/a800 results/models/a800/jax-model
```

Evaluation additionally requires measured application sweeps under `results/raw/unroll-search/<gpu>/<framework>/<workload>/<solver>/`. Use `--search-root` to specify another sweep directory.
Each sweep needs its manifest and raw timing records.
Historical runs can pin the matching source files in the `sources/` directory of each sweep.
See the [experiment guide](../experiments/README.md) for the paper bundle layout and commands.
For the example above, evaluation writes `results/processed/evaluation/a800/jax/evaluation.json`.
Use `--transfer-from` with a model directory from another GPU to write `transfer.json` instead.

For each of the seven workload and solver pairs, let $T(k)$ denote the measured mean total training time and $\hat{k}$ the selected factor.

| Metric | Definition |
| --- | --- |
| `speedup` | $T(1) / T(\hat{k})$ |
| `regret` | $T(\hat{k}) / \min_{k \in M} T(k) - 1$, where $M$ contains all measured factors |
| `supported_regret` | $T(\hat{k}) / \min_{k \in C} T(k) - 1$, where $C$ contains the model's eligible candidates |
| `macro_mape` | Mean of the seven task-level mean absolute percentage errors, separately for first, steady and total time |

The report expresses regrets and prediction errors as fractions, so 0.05 means 5%.

## Online autotuning overhead

```bash
python -m cost_model.graph_features jax . results/raw/synthetic/a800/jax-fit/plan.json results/raw/synthetic/a800/jax-forward.json --forward-only
python -m experiments.evaluation.online_overhead a800 jax 0 1 --base results/models/a800 --budget 1000
```

The positional arguments specify the GPU label, framework, zero-based application index in the manifest and repetition number.
The benchmark checks the extracted features against the saved forward trace and verifies the selected factor at the original budget.
It reports model loading time separately from online selection time.

Framework versions can change the traced operators and therefore the model inputs.
Use the framework version recorded in the model manifest when reproducing an experiment.
If the benchmark reports a feature mismatch, compare the traced operators with the saved forward graph before interpreting the selected factor.

| Report field | Timed work |
| --- | --- |
| `load_ms` | Load both regressors, reported separately |
| `graph_ms` | Trace the configured forward step |
| `feature_ms` | Analyze the trace and construct candidate rows |
| `prediction_ms` | Predict times and select the factor |
| `total_ms` | Sum of graph, feature and prediction times |

Workload construction and historical checks are outside the measured selection interval.
