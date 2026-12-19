# Neural CDE

Classify clockwise and counterclockwise spirals. The three control channels are time and two coordinates. We use backward-Hermite cubic interpolation, a Softplus/Tanh vector field and a binary classifier on the final hidden state. Training uses binary cross-entropy on logits.

## Quick Start

Run from `neural-cde/` in the corresponding framework environment. `ncde_common.py` handles arguments, timing and JSON output. Set `CUDA_VISIBLE_DEVICES` to one allocated GPU.

### JAX

```bash
# JAX: time 1000 training iterations.
python jax_neural_cde.py --solver ralston --unroll 4 --num-iters 1000 --output results/jax-k4.json

# JAX: verify Euler and Ralston against Diffrax and an independent Python loop.
python jax_verify_ncde.py --scale small --output-dir results/jax-verify
```

### PyTorch

```bash
# PyTorch: time 1000 training iterations.
python torch_neural_cde.py --solver ralston --unroll 4 --num-iters 1000 --output results/torch-k4.json

# PyTorch: verify three training iterations against eager execution.
python torch_verify_ncde.py --solver ralston --unroll 4 --output results/torch-verify.json

# PyTorch: count GPU kernel launches in the fourth training iteration.
python torch_profile_ncde.py --solver ralston --unroll 4 --output results/kernels.json
```

## Scripts & Entry Points

| Task | JAX | PyTorch |
| --- | --- | --- |
| Train and time one model | `jax_neural_cde.py` uses JAX `scan` to integrate the controlled differential equation and compiles the training step with Optax Adam. An optional Diffrax baseline is available. | `torch_neural_cde.py` uses manually unrolled `scan` blocks for CDE integration. Inductor compiles the loss and gradients; native Adam runs eagerly. |
| Check correctness | `jax_verify_ncde.py` compares GADUS with Diffrax and an independent Python loop. | `torch_verify_ncde.py` compares compiled and eager execution over three training iterations. |
| Profile GPU kernels | N/A | `torch_profile_ncde.py` counts kernel launches by name during the fourth training iteration. |
| Run batch experiments | `jax_run.sh` supports `search`, `compare` and `smoke`. | `torch_run.sh` supports `search`, `smoke` and `profile`. |

### Batch modes

Set `CUDA_VISIBLE_DEVICES` to one GPU and use a new output directory for each command. Run each script in its framework environment:

- **`search` (both frameworks):** Benchmark `k=1,2,4,5,8,10,16,20,99` three times each in separate processes (27 runs per solver). Compare `total_seconds` across factors for the same training budget. PyTorch disables Inductor caches during search.
- **`compare` (JAX):** Time only Diffrax in three independent processes per solver (e.g. `euler-diffrax-r1.json`). Compare mean `total_seconds` with the lowest per-factor mean from a matching JAX `search` on the same GPU, solver, seed, model configuration and training budget.
- **`smoke` (both frameworks):** Run small-scale correctness checks at `k=1,2`. JAX checks both Euler and Ralston; PyTorch checks the selected solver.
- **`profile` (PyTorch):** Count GPU kernel launches during the fourth training iteration for each search factor after three warm-up iterations.

```bash
bash jax_run.sh search results/jax-search ralston
bash torch_run.sh search results/torch-search ralston
bash jax_run.sh compare results/jax-compare euler
bash jax_run.sh smoke results/jax-smoke
bash torch_run.sh smoke results/torch-smoke euler
bash torch_run.sh profile results/torch-profile ralston
```

Each search run writes a log and a JSON file, e.g. `search-k4-r1.log` and `search-k4-r1.json`. Set `NCDE_SEED`, `NCDE_LR` or `PYTHON` to override the defaults. `NCDE_NUM_ITERS` sets the training budget for `search` and `compare`.

## Shared training parameters

| Option | Default | Meaning |
| --- | ---: | --- |
| `--solver` | `ralston` | Euler or three-stage Ralston; `--diffrax-solver` on JAX selects Euler or Bosh3 with StepTo. |
| `--num-timesteps` | 100 | N observations, including the initial state; N−1 integration steps. |
| `--unroll` | 1 | Steps per scan block, from 1 to N−1; partial blocks are supported. |
| `--num-iters` | 1000 | Adam iterations, independent of integration steps. |
| `--dataset-size` / `--batch-size` | 256 / 32 | Synthetic trajectories / examples per training batch. |
| `--hidden-size` / `--width-size` / `--depth` | 16 / 128 / 2 | Hidden state, MLP width and hidden layer count. |
| `--add-noise` | off | Add Gaussian noise with standard deviation 0.1. |
| `--lr` / `--seed` | 0.01 / 5678 | Adam learning rate and framework-local seed. |

The original loader rule `end < dataset_size` is preserved in both frameworks: it skips the last full batch when the dataset divides evenly. JAX generates the spirals with a matrix exponential; PyTorch uses the equivalent damped rotation. `--add-noise` perturbs all three channels, not the time grid. JAX uses `ControlTerm.to_ode()` and evaluates the derivative at each stage. PyTorch evaluates the corresponding cubic derivative using per-interval coefficients. The diagnostic trajectory includes the initial state, while classification needs only the final state.

Both frameworks generate FP32 data independently; equal seeds do not imply identical inputs. JSON records the configuration, losses and synchronized `first_iteration_seconds` (compilation plus execution), `subsequent_seconds` and `total_seconds`. Data preparation, verification and serialization are excluded. JAX compiles the Optax update with the model. PyTorch compiles loss and gradients with Inductor, then runs `torch.optim.Adam` outside the graph but inside the timed iteration and kernel profile.

## Verification

Both scripts compare loss, gradients, updated parameters and Adam state over three training iterations (`atol=1e-5`, `rtol=1e-4`). They exit with a nonzero status if any check fails.

### JAX

```bash
python jax_verify_ncde.py --scale small --output-dir results/jax-verify
```

For both Euler and Ralston, the script compares GADUS `k=1` with Diffrax, GADUS `k=2` and a Python loop that evaluates the control derivative explicitly. It checks the hidden trajectory, final state and classification predictions. It also verifies that the final-state-only solve matches the last state of the full trajectory. A separate test uses a time-dependent vector field on a nonuniform grid (`atol=1e-6`, `rtol=1e-5`). Use `--scale default` for the benchmark dimensions. The output directory contains `report.json` and `.npz` arrays.

**Known V100 discrepancy.** In an earlier default-size JAX run, 117 of 126 checks passed. All nine failures involved updated parameters: one or two elements per comparison exceeded tolerance. Trajectories, predictions, losses, gradients and Adam state passed.

### PyTorch

```bash
python torch_verify_ncde.py --solver euler --unroll 4 --output results/verify/torch-euler-k4.json
python torch_verify_ncde.py --solver ralston --unroll 4 --output results/verify/torch-ralston-k4.json
```

Each command compares one solver and unroll factor against an eager Python loop using the same initial weights, batches and Hermite coefficients. On the first batch, it also compares the full hidden trajectory and the final state used for classification. The JSON report lists errors for each check.
