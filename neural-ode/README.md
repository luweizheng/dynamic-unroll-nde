# Neural ODE (NODE)

This benchmark measures how unrolling the **ODE integration loop** affects Neural ODE training time. The first iteration includes both compilation and execution.

The benchmark has two implementations: JAX and PyTorch.
Both implementations learn a two-dimensional vector field on `[0, 10]`. `VectorField` is a `2 → 64 → 64 → 2` MLP with Softplus hidden activations by default. `NeuralODE` integrates it and returns the initial state and all subsequent observations. Each training update computes trajectory MSE, backpropagates and applies AdaBelief.

## Quick Start

Run from `neural-ode/` with one GPU selected in the appropriate framework environment. Both training scripts time training by default.

### JAX

```bash
# JAX: time 1000 training iterations.
python jax_neural_ode.py --solver euler --unroll 4 --num-iters 1000 --output results/jax-euler-k4.json

# JAX: verify Euler and Ralston against Diffrax.
python jax_verify_node.py --output-dir results/verify
```

### PyTorch

```
# PyTorch: time 1000 training iterations.
python torch_neural_ode.py --solver euler --unroll 4 --num-iters 1000 --output results/torch-euler-k4.json

# PyTorch: verify two compiled training iterations against eager execution.
python torch_verify_node.py --solver euler --unroll 4

# PyTorch: count GPU kernel launches in the fourth training iteration.
python torch_profile_node.py --solver euler --unroll 4
```

## Scripts & Entry Points

| Task | JAX | PyTorch |
| --- | --- | --- |
| Train and time one model | `jax_neural_ode.py` uses Equinox, Optax and JAX `scan`, with an optional Diffrax baseline. | `torch_neural_ode.py` uses PyTorch `scan` with manually unrolled blocks and compiles the full training iteration with Inductor. |
| Check correctness | `jax_verify_node.py` compares GADUS with Diffrax. | `torch_verify_node.py` compares compiled and eager execution. |
| Profile GPU kernels | N/A | `torch_profile_node.py` counts kernel launches by name during the fourth training iteration. |
| Run batch experiments | `jax_run.sh` supports `search` and `compare`. | `torch_run.sh` supports `search`, `smoke` and `profile`. |

### Batch modes

Set `CUDA_VISIBLE_DEVICES` to one GPU and use a new output directory for each command. Run each script in its framework environment:

- **`search` (both frameworks):** Benchmark `k=1,2,4,5,8,10,16,20,199` three times each in separate processes (27 runs per solver). Compare `total_seconds` across factors for the same training budget.
- **`compare` (JAX):** Time only Diffrax in three independent processes per solver (e.g. `euler-diffrax-r1.json`). Compare mean `total_seconds` with the lowest per-factor mean from a matching JAX `search` on the same GPU, solver, seed, model configuration and training budget.
- **`smoke` (PyTorch):** Check two compiled training iterations against eager execution at `k=4`.
- **`profile` (PyTorch):** Count GPU kernel launches during the fourth training iteration for each search factor after three warm-up iterations.

```bash
bash jax_run.sh search results/jax-search euler
bash torch_run.sh search results/torch-search euler
bash jax_run.sh compare results/jax-compare ralston
bash torch_run.sh smoke results/torch-smoke euler
bash torch_run.sh profile results/torch-profile euler
```

Each run writes a log and a JSON file, e.g. `search-k4-r1.log` and `search-k4-r1.json`. Set `NODE_SEED`, `NODE_LR` or `PYTHON` to override the defaults. `NODE_NUM_ITERS` sets the training budget for `search` and `compare`.

## Shared training parameters

| Option | Default | Meaning |
| --- | --- | --- |
| `--solver` | `euler` | `euler` evaluates the network once per integration step; third-order `ralston` evaluates it three times. |
| `--unroll` | `1` | Number of integration steps per unrolled block, not network evaluations or optimizer updates. Use a positive integer; PyTorch requires `k < num_timesteps`. |
| `--num-timesteps` | `200` | Observation points including the initial state, so the full trajectory has **199 integration steps**. |
| `--num-iters` | `1000` | Number of **optimizer updates** in a timed training run. |
| `--dataset-size` | `256` | Number of generated trajectories. |
| `--batch-size` | `32` | Trajectories per update; must be positive and smaller than the dataset. |
| `--width-size` | `64` | Units per hidden layer. |
| `--depth` | `2` | Number of hidden layers. |
| `--lr` | `0.003` | AdaBelief learning rate. |
| `--seed` | `5678` | Seed for model initialization, data generation and batch order within each framework. |
| `--output` | unset | Also save the printed JSON result to this path. |

Both training scripts report `framework`, `solver`, `unroll`, `num_timesteps`, `integration_steps`, `num_iters` and the model and data settings at the top level. `num_timesteps` counts the observations actually used. Diffrax reports `unroll: null`.

`total_seconds` is the sum of `first_iteration_seconds` and `subsequent_seconds` for the remaining `subsequent_iterations`. `first_loss` and `final_loss` are the batch losses used for the first and last optimizer updates, before each update. PyTorch's `initial_batch_loss_after_training` separately evaluates the first batch after training. Both implementations check model parameters and optimizer state for finite values after timing.

For example, `--solver ralston --num-timesteps 200 --unroll 4` still takes 199 integration steps per trajectory. PyTorch runs 49 blocks of four steps and a three-step remainder. Changing `--unroll` does not change the observation grid or training budget.

## Verification

Both checks run independently of the timing benchmarks. Neither requires a previous training run or compares JAX and PyTorch directly.

### JAX

```bash
python jax_verify_node.py --output-dir results/verify
```

For both Euler and Ralston, the script first generates a Diffrax reference (A), then compares GADUS `k=1` (B) with A and GADUS `k=2` (C) with B. It checks trajectories, loss, gradients and updated parameters, then tests a time-dependent vector field on a nonuniform grid. The output directory contains trajectories (`.npz`), error reports (`.json`) and a `PASS` file after all requested checks succeed.

For an additional three-iteration regression test, pass `--euler-reference` or `--ralston-reference` with the corresponding archived Python source file, not a Diffrax result file.

### PyTorch

```bash
python torch_verify_node.py --solver euler --unroll 4 --output results/verify/torch-euler-k4.json
python torch_verify_node.py --solver ralston --unroll 4 --output results/verify/torch-ralston-k4.json
```

Each command checks one solver and unroll factor. For two training iterations, the script uses the same batch and starting parameters for the eager reference and compiled `scan`. It compares loss, updated parameters and both AdaBelief moment estimates (`atol=1e-5`, `rtol=1e-4`). A successful run prints `"passed": true`; `--output` also saves the result as JSON.

In a separate cross-framework check, we also compared the trajectories predicted by the PyTorch implementation against reference trajectories generated by Diffrax.
