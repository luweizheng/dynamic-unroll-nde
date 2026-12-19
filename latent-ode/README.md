# Latent ODE

A reverse-time GRU encodes each irregularly sampled 2D trajectory. The encoder produces a Gaussian mean and log standard deviation. One reparameterized sample initializes the ODE decoder; the objective averages the summed reconstruction and KL losses over the batch. Unrolling applies to the decoder, not the GRU.

## Quick Start

Run from `latent-ode/` in the corresponding framework environment. `lode_common.py` handles arguments, timing and JSON output. Set `CUDA_VISIBLE_DEVICES` to one allocated GPU.

### JAX

```bash
# JAX: time 1000 training iterations.
python jax_latent_ode.py --solver ralston --unroll 4 --num-iters 1000 --output results/jax-k4.json

# JAX: verify Euler and Ralston against Diffrax and an independent Python loop.
python jax_verify_lode.py --scale small --output-dir results/jax-verify
```

### PyTorch

```bash
# PyTorch: time 1000 training iterations.
python torch_latent_ode.py --solver ralston --unroll 4 --num-iters 1000 --output results/torch-k4.json

# PyTorch: verify three training iterations against eager execution.
python torch_verify_lode.py --solver ralston --unroll 4 --output results/torch-verify.json

# PyTorch: count GPU kernel launches in the fourth training iteration.
python torch_profile_lode.py --solver ralston --unroll 4 --output results/kernels.json
```

## Scripts & Entry Points

| Task | JAX | PyTorch |
| --- | --- | --- |
| Train and time one model | `jax_latent_ode.py` uses JAX `scan` for the ODE decoder and compiles the training step with Optax Adam. An optional Diffrax baseline is available. | `torch_latent_ode.py` uses manually unrolled `scan` blocks for the decoder. Inductor compiles the loss and gradients; native Adam runs eagerly. |
| Check correctness | `jax_verify_lode.py` compares GADUS with Diffrax and an independent Python loop. | `torch_verify_lode.py` compares compiled and eager execution over three training iterations. |
| Profile GPU kernels | N/A | `torch_profile_lode.py` counts kernel launches by name during the fourth training iteration. |
| Run batch experiments | `jax_run.sh` supports `search`, `compare` and `smoke`. | `torch_run.sh` supports `search`, `smoke` and `profile`. |

### Batch modes

Set `CUDA_VISIBLE_DEVICES` to one GPU and use a new output directory for each command. Run each script in its framework environment:

- **`search` (both frameworks):** Benchmark `k=1,2,4,5,8,10,16,19` three times each in separate processes (24 runs per solver). Compare `total_seconds` across factors for the same training budget. PyTorch disables Inductor caches during search.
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

Each search run writes a log and a JSON file, e.g. `search-k4-r1.log` and `search-k4-r1.json`. Set `LODE_SEED`, `LODE_LR` or `PYTHON` to override the defaults. `LODE_NUM_ITERS` sets the training budget for `search` and `compare`.

## Shared training parameters

| Option | Default | Meaning |
| --- | ---: | --- |
| `--solver` | `ralston` | Euler or three-stage Ralston; `--diffrax-solver` on JAX selects Euler or Bosh3 with StepTo. |
| `--num-timesteps` | 20 | N observations, including the initial state; N−1 integration steps. |
| `--unroll` | 1 | Steps per scan block, from 1 to N−1; partial blocks are supported. |
| `--num-iters` | 1000 | Adam iterations, independent of integration steps. |
| `--dataset-size` / `--batch-size` | 10000 / 256 | Synthetic trajectories / examples per training batch. |
| `--hidden-size` / `--width-size` / `--depth` | 16 / 16 / 2 | Hidden state, MLP width and hidden layer count. |
| `--latent-size` | 16 | Latent Gaussian dimension. |
| `--lr` / `--seed` | 0.01 / 5678 | Adam learning rate and framework-local seed. |

Each trajectory has its own sorted observation grid. Duplicate FP32 timestamps trigger resampling of the affected rows. JAX generates targets with Tsit5; PyTorch uses the closed-form linear solution starting at the first observation. The PyTorch GRU uses no bias to match the effective GRU computation in the tested Equinox 0.7.0 environment. Check this convention before comparing other Equinox versions.

Only full batches are used. Unlike the previous JAX benchmark, the partial last batch is dropped, latent noise is sampled before timing, and later iterations are timed together. Do not pool these timings with old per-iteration measurements.

Both frameworks generate FP32 data independently; equal seeds do not imply identical inputs. JSON records the configuration, losses and synchronized `first_iteration_seconds` (compilation plus execution), `subsequent_seconds` and `total_seconds`. Data preparation, verification and serialization are excluded. JAX compiles the Optax update with the model. PyTorch compiles loss and gradients with Inductor, then runs `torch.optim.Adam` outside the graph but inside the timed iteration and kernel profile.

## Verification

Both scripts compare loss, gradients, updated parameters and Adam state over three training iterations (`atol=1e-5`, `rtol=1e-4`).

### JAX

```bash
python jax_verify_lode.py --scale small --output-dir results/jax-verify
```

For both Euler and Ralston, the script compares GADUS `k=1` with Diffrax, `k=2` and an independent Python loop. It checks the latent distribution and sample, decoder trajectory, predictions, and reconstruction and KL losses. A separate test checks a time-dependent vector field on a nonuniform grid. Use `--scale default` for the benchmark dimensions. Results include `report.json` and `.npz` arrays.

### PyTorch

```bash
python torch_verify_lode.py --solver euler --unroll 4 --output results/verify/torch-euler-k4.json
python torch_verify_lode.py --solver ralston --unroll 4 --output results/verify/torch-ralston-k4.json
```

Each command checks one solver and unroll factor against an eager Python loop using the same initial weights, batches and latent noise. On the first batch, it also compares the encoder outputs, latent sample and decoder trajectory. The JSON report lists errors for each check.

**Known Euler discrepancy.** On an RTX 4090 with PyTorch `2.15.0+cu132`, the default-size Euler check failed at `k=1` and `k=4` for one element of `rnn_cell.weight_hh` per iteration. At `k=4`, Adam amplified a small gradient difference into a parameter difference of `3.48e-5`.
