# Forward-backward SDE (FBSDE)

This benchmark measures the cost of unrolling the Euler–Maruyama loop in a neural solver for the Black–Scholes–Barenblatt PDE. Both implementations follow [Raissi's FBSNN algorithm](https://github.com/maziarraissi/FBSNNs/tree/f0a14d1b03cc17e89642106cf3ebba76ddf6bb0c), originally implemented in TensorFlow.

## Quick Start

Run from `high-dim-pde/` with one allocated GPU selected via `CUDA_VISIBLE_DEVICES`. Use the corresponding JAX or PyTorch environment.

### JAX

```bash
# JAX: time 1000 training iterations.
python jax_fbsde.py --unroll 4 --num-iters 1000 --output results/jax-k4.json

# JAX: verify FBSDE trajectories, losses, gradients and Adam updates against an independent Python loop.
python jax_verify_fbsde.py --scale small --output-dir results/verify-jax

# JAX: count GPU kernels in the fourth training iteration with Nsight Systems.
python jax_profile_fbsde.py --unroll 4 --output results/profile-jax.json
```

### PyTorch

```bash
# PyTorch: time 1000 training iterations.
python torch_fbsde.py --unroll 4 --num-iters 1000 --output results/torch-k4.json

# PyTorch: verify FBSDE trajectories, losses and three Adam updates against eager execution.
python torch_verify_fbsde.py --unroll 4 --output results/verify-torch.json

# PyTorch: count GPU kernel launches in the fourth training iteration.
python torch_profile_fbsde.py --unroll 4 --output results/profile-torch.json
```

## Scripts & Entry Points

| Task | JAX | PyTorch |
| --- | --- | --- |
| Train and time one model | `jax_fbsde.py`: `jax.lax.scan`, spatial VJP and JIT-compiled training with Optax Adam. | `torch_fbsde.py`: manually unrolled `scan` blocks, Inductor-compiled loss and gradients, and eager `torch.optim.Adam`. |
| Check correctness | `jax_verify_fbsde.py`: compares GADUS with an independent Python loop. | `torch_verify_fbsde.py`: compares compiled and eager execution. |
| Profile GPU kernels | `jax_profile_fbsde.py`: Nsight Systems CUDA kernel activity. | `torch_profile_fbsde.py`: PyTorch profiler CUDA kernel events. |
| Run batch experiments | `jax_run.sh`: `search`, `smoke`, `profile` | `torch_run.sh`: `search`, `smoke`, `profile` |

`fbsde_common.py` defines shared training options, problem sizes and JSON fields.

### Batch modes

Set `CUDA_VISIBLE_DEVICES` to one GPU and use a new output directory for each command. Run each script in its framework environment:

- **`search` (both frameworks):** Benchmark `k=1,2,4,5,8,10,16,20,100` three times each in separate processes (27 runs per framework). Compare `total_seconds` across factors for the same training budget. With the default 100 integration steps, `k=100` fully unrolls the loop and can be expensive to compile.
- **`smoke` (both frameworks):** Check trajectories, losses and three Adam updates on a small seven-step problem at `k=1,2`. JAX uses an independent Python loop as the reference; PyTorch uses eager execution.
- **`profile` (both frameworks):** Count GPU kernel executions during the fourth training iteration after three warm-ups, once per search factor. Include the Adam update but exclude Brownian sampling, memory transfers and host API calls. For JAX, put `nsys` on PATH or set `NSYS` to its executable. Use separate unprofiled runs for timings.

```bash
bash jax_run.sh search results/jax-search
bash torch_run.sh search results/torch-search
bash jax_run.sh smoke results/jax-smoke
bash torch_run.sh smoke results/torch-smoke
bash jax_run.sh profile results/jax-profile
bash torch_run.sh profile results/torch-profile
```

Each search run writes a log and a JSON file, e.g. `search-k4-r1.log` and `search-k4-r1.json`. Set `PYTHON` to select the interpreter. Use `FBSDE_SEED`, `FBSDE_LR` and `FBSDE_NUM_ITERS` to override the search defaults.

## Shared training parameters

| Option | Default | Meaning |
| --- | --- | --- |
| `--unroll` | 1 | Integration steps per block, between 1 and `--num-timesteps` inclusive. |
| `--num-timesteps` | 100 | Number of Euler–Maruyama integration steps. Each path has `num_timesteps + 1` observations. |
| `--num-iters` | 1000 | Adam iterations, each using fresh Brownian increments. |
| `--batch-size`, `--dim` | 128, 100 | Paths per iteration and spatial dimension. |
| `--width-size`, `--depth` | 64, 3 | Width and number of sine hidden layers. |
| `--t0`, `--terminal-time` | 0, 1 | Time interval. `--dt` overrides the end with `t0 + num_timesteps * dt`. |
| `--lr`, `--seed` | 0.001, 0 | Learning rate and framework-specific random seed. |
| `--reference-config` | off | Use the original FBSNN problem sizes: batch 100, dimension 100, width 256, depth 4 and 50 integration steps. |
| `--output` | unset | Save the printed JSON to a file. |

The MLP maps `(t, X)` to scalar `Y` with truncated-normal Xavier weights and zero biases. `Z` is the spatial gradient of `Y`. PyTorch evaluates the sine network's chain rule explicitly, keeping parameter derivatives through `Z`. Both use `dX = 0.4 X dW`, backward drift `0.05 (Y − X·Z)` and a sum of three squared residuals: step consistency, terminal value against `sum(X²)`, and terminal gradient against `2X`. The same seed does not produce identical weights or noise across frameworks.

Both trainers prepare batches before timing. Default FP32 Brownian increments alone require about 4.77 GiB; reduce `--num-iters` for a quick test. `first_iteration_seconds` includes compilation and execution. `subsequent_seconds` measures all remaining iterations together. Their sum is `total_seconds`. `first_loss` and `final_loss` are measured before the respective updates. Both frameworks synchronize at phase boundaries rather than after every training iteration.

## Verification

Both verifiers use FP32 comparisons with `atol=1e-5` and `rtol=1e-4` and exit with a nonzero status on failure.

### JAX

`--scale small` covers a nonzero start, nonuniform grid and remainder. `--scale gadus` uses the default model; `--scale reference` uses the original example sizes. The script checks `k=1,2` against an independent JAX translation of the TensorFlow algorithm, including trajectories, loss terms, gradients and three Adam iterations. It saves inputs, trajectories and `report.json`. It does not run TensorFlow or establish PDE convergence.

### PyTorch

The native Adam step is included in both training time and GPU kernel counts. The verifier compares the first batch's `X`, `Y`, `Z`, predicted values and loss components against an eager Python loop, then checks loss, parameters, step counters and both Adam moments over three iterations.
