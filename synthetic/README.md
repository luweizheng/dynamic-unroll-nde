# Synthetic cost-model workloads

`synthetic_mu_eqx.py` uses a drift MLP and a trainable diffusion matrix whose entries are all initialized to 0.3.
`synthetic_mu_sigma_eqx.py` uses drift and diffusion MLPs.
Both implement Euler–Maruyama, with `num_timesteps` actual updates; returned trajectories contain post-update states, excluding the initial state.
This contract is intentional: the synthetic objective sums those states, rather than comparing observations.

Each invocation collects one configuration in a fresh process.
Use `collect.py` to drive a sweep with independent processes.

Run the following commands from the repository root:

```bash
cd synthetic
python synthetic_mu_eqx.py --batch_size 32 --hidden_size 16 --noise_size 16 \
  --width_size 64 --depth 3 --num_timesteps 100 --num_iters 1000 --unroll 2 \
  --output results/mu-k2.json
python synthetic_mu_sigma_eqx.py --batch_size 32 --hidden_size 16 --noise_size 16 \
  --mu_width_size 64 --sigma_width_size 64 --mu_depth 3 --sigma_depth 3 \
  --num_timesteps 100 --num_iters 1000 --unroll 2 --output results/dual-k2.json
```

Training carries both model and Adam state between updates and respects `num_iters`.
Keys are prepared before timing.
All GPU outputs are synchronized at timing boundaries; first update includes compilation/execution, while subsequent updates are timed as a block.
Logging, finite checks and serialization are outside timing.
Each sample must run in an independent process for cold first-step labels.

Output is JSON, schema `synthetic-v2`.
Labels are `first_step_seconds` and `steady_step_seconds`; `subsequent_seconds`, its step count, and total are retained.
**Do not append these new labels to historical CSVs or train with the old notebook without adapting the schema.**
The 16 input features retain the dual-network order: 6 HLO cost features; parameter count (millions), state dimension, depth and four width buckets; batch size, update count, k.
The single-network sampler counts its depth once; the dual-network sampler sums the depths and width-bucket counts of both MLPs.
`depth` means the Equinox configured hidden-layer count, not all affine layers including the output.
HLO features describe one unbatched forward update, not measured GPU counters or backward-pass cost.

`verify_synthetic.py` provides GPU correctness checks for the synthetic workloads.
Long-run dual-network results can differ across independent processes.
Collection requires finite results and consistent timing; equal losses across different k values are not an acceptance criterion.
Detailed diagnostics are retained in the validation report.
The synthetic loss is not a measure of application accuracy.

The samplers have been validated with JAX 0.3.17 and CUDA-enabled jaxlib 0.3.15.
Feature extraction relies on the legacy XLA APIs in this environment.

## Configuration-driven collection

`sampling_configs.json` declares workloads, candidate k values, repetitions and shuffle seed.
The full plan contains 60 workloads × 8 unroll factors × 3 repetitions = 1,440 runs.
Each repeat uses a deterministic shuffled order.
Inspect the plan before running:

```bash
python collect.py --output-dir /path/to/new-run --gpu GPU-UUID --dry-run
```

Optionally select a subset from the same configuration:

```bash
python collect.py --output-dir /path/to/new-run --gpu GPU-UUID \
  --workload-ids mu-small mu_sigma-small --dry-run
```

Unknown workload IDs are rejected.
The selected configuration is recorded in the manifest; resuming with a different selection is rejected.
Existing pilot and expanded archives retain their original manifests and are merged separately for training, not automatically reused by this collector.

On an allocated GPU, set `PYTHON` to the validated environment's interpreter and launch in the background (from `synthetic/`):

```bash
export PYTHON=/path/to/jax/environment/bin/python
RUN=/path/to/new-run
mkdir -p "$RUN"
nohup "$PYTHON" -u collect.py \
  --config sampling_configs.json --output-dir "$RUN" \
  --python "$PYTHON" --gpu GPU-UUID \
  > "$RUN/collector.log" 2>&1 < /dev/null &
```

The runner does not allocate GPUs; obtain an allocation or confirm an authorized idle GPU first.
`run.sh` forwards arguments to the collector, using `$PYTHON` (default `python`) as its interpreter.
`--output-dir` and `--gpu` are required.

Reissue the identical command to resume.
Valid completed samples are skipped; failed, incomplete or corrupted samples are retried in fresh processes.
Each attempt has a separate log, with exit status and exact command in `runs.jsonl`.
`status.json` reports progress; `results/` contains accepted JSON samples and `attempts/` retains rejected outputs.
Acceptance checks require GPU execution, matching configuration, 16 finite features, finite losses and consistent measured timing fields.
These checks do not compare losses across k values.

`manifest.json` freezes configuration, source hashes, interpreter path/hash, GPU selector and hostname.
Resume rejects changes to these fields.
Use a GPU UUID to avoid index ambiguity, keep the environment unchanged, and use a new output directory after software changes.
Only one collector may write a directory.
Timeout defaults to 3600 seconds per sample; failures are recorded and the remaining plan continues.
SIGINT/SIGTERM stops the active process group and leaves results resumable.
Partial final journal records are archived before recovery.
No automatic infinite retries occur.

Runner lifecycle tests (no JAX/GPU required; fabricated fixture data):

```bash
python -m unittest discover -s . -p test_collect.py -v
```
