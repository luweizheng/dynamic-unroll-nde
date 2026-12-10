# Latent ODE

`latent_ode.py` trains the existing GRU encoder / stochastic latent VAE / ODE decoder.
Defaults retain dataset=10000, batch=256, hidden=16, latent=16, width=16, depth=2, 20 observations, Adam lr=0.01 and seed=5678.
The default solver is `ralston`, retaining the previous three-stage branch.
Use `--solver euler` or `--solver ralston`; `--diffrax-solver` selects Diffrax.

Both implementations now return the initial state followed by N-1 updates on each trajectory's prescribed, strictly increasing observation grid.
This grid is generally nonuniform: these are predetermined steps, not adaptive steps or a constant step size.
Diffrax uses StepTo, SaveAt at those same times, and RecursiveCheckpointAdjoint; the three-stage comparator is Bosh3.
The historical GADUS stage states omitted dt and used 0.4 steps unrelated to observations.
The historical Diffrax branch used internal 0.4 steps plus interpolation.
Consequently these fixes change both numerical paths; new results must not be labelled as a reproduction of the historical timing table.

```bash
# On an allocated GPU; select CUDA_VISIBLE_DEVICES externally.
python latent_ode.py --solver euler --unroll 1 --num-iters 3 --output results/euler.json
python latent_ode.py --solver ralston --diffrax-solver --num-iters 3 --output results/rk3.json
```

`run.sh` forwards explicit CLI arguments to the actual entry point.
It does not select a GPU or launch an implicit sweep.
Training-step timing synchronizes the device before/after each step; first-step time includes compilation and execution.
Subsequent time is the sum of synchronized training-step calls, excluding data loading, logging and plotting.
A partial last batch can introduce another shape compilation.
These timings are not directly comparable to prior block timings.
The result JSON also records dtype, observation and integration-update counts, implementation, actual unroll factor, and first/final losses.
These metadata fields do not change the computation or timing boundaries.

`verify_lode.py` checks Euler and the three-stage method against Diffrax and an independent Python-loop integration reference.
It compares k=1/2, encoder outputs, latent samples, hidden/output trajectories, reconstruction/KL losses, gradients, three sequential Adam updates and optimizer states.
It also checks a time-dependent equation on a nonuniform grid.
FP32 tolerance is atol=1e-5, rtol=1e-4; all values must be finite.
It requires a GPU and writes raw arrays and a JSON report.

```bash
python verify_lode.py --scale small --output-dir validation/small
python verify_lode.py --scale default --output-dir validation/default
```

The default check uses the default dataset/network/batch/observation sizes, but only three training updates.
Passing it is not a claim of long-run convergence or a performance benchmark.
The original GRU Python loop remains unchanged.
