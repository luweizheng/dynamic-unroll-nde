# Neural CDE

Classify clockwise/counterclockwise spirals.
Defaults: 256 samples, batch 32, hidden 16, MLP width 128/depth 2, 100 observations on [0, 4π], Adam lr 0.01, 1000 updates, seed 5678, no noise.
`--num-timesteps` controls the observation grid.

```bash
python neural_cde.py --solver euler --diffrax-solver --output results/euler-A.json
python neural_cde.py --solver euler --unroll 1 --output results/euler-B.json
python neural_cde.py --solver euler --unroll 2 --output results/euler-C.json
# Use --solver ralston for GADUS Ralston / Diffrax Bosh3.
bash run.sh --num-iters 1000
```

`run.sh` runs each solver/configuration three times in separate processes.
Set `PYTHON`, `OUTPUT_DIR`, and the allocated GPU environment externally.
C uses fixed k=2, not automatic prediction.
`--add-noise` enables noise; do not pass a Boolean string.
Legacy `--print-every`/`--print-time-use` are accepted for compatibility; training logs are emitted after timing rather than inside the measured loop.

Both implementations use N-1 observation intervals.
Diffrax uses StepTo, SaveAt(t1=True), and its default RecursiveCheckpointAdjoint.
GADUS uses the converted ODE derivative without multiplying dt twice, and returns only the final scan carry for classification.
Diagnostic `evolving_out=True` returns all N observations, including the initial state.
Intermediate Ralston stages include dt.
The historical loader's `end < dataset_size` rule is preserved for batch-sequence comparability (it omits the final full batch when divisible).

Timing separates the first training update (compilation plus execution) from all remaining updates, with GPU synchronization at boundaries.
Data generation, batch preparation, evaluation, logging, and serialization are outside timing.
The full training budget is measured without extrapolation.

`verify_ncde.py` compares GADUS and Diffrax with matched Euler and third-order updates, using the same data, initialization and integration grid.
V100 tests showed close short-run numerical agreement in trajectories, losses, gradients and three consecutive training updates.
The maximum absolute trajectory difference was approximately 3.81e-6; a few Adam-updated parameters differed by up to approximately 6.5e-5, exceeding the preset elementwise tolerance.
Investigation traced these differences to very small gradient discrepancies amplified by Adam; no initialization, time-grid or integration-formula error was found.
These results support using the current implementation, but do not constitute an unconditional pass of all strict checks or establish agreement over 1000 training updates.
