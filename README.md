# Dynamic Unroll for Neural Differential Equation

Neural Differential Equation with Dynamic Unroll

![sys](./sys_overview_full_00.png)

## Installation

Install JAX, equinox, diffrax


Code was run using python 3.10.4

## Contents

* [Cost models and online autotuning](cost_model/README.md) — Train the models and select an unroll factor for a user-defined JAX or PyTorch step.

* `high-dim-pde`, `latent-ode`, `neural-cde`, `neural-ode`:  Examples with diffrax or dynamic unroll methods

* `synthetic`: Create synthetic data

* `simluated_annealing.py`: Our implementation for simluated annealing

## Run Code

See the [experiment guide](experiments/README.md) to collect application timings and reproduce the paper figures from a local results bundle. The [cost model guide](cost_model/README.md) covers training and online selection.

You can configure parameters in `*.py` or in `run.sh`, details are displayed in each `*.py` file.

* `high-dim-pde`: See the [JAX and PyTorch FBSDE guide](high-dim-pde/README.md) for training, verification and unroll experiments.

* `latent-ode`, `neural-cde`: See the [LODE](latent-ode/README.md) and [NCDE](neural-cde/README.md) guides for JAX and PyTorch. Each workload can be copied and run independently.
* `neural-ode`: See the [JAX and PyTorch NODE guide](neural-ode/README.md) for training, verification, unroll experiments and CLI options.
