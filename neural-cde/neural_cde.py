import math
import time
import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jrandom
import jax.scipy as jsp
import jax.tree_util as jtu


import diffrax # https://github.com/patrick-kidger/diffrax
import equinox as eqx  # https://github.com/patrick-kidger/equinox
import optax  # https://github.com/deepmind/optax

matplotlib.rcParams.update({"font.size": 30})

class Func(eqx.Module):
    mlp: eqx.nn.MLP
    data_size: int
    hidden_size: int

    def __init__(self, data_size, hidden_size, width_size, depth, *, key, **kwargs):
        super().__init__(**kwargs)
        self.data_size = data_size
        self.hidden_size = hidden_size
        self.mlp = eqx.nn.MLP(
            in_size=hidden_size,
            out_size=hidden_size * data_size,
            width_size=width_size,
            depth=depth,
            activation=jnn.softplus,
            final_activation=jnn.tanh,
            key=key,
        )

    def __call__(self, t, y, args):
        return self.mlp(y).reshape(self.hidden_size, self.data_size)


class NeuralCDE(eqx.Module):
    initial: eqx.nn.MLP
    func: Func
    linear: eqx.nn.Linear
    diffrax_solver: bool
    unroll: int
    solver: str

    def __init__(self, data_size, hidden_size, width_size, depth, key, unroll, diffrax_solver=False, solver="ralston", **kwargs):
        super().__init__(**kwargs)
        ikey, fkey, lkey = jrandom.split(key, 3)
        self.initial = eqx.nn.MLP(
            data_size, hidden_size, width_size, depth, key=ikey)
        self.func = Func(data_size, hidden_size, width_size, depth, key=fkey)
        self.linear = eqx.nn.Linear(hidden_size, 1, key=lkey)
        self.unroll = unroll
        self.diffrax_solver = diffrax_solver
        if solver not in ("euler", "ralston") or unroll < 1:
            raise ValueError("solver must be euler/ralston and unroll must be positive")
        self.solver = solver

    def solve(self, ts, coeffs, evolving_out=False):
        """Integrate each observation interval; classification needs only the end state."""
        control = diffrax.CubicInterpolation(ts, coeffs)
        term = diffrax.ControlTerm(self.func, control).to_ode()
        y0 = self.initial(control.evaluate(ts[0]))
        if self.diffrax_solver:
            solution = diffrax.diffeqsolve(
                term, diffrax.Euler() if self.solver == "euler" else diffrax.Bosh3(),
                ts[0], ts[-1], None, y0,
                stepsize_controller=diffrax.StepTo(ts=ts),
                saveat=diffrax.SaveAt(ts=ts) if evolving_out else diffrax.SaveAt(t1=True),
                max_steps=len(ts) - 1,
            )
            return solution.ys if evolving_out else solution.ys[0]

        def step(y, interval):
            t0, dt = interval
            # vf is the derivative: vf_prod(..., control=dt) would already multiply by dt.
            k1 = term.vf(t0, y, None)
            if self.solver == "euler":
                yn = y + dt * k1
            else:
                k2 = term.vf(t0 + dt * 0.5, y + dt * 0.5 * k1, None)
                k3 = term.vf(t0 + dt * 0.75, y + dt * 0.75 * k2, None)
                yn = y + dt * (2 / 9 * k1 + 1 / 3 * k2 + 4 / 9 * k3)
            return yn, yn if evolving_out else None

        yn, ys = jax.lax.scan(step, y0, (ts[:-1], jnp.diff(ts)), unroll=self.unroll)
        return jnp.concatenate([y0[None], ys], axis=0) if evolving_out else yn

    def __call__(self, ts, coeffs, evolving_out=False):
        ys = self.solve(ts, coeffs, evolving_out=evolving_out)
        if evolving_out:
            return jax.vmap(lambda y: jnn.sigmoid(self.linear(y))[0])(ys)
        return jnn.sigmoid(self.linear(ys))[0]


def get_data(dataset_size, add_noise, *, key, num_timesteps=100):
    theta_key, noise_key = jrandom.split(key, 2)
    length = num_timesteps
    theta = jrandom.uniform(theta_key, (dataset_size,),
                            minval=0, maxval=2 * math.pi)
    y0 = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=-1)
    ts = jnp.broadcast_to(jnp.linspace(
        0, 4 * math.pi, length), (dataset_size, length))
    matrix = jnp.array([[-0.3, 2], [-2, -0.3]])
    ys = jax.vmap(
        lambda y0i, ti: jax.vmap(
            lambda tij: jsp.linalg.expm(tij * matrix) @ y0i)(ti)
    )(y0, ts)
    ys = jnp.concatenate([ts[:, :, None], ys], axis=-1)  # time is a channel
    ys = ys.at[: dataset_size // 2, :, 1].multiply(-1)
    if add_noise:
        ys = ys + jrandom.normal(noise_key, ys.shape) * 0.1
    coeffs = jax.vmap(diffrax.backward_hermite_coefficients)(ts, ys)
    labels = jnp.zeros((dataset_size,))
    labels = labels.at[: dataset_size // 2].set(1.0)
    _, _, data_size = ys.shape
    return ts, coeffs, labels, data_size


def dataloader(arrays, batch_size, *, key):
    dataset_size = arrays[0].shape[0]
    assert all(array.shape[0] == dataset_size for array in arrays)
    indices = jnp.arange(dataset_size)
    while True:
        perm = jrandom.permutation(key, indices)
        (key,) = jrandom.split(key, 1)
        start = 0
        end = batch_size
        # Preserve the historical batch sequence for comparison with archived runs.
        while end < dataset_size:
            batch_perm = perm[start:end]
            yield tuple(array[batch_perm] for array in arrays)
            start = end
            end = start + batch_size


def train(args):
    key = jrandom.PRNGKey(args.seed)
    train_data_key, test_data_key, model_key, loader_key = jrandom.split(
        key, 4)

    ts, coeffs, labels, data_size = get_data(
        args.dataset_size, args.add_noise, key=train_data_key, num_timesteps=args.num_timesteps
    )

    model = NeuralCDE(data_size, args.hidden_size, args.width_size, args.depth,
                      key=model_key, unroll=args.unroll, diffrax_solver=args.diffrax_solver, solver=args.solver)

    @eqx.filter_jit
    def loss(model, ti, label_i, coeff_i):
        pred = jax.vmap(model)(ti, coeff_i)
        # Binary cross-entropy
        bxe = label_i * jnp.log(pred) + (1 - label_i) * jnp.log(1 - pred)
        bxe = -jnp.mean(bxe)
        acc = jnp.mean((pred > 0.5) == (label_i == 1))
        return bxe, acc

    grad_loss = eqx.filter_value_and_grad(loss, has_aux=True)

    @eqx.filter_jit
    def make_step(model, data_i, opt_state):
        ti, label_i, *coeff_i = data_i
        (bxe, acc), grads = grad_loss(model, ti, label_i, coeff_i)
        updates, opt_state = optim.update(grads, opt_state)
        model = eqx.apply_updates(model, updates)
        return bxe, model, opt_state

    optim = optax.adam(args.lr)
    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    # Prepare batches before timing, preserving the historical loader order.
    batches = [batch for _, batch in zip(
        range(args.num_iters), dataloader((ts, labels) + coeffs, args.batch_size, key=loader_key)
    )]

    def sync(tree):
        for leaf in jtu.tree_leaves(tree):
            if hasattr(leaf, "block_until_ready"):
                leaf.block_until_ready()

    sync((model, opt_state, batches))
    start = time.perf_counter()
    bxe, model, opt_state = make_step(model, batches[0], opt_state)
    sync((bxe, model, opt_state))
    first_seconds = time.perf_counter() - start
    first_loss = float(bxe)
    sync((model, opt_state, batches))
    losses = []
    start = time.perf_counter()
    for batch in batches[1:]:
        bxe, model, opt_state = make_step(model, batch, opt_state)
        losses.append(bxe)
    sync((losses, model, opt_state))
    subsequent_seconds = time.perf_counter() - start
    for leaf in jtu.tree_leaves(eqx.filter((losses, model, opt_state), eqx.is_array)):
        if not bool(jnp.all(jnp.isfinite(leaf))):
            raise FloatingPointError("Nonfinite loss, model, or optimizer state")
    result = dict(config=vars(args), backend=jax.default_backend(),
                  devices=[str(d) for d in jax.devices()], dtype=str(ts.dtype),
                  versions={name: module.__version__ for name, module in
                            [('jax', jax), ('diffrax', diffrax), ('equinox', eqx), ('optax', optax)]},
                  observations=args.num_timesteps,
                  integration_updates=args.num_timesteps - 1,
                  implementation='diffrax' if args.diffrax_solver else 'gadus',
                  actual_unroll=None if args.diffrax_solver else args.unroll,
                  first_loss=first_loss, final_loss=float(bxe),
                  first_step_seconds=first_seconds,
                  subsequent_steps=args.num_iters - 1, subsequent_seconds=subsequent_seconds,
                  total_seconds=first_seconds + subsequent_seconds,
                  losses=[first_loss] + [float(value) for value in losses])
    print(f"First step (compile + execution): {first_seconds:.6f}s; "
          f"next {args.num_iters - 1} steps: {subsequent_seconds:.6f}s")

    ts, coeffs, labels, _ = get_data(
        args.dataset_size, args.add_noise, key=test_data_key, num_timesteps=args.num_timesteps)
    bxe, acc = loss(model, ts, labels, coeffs)
    print(f"Test loss: {bxe}, Test Accuracy: {acc}")

    result.update(test_loss=float(bxe), test_accuracy=float(acc))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False))

    # Plot results
    if args.plot:
        sample_ts = ts[-1]
        sample_coeffs = tuple(c[-1] for c in coeffs)
        pred = model(sample_ts, sample_coeffs, evolving_out=True)
        interp = diffrax.CubicInterpolation(sample_ts, sample_coeffs)
        values = jax.vmap(interp.evaluate)(sample_ts)
        fig = plt.figure(figsize=(16, 8))
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        ax1.plot(sample_ts, values[:, 1], c="dodgerblue")
        ax1.plot(sample_ts, values[:, 2], c="dodgerblue", label="Data")
        ax1.plot(sample_ts, pred, c="crimson", label="Classification")
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_xlabel("t")
        ax1.legend()
        ax2.plot(values[:, 1], values[:, 2], c="dodgerblue", label="Data")
        ax2.plot(values[:, 1], values[:, 2], pred,
                 c="crimson", label="Classification")
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_zticks([])
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.set_zlabel("Classification")
        plt.tight_layout()
        plt.savefig("neural_cde.png")
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--dataset-size', type=int, default=256)
    parser.add_argument('--add-noise', action='store_true')
    parser.add_argument('--hidden-size', type=int, default=16)
    parser.add_argument('--width-size', type=int, default=128)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--num-timesteps', type=int, default=100)
    parser.add_argument('--num-iters', type=int, default=1000)
    parser.add_argument('--unroll', type=int, default=1)
    parser.add_argument('--seed', type=int, default=5678)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--print-every', type=int, default=200)
    parser.add_argument('--diffrax-solver', action='store_true')
    parser.add_argument('--print-time-use', action='store_true')
    parser.add_argument("--solver", choices=["euler", "ralston"], default="ralston")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.num_iters < 1 or args.num_timesteps < 2 or not 0 < args.batch_size < args.dataset_size:
        parser.error("require iterations >= 1, timesteps >= 2, and 0 < batch < dataset")

    train(args)


if __name__ == '__main__':
    main()
