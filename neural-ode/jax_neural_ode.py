import time
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jrandom
import jax.tree_util as jtu
import jaxlib

import diffrax # https://github.com/patrick-kidger/diffrax
import equinox as eqx  # https://github.com/patrick-kidger/equinox
import optax  # https://github.com/deepmind/optax


STATE_DIM = 2
TIME_SPAN = (0.0, 10.0)


class VectorField(eqx.Module):
    mlp: eqx.nn.MLP

    def __init__(self, data_size, width_size, depth, key, **kwargs):
        super().__init__(**kwargs)
        self.mlp = eqx.nn.MLP(
            in_size=data_size,
            out_size=data_size,
            width_size=width_size,
            depth=depth,
            activation=jnn.softplus,
            key=key,
        )

    def __call__(self, t, y, args=None):
        return self.mlp(y)


class NeuralODE(eqx.Module):
    func: VectorField
    unroll: int
    diffrax_solver: bool
    solver: str

    def __init__(self, data_size, width_size, depth, key, diffrax_solver=False, unroll=1, solver="euler", **kwargs):
        super().__init__(**kwargs)
        self.func = VectorField(data_size, width_size, depth, key=key)
        self.diffrax_solver = diffrax_solver
        if solver not in ("euler", "ralston"):
            raise ValueError("solver must be euler or ralston")
        if not isinstance(unroll, int) or unroll < 1:
            raise ValueError("unroll must be a positive integer")
        self.unroll = unroll
        self.solver = solver

    # https://en.wikipedia.org/wiki/List_of_Runge%E2%80%93Kutta_methods#Ralston's_method
    def ralston_step_fn(self, carry):
        (i, t0, dt, y0) = carry
        t1 = t0 + dt
        k1 = self.func(t0, y0, args=None)
        k2 = self.func(t0 + 0.5 * dt, y0 + 0.5 * dt * k1, args=None)
        k3 = self.func(t0 + 3/4 * dt, y0 + 3/4 * dt * k2)
        y1 = (2 / 9 * k1 + 1 / 3 * k2 + 4 / 9 * k3) * dt + y0
        carry = (i+1, t1, dt, y1)
        return (carry, y1)

    # https://en.wikipedia.org/wiki/List_of_Runge%E2%80%93Kutta_methods#Classic_fourth-order_method
    def rk4_step_fn(self, carry):
        (i, t0, dt, y0) = carry
        t1 = t0 + dt
        half_dt = dt * 0.5
        k1 = self.func(t0, y0, args=None)
        k2 = self.func(t0 + half_dt, y0 + half_dt * k1, args=None)
        k3 = self.func(t0 + half_dt, y0 + half_dt * k2)
        k4 = self.func(t1, y0 + dt * k3, args=None)
        y1 = (k1 + 2 * (k2 + k3) + k4) * dt * (1 / 6) + y0
        carry = (i+1, t1, dt, y1)
        return (carry, y1)

    def rk4_alt_step_fn(self, carry):
        (i, t0, dt, y0) = carry
        t1 = t0 + dt
        k1 = self.func(t0, y0, args=None)
        k2 = self.func(t0 + dt * (1 / 3), y0 + dt * k1 * (1 / 3), args=None)
        k3 = self.func(t0 + dt * (2 / 3), y0 + dt * (k2 - k1 * (1 / 3)))
        k4 = self.func(t1, y0 + dt * (k1 - k2 + k3), args=None)
        y1 = (k1 + 3 * (k2 + k3) + k4) * dt * 0.125 + y0
        carry = (i+1, t1, dt, y1)
        return (carry, y1)

    def euler_step_fn(self, carry):
        (i, t0, dt, y0) = carry
        t1 = t0 + dt
        dy = dt * self.func(t0, y0, args=None)
        y1 = y0 + dy
        carry = (i+1, t1, dt, y1)
        return (carry, y1)

    def __call__(self, ts, y0):
        if ts.ndim != 1 or len(ts) < 2:
            raise ValueError("ts must contain at least two observation times")
        carry = (0, ts[0], ts[1] - ts[0], y0)

        def step_fn(carry, interval):
            i, _, _, y = carry
            t, dt = interval
            step = self.euler_step_fn if self.solver == "euler" else self.ralston_step_fn
            return step((i, t, dt, y))

        if self.diffrax_solver:
            solver = diffrax.Euler() if self.solver == "euler" else diffrax.Bosh3()
            solution = diffrax.diffeqsolve(
                diffrax.ODETerm(self.func), solver,
                t0=ts[0], t1=ts[-1], dt0=None, y0=y0,
                stepsize_controller=diffrax.StepTo(ts=ts),
                saveat=diffrax.SaveAt(ts=ts),
                adjoint=diffrax.RecursiveCheckpointAdjoint(),
                max_steps=len(ts) - 1,
            )
            return solution.ys
        _, ys = jax.lax.scan(
            step_fn, carry, xs=(ts[:-1], jnp.diff(ts)),
            length=len(ts) - 1, unroll=self.unroll,
        )
        return jnp.concatenate([y0[None, :], ys], axis=0)


def _get_random_data(ts, *, key):
    y0 = jrandom.uniform(key, (STATE_DIM,), minval=-0.6, maxval=1)

    def f(t, y, args):
        x = y / (1 + y)
        return jnp.stack([x[1], -x[0]], axis=-1)

    solver = diffrax.Tsit5()
    dt0 = 0.1
    saveat = diffrax.SaveAt(ts=ts)
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(f), solver, ts[0], ts[-1], dt0, y0, saveat=saveat
    )
    ys = sol.ys
    return ys


def get_random_data(dataset_size, num_timesteps, *, key):
    ts = jnp.linspace(*TIME_SPAN, num_timesteps)
    key = jrandom.split(key, dataset_size)
    ys = jax.vmap(lambda key: _get_random_data(ts, key=key))(key)
    return ts, ys


def dataloader(arrays, batch_size, *, key):
    dataset_size = arrays[0].shape[0]
    assert all(array.shape[0] == dataset_size for array in arrays)
    indices = jnp.arange(dataset_size)
    while True:
        perm = jrandom.permutation(key, indices)
        (key,) = jrandom.split(key, 1)
        start = 0
        end = batch_size
        while end < dataset_size:
            batch_perm = perm[start:end]
            yield tuple(array[batch_perm] for array in arrays)
            start = end
            end = start + batch_size


@eqx.filter_value_and_grad
def grad_loss(model, ti, yi):
    y_pred = jax.vmap(model, in_axes=(None, 0))(ti, yi[:, 0])
    return jnp.mean((yi - y_pred) ** 2)


@eqx.filter_jit
def make_step(ti, yi, model, optim, opt_state):
    loss, grads = grad_loss(model, ti, yi)
    updates, opt_state = optim.update(grads, opt_state)
    model = eqx.apply_updates(model, updates)
    return loss, model, opt_state


def synchronize(tree):
    """Wait for all device arrays at measurement boundaries."""
    for value in jtu.tree_leaves(tree):
        if hasattr(value, "block_until_ready"):
            value.block_until_ready()


def train(args):
    n_observations = int(args.num_timesteps * args.length)
    data_key, model_key, loader_key = jrandom.split(jrandom.PRNGKey(args.seed), 3)
    ts, ys = get_random_data(args.dataset_size, args.num_timesteps, key=data_key)
    ts, ys = ts[:n_observations], ys[:, :n_observations]
    model = NeuralODE(STATE_DIM, args.width_size, args.depth, key=model_key,
                      diffrax_solver=args.diffrax_solver, unroll=args.unroll,
                      solver=args.solver)
    optim = optax.adabelief(args.lr)
    state = optim.init(eqx.filter(model, eqx.is_inexact_array))
    # Data generation and batch scheduling are outside the timed training region.
    batches = [x[0] for _, x in zip(range(args.num_iters),
               dataloader((ys,), args.batch_size, key=loader_key))]
    synchronize((ts, ys, model, state, batches))
    start = time.perf_counter()
    loss, model, state = make_step(ts, batches[0], model, optim, state)
    synchronize((loss, model, state))
    first_seconds = time.perf_counter() - start
    first_loss = float(loss)
    synchronize((ts, model, state, batches))
    start = time.perf_counter()
    losses = []
    for batch in batches[1:]:
        loss, model, state = make_step(ts, batch, model, optim, state)
        losses.append(loss)
    synchronize((losses, model, state))
    subsequent_seconds = time.perf_counter() - start if losses else 0.0
    if not np.isfinite(first_loss) or not np.isfinite(np.asarray(losses)).all():
        raise FloatingPointError("non-finite training loss")
    arrays = jtu.tree_leaves(eqx.filter((model, state), eqx.is_array))
    if not all(np.isfinite(np.asarray(leaf)).all() for leaf in arrays):
        raise FloatingPointError("non-finite final state")
    unroll = None if args.diffrax_solver else model.unroll
    result = dict(
        workload="node", framework="jax", optimizer="adabelief", unroll=unroll, num_iters=args.num_iters,
        num_timesteps=len(ts), integration_steps=len(ts) - 1,
        dataset_size=args.dataset_size, batch_size=args.batch_size,
        width_size=args.width_size, depth=args.depth, seed=args.seed, lr=args.lr,
        first_iteration_seconds=first_seconds, subsequent_iterations=args.num_iters - 1,
        config=vars(args), backend=jax.default_backend(),
        devices=[str(d) for d in jax.devices()], python=sys.executable,
        versions=dict(jax=jax.__version__, jaxlib=jaxlib.__version__,
                      diffrax=diffrax.__version__, equinox=eqx.__version__, optax=optax.__version__),
        dtype=str(ys.dtype), solver=("Bosh3" if args.solver == "ralston" else "Euler")
        if args.diffrax_solver else args.solver,
        implementation="diffrax" if args.diffrax_solver else "gadus",
        observations=len(ts),
        first_time=float(ts[0]), last_time=float(ts[-1]),
        subsequent_seconds=subsequent_seconds,
        total_seconds=first_seconds+subsequent_seconds,
        first_loss=first_loss, final_loss=float(loss), final_state_finite=True,
        timing="first step includes compilation and execution; synchronized, measured, not extrapolated",
    )
    print(json.dumps(result, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--dataset-size', type=int, default=256)
    parser.add_argument('--width-size', type=int, default=64)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--length', type=float, default=1.0)
    parser.add_argument('--num-timesteps', type=int, default=200)
    parser.add_argument('--num-iters', type=int, default=1000)
    parser.add_argument('--unroll', type=int, default=1)
    parser.add_argument('--seed', type=int, default=5678)
    parser.add_argument('--diffrax-solver', action='store_true')
    parser.add_argument('--solver', choices=['euler', 'ralston'], default='euler')
    parser.add_argument('--output', default=None, help='write measured results as JSON')
    args = parser.parse_args(argv)
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('--lr must be finite and positive')
    if args.num_iters < 1:
        parser.error('--num-iters must be positive')
    if args.width_size < 1 or args.depth < 0:
        parser.error('require width-size > 0 and depth >= 0')
    if not 0 < args.batch_size < args.dataset_size:
        parser.error('require 0 < batch-size < dataset-size')
    if not 0 < args.length <= 1:
        parser.error('require 0 < length <= 1')
    observations = int(args.num_timesteps * args.length)
    if observations < 2:
        parser.error('--num-timesteps and --length must retain at least two observations')
    if not 1 <= args.unroll < observations:
        parser.error('require 1 <= unroll < retained observation count')
    return args


def main():
    train(parse_args())


if __name__ == '__main__':
    main()
