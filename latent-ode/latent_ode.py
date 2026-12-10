import time
import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jrandom

import diffrax
import equinox as eqx
import optax

matplotlib.rcParams.update({"font.size": 30})

_one_third = 1 / 3
_two_thirds = 2 / 3
_one_sixth = 1 / 6


class Func(eqx.Module):
    scale: jnp.ndarray
    mlp: eqx.nn.MLP

    def __call__(self, t, y, args=None):
        return self.scale * self.mlp(y)


class LatentODE(eqx.Module):
    func: Func
    rnn_cell: eqx.nn.GRUCell

    hidden_to_latent: eqx.nn.Linear
    latent_to_hidden: eqx.nn.MLP
    hidden_to_data: eqx.nn.Linear

    hidden_size: int
    latent_size: int

    diffrax_solver: bool
    unroll: int
    solver: str

    def __init__(
        self, *, data_size, hidden_size, latent_size, width_size, depth, key, diffrax_solver=False, unroll=1, solver="ralston", **kwargs
    ):
        super().__init__(**kwargs)

        mkey, gkey, hlkey, lhkey, hdkey = jrandom.split(key, 5)

        scale = jnp.ones(())
        mlp = eqx.nn.MLP(
            in_size=hidden_size,
            out_size=hidden_size,
            width_size=width_size,
            depth=depth,
            activation=jnn.softplus,
            final_activation=jnn.tanh,
            key=mkey,
        )
        self.func = Func(scale, mlp)
        self.rnn_cell = eqx.nn.GRUCell(data_size + 1, hidden_size, key=gkey)

        self.hidden_to_latent = eqx.nn.Linear(
            hidden_size, 2 * latent_size, key=hlkey)
        self.latent_to_hidden = eqx.nn.MLP(
            latent_size, hidden_size, width_size=width_size, depth=depth, key=lhkey
        )
        self.hidden_to_data = eqx.nn.Linear(hidden_size, data_size, key=hdkey)

        self.hidden_size = hidden_size
        self.latent_size = latent_size

        self.diffrax_solver = diffrax_solver
        if solver not in ("euler", "ralston") or not isinstance(unroll, int) or unroll < 1:
            raise ValueError("Expected euler/ralston and positive integer unroll")
        self.unroll = unroll
        self.solver = solver
    # Encoder of the VAE

    def _latent(self, ts, ys, key):
        data = jnp.concatenate([ts[:, None], ys], axis=1)
        hidden = jnp.zeros((self.hidden_size,))
        for data_i in reversed(data):
            hidden = self.rnn_cell(data_i, hidden)
        context = self.hidden_to_latent(hidden)
        mean, logstd = context[: self.latent_size], context[self.latent_size:]
        std = jnp.exp(logstd)
        latent = mean + jrandom.normal(key, (self.latent_size,)) * std
        return latent, mean, std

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
        y1 = (k1 + 2 * (k2 + k3) + k4) * dt * _one_sixth + y0
        carry = (i+1, t1, dt, y1)
        return (carry, y1)

    def rk4_alt_step_fn(self, carry):
        (i, t0, dt, y0) = carry
        t1 = t0 + dt
        k1 = self.func(t0, y0, args=None)
        k2 = self.func(t0 + dt * _one_third, y0 +
                       dt * k1 * _one_third, args=None)
        k3 = self.func(t0 + dt * _two_thirds, y0 + dt * (k2 - k1 * _one_third))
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

    def _integrate(self, ts, y0):
        """States at every prescribed observation time, including the initial state.

        ts must be strictly increasing; intervals need not be uniform.
        """
        if ts.ndim != 1 or len(ts) < 2:
            raise ValueError("ts must contain at least two observation times")
        if self.diffrax_solver:
            sol = diffrax.diffeqsolve(
                diffrax.ODETerm(self.func),
                diffrax.Euler() if self.solver == "euler" else diffrax.Bosh3(),
                t0=ts[0], t1=ts[-1], dt0=None, y0=y0,
                stepsize_controller=diffrax.StepTo(ts=ts),
                saveat=diffrax.SaveAt(ts=ts),
                adjoint=diffrax.RecursiveCheckpointAdjoint(),
                max_steps=len(ts) - 1,
            )
            return sol.ys

        def step(y, interval):
            t, dt = interval
            fn = self.euler_step_fn if self.solver == "euler" else self.ralston_step_fn
            _, next_y = fn((0, t, dt, y))
            return next_y, next_y

        _, ys = jax.lax.scan(step, y0, (ts[:-1], jnp.diff(ts)), unroll=self.unroll)
        return jnp.concatenate([y0[None, :], ys], axis=0)

    # Decoder of the VAE
    def _sample(self, ts, latent):
        ys = self._integrate(ts, self.latent_to_hidden(latent))
        return jax.vmap(self.hidden_to_data)(ys)

    @staticmethod
    def _loss(ys, pred_ys, mean, std):
        # -log p_θ with Gaussian p_θ
        reconstruction_loss = 0.5 * jnp.sum((ys - pred_ys) ** 2)
        # KL(N(mean, std^2) || N(0, 1))
        variational_loss = 0.5 * \
            jnp.sum(mean**2 + std**2 - 2 * jnp.log(std) - 1)
        return reconstruction_loss + variational_loss

    # Run both encoder and decoder during training.
    def train(self, ts, ys, *, key):
        latent, mean, std = self._latent(ts, ys, key)
        pred_ys = self._sample(ts, latent)
        return self._loss(ys, pred_ys, mean, std)

    # Run just the decoder during inference.
    def sample(self, ts, *, key):
        latent = jrandom.normal(key, (self.latent_size,))
        return self._sample(ts, latent)


def get_data(dataset_size, num_timesteps, *, key):
    ykey, tkey1, tkey2 = jrandom.split(key, 3)

    y0 = jrandom.normal(ykey, (dataset_size, 2))

    t0 = 0
    t1 = 2 + jrandom.uniform(tkey1, (dataset_size,))
    ts = jrandom.uniform(tkey2, (dataset_size, num_timesteps)
                         ) * (t1[:, None] - t0) + t0
    ts = jnp.sort(ts)
    dt0 = 0.1

    def func(t, y, args):
        return jnp.array([[-0.1, 1.3], [-1, -0.1]]) @ y

    def solve(ts, y0):
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(func),
            diffrax.Tsit5(),
            ts[0],
            ts[-1],
            dt0,
            y0,
            saveat=diffrax.SaveAt(ts=ts),
        )
        return sol.ys

    ys = jax.vmap(solve)(ts, y0)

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
        while start < dataset_size:
            batch_perm = perm[start:end]
            yield tuple(array[batch_perm] for array in arrays)
            start = end
            end = start + batch_size


def synchronize(tree):
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


@eqx.filter_value_and_grad
def batch_loss(model, ts, ys, key):
    keys = jrandom.split(key, ts.shape[0])
    return jnp.mean(jax.vmap(model.train)(ts, ys, key=keys))


@eqx.filter_jit
def make_step(model, opt_state, ts, ys, key, optim):
    value, grads = batch_loss(model, ts, ys, key)
    updates, opt_state = optim.update(grads, opt_state)
    model = eqx.apply_updates(model, updates)
    return value, model, opt_state, jrandom.split(key, 1)[0]


def train(args):
    key = jrandom.PRNGKey(args.seed)
    data_key, model_key, loader_key, train_key, sample_key = jrandom.split(
        key, 5)

    ts, ys = get_data(args.dataset_size, args.num_timesteps, key=data_key)

    model = LatentODE(
        data_size=ys.shape[-1],
        hidden_size=args.hidden_size,
        latent_size=args.latent_size,
        width_size=args.width_size,
        depth=args.depth,
        key=model_key,
        diffrax_solver=args.diffrax_solver,
        unroll=args.unroll,
        solver=args.solver
    )

    optim = optax.adam(args.lr)
    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    # Plot results
    if args.plot:
        num_plots = 1 + (args.num_iters - 1) // args.save_every
        if ((args.num_iters - 1) % args.save_every) != 0:
            num_plots += 1
        fig, axs = plt.subplots(1, num_plots, figsize=(num_plots * 8, 8))
        axs = np.atleast_1d(axs)
        axs[0].set_ylabel("x")
        axs = iter(axs)

    synchronize((ts, ys, model, opt_state))
    first_step_seconds = None
    subsequent_seconds = 0.0
    losses = []
    for step, (ts_i, ys_i) in zip(
        range(args.num_iters), dataloader(
            (ts, ys), args.batch_size, key=loader_key)
    ):
        synchronize((model, opt_state, ts_i, ys_i, train_key))
        cal_start = time.perf_counter()
        value, model, opt_state, train_key = make_step(
            model, opt_state, ts_i, ys_i, train_key, optim
        )
        synchronize((value, model, opt_state, train_key))
        elapsed = time.perf_counter() - cal_start
        if step == 0:
            first_step_seconds = elapsed
        else:
            subsequent_seconds += elapsed
        losses.append(float(value))
        if (step % args.print_every) == 0 or step == args.num_iters - 1:
            print(
                f"Step: {step}, Loss: {value}, Computation time: {elapsed}")
        
        if args.plot:
            if (step % args.save_every) == 0 or step == args.num_iters - 1:
                ax = next(axs)
                sample_t = jnp.linspace(0, 12, 300)
                sample_y = model.sample(sample_t, key=sample_key)
                sample_t = np.asarray(sample_t)
                sample_y = np.asarray(sample_y)
                ax.plot(sample_t, sample_y[:, 0])
                ax.plot(sample_t, sample_y[:, 1])
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlabel("t")
                
    if args.plot:
        plt.savefig("latent_ode.png")
        plt.show()

    result = dict(config=vars(args), backend=jax.default_backend(),
                  devices=[str(d) for d in jax.devices()],
                  dtype=str(ys.dtype), observations=args.num_timesteps,
                  integration_updates=args.num_timesteps - 1,
                  implementation='diffrax' if args.diffrax_solver else 'gadus',
                  actual_unroll=None if args.diffrax_solver else args.unroll,
                  first_loss=losses[0], final_loss=losses[-1],
                  first_step_seconds=first_step_seconds,
                  subsequent_seconds=subsequent_seconds,
                  subsequent_steps=args.num_iters - 1,
                  total_seconds=first_step_seconds + subsequent_seconds,
                  losses=losses)
    if args.print_time_use:
        print(json.dumps(result))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--dataset-size', type=int, default=10000)
    parser.add_argument('--hidden-size', type=int, default=16)
    parser.add_argument('--width-size', type=int, default=16)
    parser.add_argument('--latent-size', type=int, default=16)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--num-timesteps', type=int, default=20)
    parser.add_argument('--num-iters', type=int, default=1000)
    parser.add_argument('--unroll', type=int, default=1)
    parser.add_argument('--seed', type=int, default=5678)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--save-every', type=int, default=250)
    parser.add_argument('--print-every', type=int, default=200)
    parser.add_argument('--diffrax-solver', action='store_true')
    parser.add_argument('--print-time-use', action='store_true')

    parser.add_argument('--solver', choices=['euler', 'ralston'], default='ralston')
    parser.add_argument('--output')
    args = parser.parse_args()
    if min(args.num_iters, args.batch_size, args.dataset_size, args.unroll, args.print_every, args.save_every) < 1 or args.num_timesteps < 2:
        parser.error("Positive counts and at least two observation times are required")

    train(args)


if __name__ == "__main__":
    main()
