import diffrax
import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jrandom
import jaxlib
import numpy as np
import optax

from lode_common import measure, parse_args, training_result, write_result


def dataloader(arrays, batch_size, *, key):
    size = len(arrays[0])
    while True:
        indices = jax.random.permutation(key, jnp.arange(size))
        key = jax.random.split(key, 1)[0]
        for start in range(0, size - batch_size + 1, batch_size):
            yield tuple(array[indices[start : start + batch_size]] for array in arrays)


def synchronize(tree):
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, 'block_until_ready'):
            leaf.block_until_ready()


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
        self,
        *,
        data_size,
        hidden_size,
        latent_size,
        width_size,
        depth,
        key,
        diffrax_solver=False,
        unroll=1,
        solver='ralston',
        **kwargs,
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

        self.hidden_to_latent = eqx.nn.Linear(hidden_size, 2 * latent_size, key=hlkey)
        self.latent_to_hidden = eqx.nn.MLP(
            latent_size, hidden_size, width_size=width_size, depth=depth, key=lhkey
        )
        self.hidden_to_data = eqx.nn.Linear(hidden_size, data_size, key=hdkey)

        self.hidden_size = hidden_size
        self.latent_size = latent_size

        self.diffrax_solver = diffrax_solver
        if solver not in ('euler', 'ralston') or not isinstance(unroll, int) or unroll < 1:
            raise ValueError('Expected euler/ralston and positive integer unroll')
        self.unroll = unroll
        self.solver = solver

    # Encoder of the VAE

    def _latent(self, ts, ys, noise):
        data = jnp.concatenate([ts[:, None], ys], axis=1)
        hidden = jnp.zeros((self.hidden_size,))
        for data_i in reversed(data):
            hidden = self.rnn_cell(data_i, hidden)
        context = self.hidden_to_latent(hidden)
        mean, logstd = context[: self.latent_size], context[self.latent_size :]
        std = jnp.exp(logstd)
        latent = mean + noise * std
        return latent, mean, std

    def ralston_step_fn(self, carry):
        index, time, delta, state = carry
        k1 = self.func(time, state)
        k2 = self.func(time + 0.5 * delta, state + 0.5 * delta * k1)
        k3 = self.func(time + 0.75 * delta, state + 0.75 * delta * k2)
        updated = state + delta * (2 / 9 * k1 + 1 / 3 * k2 + 4 / 9 * k3)
        return (index + 1, time + delta, delta, updated), updated

    def euler_step_fn(self, carry):
        index, time, delta, state = carry
        updated = state + delta * self.func(time, state)
        return (index + 1, time + delta, delta, updated), updated

    def _integrate(self, ts, y0):
        """States at every prescribed observation time, including the initial state.

        ts must be strictly increasing; intervals need not be uniform.
        """
        if ts.ndim != 1 or len(ts) < 2:
            raise ValueError('ts must contain at least two observation times')
        if self.diffrax_solver:
            sol = diffrax.diffeqsolve(
                diffrax.ODETerm(self.func),
                diffrax.Euler() if self.solver == 'euler' else diffrax.Bosh3(),
                t0=ts[0],
                t1=ts[-1],
                dt0=None,
                y0=y0,
                stepsize_controller=diffrax.StepTo(ts=ts),
                saveat=diffrax.SaveAt(ts=ts),
                adjoint=diffrax.RecursiveCheckpointAdjoint(),
                max_steps=len(ts) - 1,
            )
            return sol.ys

        def step(y, interval):
            t, dt = interval
            fn = self.euler_step_fn if self.solver == 'euler' else self.ralston_step_fn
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
        variational_loss = 0.5 * jnp.sum(mean**2 + std**2 - 2 * jnp.log(std) - 1)
        return reconstruction_loss + variational_loss

    # Run both encoder and decoder during training.
    def train(self, ts, ys, noise):
        latent, mean, std = self._latent(ts, ys, noise)
        pred_ys = self._sample(ts, latent)
        return self._loss(ys, pred_ys, mean, std)

    # Run just the decoder during inference.
    def sample(self, ts, *, key):
        latent = jrandom.normal(key, (self.latent_size,))
        return self._sample(ts, latent)


def observation_times(dataset_size, num_timesteps, *, key):
    _, end_key, time_key = jrandom.split(key, 3)
    ends = 2 + jrandom.uniform(end_key, (dataset_size,))
    times = jnp.sort(jrandom.uniform(time_key, (dataset_size, num_timesteps)) * ends[:, None])
    for retry in range(8):
        repeated = jnp.any(jnp.diff(times) <= 0, axis=1)
        if not bool(jnp.any(repeated)):
            return times
        samples = jrandom.uniform(jrandom.fold_in(time_key, retry), times[repeated].shape)
        times = times.at[repeated].set(jnp.sort(samples * ends[repeated, None]))
    if not bool(jnp.all(jnp.diff(times) > 0)):
        raise ValueError('Could not sample distinct FP32 observation times')
    return times


def get_random_data(dataset_size, num_timesteps, *, key):
    y0 = jrandom.normal(jrandom.split(key, 3)[0], (dataset_size, 2))
    ts = observation_times(dataset_size, num_timesteps, key=key)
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


def latent_noise(key, batch_size, latent_size):
    keys = jrandom.split(key, batch_size)
    return jax.vmap(lambda sample_key: jrandom.normal(sample_key, (latent_size,)))(keys)


@eqx.filter_value_and_grad
def batch_loss(model, ts, ys, noise):
    return jnp.mean(jax.vmap(model.train)(ts, ys, noise))


@eqx.filter_jit
def make_step(model, state, ts, ys, noise, optimizer):
    loss, grads = batch_loss(model, ts, ys, noise)
    updates, state = optimizer.update(grads, state)
    return loss, eqx.apply_updates(model, updates), state


def run_training(args, model, batches):
    optimizer = optax.adam(args.lr)
    state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    def step(current, batch):
        loss, updated, opt_state = make_step(*current, *batch, optimizer)
        return loss, (updated, opt_state)

    first, subsequent, losses, final = measure(step, batches, (model, state), synchronize)
    values = np.asarray(losses)
    arrays = jax.tree_util.tree_leaves(eqx.filter(final, eqx.is_array))
    if not np.isfinite(values).all() or not all(np.isfinite(np.asarray(leaf)).all() for leaf in arrays):
        raise FloatingPointError('Nonfinite training loss or final state')
    return training_result(args, first, subsequent, values.tolist()), final[0]


def validate_data(times, arrays):
    if times.dtype != jnp.float32 or not bool(jnp.all(jnp.diff(times) > 0)):
        raise ValueError('Expected increasing FP32 observation times')
    if not all(bool(jnp.all(jnp.isfinite(array))) for array in (times, *arrays)):
        raise ValueError('Nonfinite input data')


def write_jax_result(args, result):
    write_result(
        args,
        result,
        framework='jax',
        backend=jax.default_backend(),
        devices=[str(device) for device in jax.devices()],
        versions={module.__name__: module.__version__ for module in (jax, jaxlib, eqx, diffrax, optax)},
    )


def train(args):
    data_key, model_key, loader_key, train_key, _ = jrandom.split(jrandom.PRNGKey(args.seed), 5)
    ts, ys = get_random_data(args.dataset_size, args.num_timesteps, key=data_key)
    validate_data(ts, (ys,))
    model = LatentODE(
        data_size=ys.shape[-1],
        hidden_size=args.hidden_size,
        latent_size=args.latent_size,
        width_size=args.width_size,
        depth=args.depth,
        key=model_key,
        solver=args.solver,
        unroll=args.unroll,
        diffrax_solver=args.diffrax_solver,
    )
    loader = dataloader((ts, ys), args.batch_size, key=loader_key)
    batches = []
    for _, batch in zip(range(args.num_iters), loader):
        batches.append((*batch, latent_noise(train_key, args.batch_size, args.latent_size)))
        train_key = jrandom.split(train_key, 1)[0]
    result, _ = run_training(args, model, batches)
    return result


if __name__ == '__main__':
    args = parse_args('jax')
    write_jax_result(args, train(args))
