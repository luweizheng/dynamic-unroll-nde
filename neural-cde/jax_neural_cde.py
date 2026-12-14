import math
import diffrax
import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jrandom
import jax.scipy as jsp
import jaxlib
import numpy as np
import optax

from ncde_common import measure, parse_args, training_result, write_result


def dataloader(arrays, batch_size, *, key):
    size = len(arrays[0])
    while True:
        indices = jax.random.permutation(key, jnp.arange(size))
        key = jax.random.split(key, 1)[0]
        for start in range(0, size - batch_size, batch_size):
            yield tuple(array[indices[start : start + batch_size]] for array in arrays)


def synchronize(tree):
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, 'block_until_ready'):
            leaf.block_until_ready()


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

    def __init__(
        self,
        data_size,
        hidden_size,
        width_size,
        depth,
        key,
        unroll,
        diffrax_solver=False,
        solver='ralston',
        **kwargs,
    ):
        super().__init__(**kwargs)
        ikey, fkey, lkey = jrandom.split(key, 3)
        self.initial = eqx.nn.MLP(data_size, hidden_size, width_size, depth, key=ikey)
        self.func = Func(data_size, hidden_size, width_size, depth, key=fkey)
        self.linear = eqx.nn.Linear(hidden_size, 1, key=lkey)
        self.unroll = unroll
        self.diffrax_solver = diffrax_solver
        if solver not in ('euler', 'ralston') or unroll < 1:
            raise ValueError('solver must be euler/ralston and unroll must be positive')
        self.solver = solver

    def solve(self, ts, coeffs, evolving_out=False):
        """Integrate each observation interval; classification needs only the end state."""
        control = diffrax.CubicInterpolation(ts, coeffs)
        term = diffrax.ControlTerm(self.func, control).to_ode()
        y0 = self.initial(control.evaluate(ts[0]))
        if self.diffrax_solver:
            solution = diffrax.diffeqsolve(
                term,
                diffrax.Euler() if self.solver == 'euler' else diffrax.Bosh3(),
                ts[0],
                ts[-1],
                None,
                y0,
                stepsize_controller=diffrax.StepTo(ts=ts),
                saveat=diffrax.SaveAt(ts=ts) if evolving_out else diffrax.SaveAt(t1=True),
                max_steps=len(ts) - 1,
            )
            return solution.ys if evolving_out else solution.ys[0]

        def step(y, interval):
            t0, dt = interval
            # vf is the derivative: vf_prod(..., control=dt) would already multiply by dt.
            k1 = term.vf(t0, y, None)
            if self.solver == 'euler':
                yn = y + dt * k1
            else:
                k2 = term.vf(t0 + dt * 0.5, y + dt * 0.5 * k1, None)
                k3 = term.vf(t0 + dt * 0.75, y + dt * 0.75 * k2, None)
                yn = y + dt * (2 / 9 * k1 + 1 / 3 * k2 + 4 / 9 * k3)
            return yn, yn if evolving_out else None

        yn, ys = jax.lax.scan(step, y0, (ts[:-1], jnp.diff(ts)), unroll=self.unroll)
        return jnp.concatenate([y0[None], ys], axis=0) if evolving_out else yn

    def logits(self, ts, coeffs, evolving_out=False):
        ys = self.solve(ts, coeffs, evolving_out=evolving_out)
        if evolving_out:
            return jax.vmap(self.linear)(ys)[:, 0]
        return self.linear(ys)[0]

    def __call__(self, ts, coeffs, evolving_out=False):
        return jnn.sigmoid(self.logits(ts, coeffs, evolving_out))


def get_random_data(dataset_size, add_noise, *, key, num_timesteps=100):
    theta_key, noise_key = jrandom.split(key, 2)
    length = num_timesteps
    theta = jrandom.uniform(theta_key, (dataset_size,), minval=0, maxval=2 * math.pi)
    y0 = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=-1)
    ts = jnp.broadcast_to(jnp.linspace(0, 4 * math.pi, length), (dataset_size, length))
    matrix = jnp.array([[-0.3, 2], [-2, -0.3]])
    ys = jax.vmap(lambda y0i, ti: jax.vmap(lambda tij: jsp.linalg.expm(tij * matrix) @ y0i)(ti))(y0, ts)
    ys = jnp.concatenate([ts[:, :, None], ys], axis=-1)  # time is a channel
    ys = ys.at[: dataset_size // 2, :, 1].multiply(-1)
    if add_noise:
        ys = ys + jrandom.normal(noise_key, ys.shape) * 0.1
    coeffs = jax.vmap(diffrax.backward_hermite_coefficients)(ts, ys)
    labels = jnp.zeros((dataset_size,))
    labels = labels.at[: dataset_size // 2].set(1.0)
    _, _, data_size = ys.shape
    return ts, coeffs, labels, data_size


def binary_cross_entropy(logits, labels):
    return jnp.mean(jnn.softplus(jnp.where(labels == 1, -logits, logits)))


@eqx.filter_value_and_grad
def batch_loss(model, ts, labels, coeffs):
    return binary_cross_entropy(jax.vmap(model.logits)(ts, coeffs), labels)


@eqx.filter_jit
def make_step(model, state, ts, labels, coeffs, optimizer):
    loss, grads = batch_loss(model, ts, labels, coeffs)
    updates, state = optimizer.update(grads, state)
    return loss, eqx.apply_updates(model, updates), state


@eqx.filter_jit
def evaluate(model, ts, labels, coeffs):
    logits = jax.vmap(model.logits)(ts, coeffs)
    return binary_cross_entropy(logits, labels), jnp.mean((logits > 0) == (labels == 1))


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
    data_key, test_key, model_key, loader_key = jrandom.split(jrandom.PRNGKey(args.seed), 4)
    ts, coeffs, labels, data_size = get_random_data(
        args.dataset_size, args.add_noise, key=data_key, num_timesteps=args.num_timesteps
    )
    validate_data(ts, (*coeffs, labels))
    model = NeuralCDE(
        data_size,
        args.hidden_size,
        args.width_size,
        args.depth,
        key=model_key,
        unroll=args.unroll,
        diffrax_solver=args.diffrax_solver,
        solver=args.solver,
    )
    loader = dataloader((ts, labels, *coeffs), args.batch_size, key=loader_key)
    batches = [
        (times, target, tuple(parts)) for _, (times, target, *parts) in zip(range(args.num_iters), loader)
    ]
    result, model = run_training(args, model, batches)
    ts, coeffs, labels, _ = get_random_data(
        args.dataset_size, args.add_noise, key=test_key, num_timesteps=args.num_timesteps
    )
    loss, accuracy = evaluate(model, ts, labels, coeffs)
    result.update(test_loss=float(loss), test_accuracy=float(accuracy))
    return result


if __name__ == '__main__':
    args = parse_args('jax')
    write_jax_result(args, train(args))
