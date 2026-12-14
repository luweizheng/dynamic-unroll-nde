"""JAX FBSNN for Black--Scholes--Barenblatt, following Raissi's TF algorithm.

Reference: maziarraissi/FBSNNs commit f0a14d1b03cc17e89642106cf3ebba76ddf6bb0c.
The default size is the historical GADUS size; --reference-config selects the
original TF example's batch, depth, width and integration count (not its 100k
training schedule). Brownian increments are explicit inputs shared across paths.
"""

import time

import jax
import jaxlib
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import optax
import numpy as np

from fbsde_common import parse_args, training_result, write_result


class FNN(eqx.Module):
    mlp: eqx.nn.MLP

    def __init__(self, in_size, out_size, width_size, depth, *, key):
        mlp = eqx.nn.MLP(in_size, out_size, width_size, depth, activation=jnp.sin, key=key)
        # TF reference uses truncated N(0, 2/(fan_in+fan_out)) and zero biases.
        # Matching initialization law is not matching TF/JAX RNG bit sequences.
        layers = []
        for layer, lk in zip(mlp.layers, jr.split(key, len(mlp.layers))):
            fan_out, fan_in = layer.weight.shape
            w = jr.truncated_normal(lk, -2.0, 2.0, layer.weight.shape, dtype=jnp.float32) * jnp.sqrt(
                2.0 / (fan_in + fan_out)
            )
            layer = eqx.tree_at(lambda x: (x.weight, x.bias), layer, (w, jnp.zeros_like(layer.bias)))
            layers.append(layer)
        self.mlp = eqx.tree_at(lambda x: x.layers, mlp, tuple(layers))

    def __call__(self, t, x):
        y, pullback = jax.vjp(lambda v: self.mlp(jnp.concatenate((jnp.reshape(t, (1,)), v))), x)
        return y, pullback(jnp.ones_like(y))[0]


class NeuralFBSDE(eqx.Module):
    unet: FNN

    def __init__(self, dim=100, width_size=64, depth=3, *, key):
        self.unet = FNN(dim + 1, 1, width_size, depth, key=key)

    def solve(self, x0, ts, dw, unroll=1):
        """N increments -> N+1 X/Y/Z observations, including the initial state."""
        y0, z0 = self.unet(ts[0], x0)

        def step(carry, inp):
            x, y, z = carry
            t, tnext, noise = inp
            h = tnext - t
            diffusion = 0.4 * x * noise  # diag(0.4*x) @ dW
            xnext = x + diffusion  # mu = 0
            predicted = (
                y + 0.05 * (y - jnp.sum(x * z, keepdims=True)) * h + jnp.sum(z * diffusion, keepdims=True)
            )
            ynext, znext = self.unet(tnext, xnext)
            return (xnext, ynext, znext), (xnext, ynext, znext, predicted)

        _, (x, y, z, predicted) = jax.lax.scan(step, (x0, y0, z0), (ts[:-1], ts[1:], dw), unroll=unroll)
        return (
            jnp.concatenate((x0[None], x)),
            jnp.concatenate((y0[None], y)),
            jnp.concatenate((z0[None], z)),
            predicted,
        )


def make_batch(key, batch_size, dim, ts):
    x0 = jnp.broadcast_to(jnp.where(jnp.arange(dim) % 2 == 0, 1.0, 0.5), (batch_size, dim))
    dw = jr.normal(key, (batch_size, len(ts) - 1, dim), dtype=jnp.float32)
    return x0, dw * jnp.sqrt(jnp.diff(ts))[None, :, None]


def loss_components(model, x0, ts, dw, unroll=1):
    x, y, z, predicted = jax.vmap(lambda initial, noise: model.solve(initial, ts, noise, unroll))(x0, dw)
    # Same sum (not mean) and same three terms as TF loss_function.
    return jnp.stack(
        (
            jnp.sum((y[:, 1:] - predicted) ** 2),
            jnp.sum((y[:, -1] - jnp.sum(x[:, -1] ** 2, axis=-1, keepdims=True)) ** 2),
            jnp.sum((z[:, -1] - 2 * x[:, -1]) ** 2),
        )
    )


def loss_fn(model, x0, ts, dw, unroll=1):
    return jnp.sum(loss_components(model, x0, ts, dw, unroll))


@eqx.filter_jit
def train_step(model, state, optimizer, x0, ts, dw, unroll=1):
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x0, ts, dw, unroll)
    updates, state = optimizer.update(grads, state)
    return loss, eqx.apply_updates(model, updates), state


def synchronize(tree):
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, 'block_until_ready'):
            leaf.block_until_ready()


def u_exact(t, x, terminal=1.0):
    return jnp.exp((0.05 + 0.4**2) * (terminal - t)) * jnp.sum(x**2, axis=-1, keepdims=True)


def train(args):
    ts = jnp.linspace(args.t0, args.terminal_time, args.num_timesteps + 1, dtype=jnp.float32)
    if not bool(jnp.all(jnp.diff(ts) > 0) & jnp.all(jnp.isfinite(ts))):
        raise ValueError('Expected a finite increasing FP32 time grid')
    model_key, key = jr.split(jr.PRNGKey(args.seed))
    model = NeuralFBSDE(args.dim, args.width_size, args.depth, key=model_key)
    optimizer = optax.adam(args.lr)
    state = optimizer.init(eqx.filter(model, eqx.is_array))
    batches = []
    for _ in range(args.num_iters):
        key, batch_key = jr.split(key)
        batches.append(make_batch(batch_key, args.batch_size, args.dim, ts))
    synchronize((model, state, ts, batches))
    initial, increments = batches[0]
    start = time.perf_counter()
    loss, model, state = train_step(model, state, optimizer, initial, ts, increments, args.unroll)
    synchronize((loss, model, state))
    first = time.perf_counter() - start
    losses = [loss]
    subsequent = 0.0
    if len(batches) > 1:
        start = time.perf_counter()
        for initial, increments in batches[1:]:
            loss, model, state = train_step(model, state, optimizer, initial, ts, increments, args.unroll)
            losses.append(loss)
        synchronize((losses, model, state))
        subsequent = time.perf_counter() - start
    arrays = jax.tree_util.tree_leaves((model, state))
    if not np.isfinite(np.asarray(losses)).all() or not all(
        np.isfinite(np.asarray(value)).all() for value in arrays if hasattr(value, 'dtype')
    ):
        raise FloatingPointError('Nonfinite training loss or final state')
    result = training_result(args, first, subsequent, float(losses[0]), float(losses[-1]))
    result.update(
        framework='jax',
        backend=jax.default_backend(),
        dtype=str(ts.dtype),
        devices=[str(device) for device in jax.devices()],
        versions={module.__name__: module.__version__ for module in (jax, jaxlib, eqx, optax)},
    )
    return result


if __name__ == '__main__':
    args = parse_args()
    write_result(train(args), args.output)
