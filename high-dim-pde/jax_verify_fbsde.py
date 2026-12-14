"""GPU checks against a JAX translation of the original TF FBSNN loop.

This is not a TensorFlow execution or a long-run PDE-convergence benchmark.
The reference uses explicit diagonal matrices, manual sine-MLP evaluation,
a Python loop, and independent loss accumulation.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import jaxlib
import equinox as eqx
import optax
import jax_fbsde as fbs
from fbsde_common import SCALES


def reference_net(model, t, x):
    def value(v):
        h = jnp.concatenate((jnp.reshape(t, (1,)), v))
        for layer in model.unet.mlp.layers[:-1]:
            h = jnp.sin(layer.weight @ h + layer.bias)
        last = model.unet.mlp.layers[-1]
        return (last.weight @ h + last.bias)[0]

    y, z = jax.value_and_grad(value)(x)
    return y[None], z


@eqx.filter_jit
def reference_step(model, x, y, z, t, tn, dw):
    sigma = 0.4 * jnp.diag(x)
    dx = sigma @ dw
    xn = x + jnp.zeros_like(x) * (tn - t) + dx
    yn_tilde = y + 0.05 * (y - jnp.sum(x * z, keepdims=True)) * (tn - t) + jnp.sum(z * dx, keepdims=True)
    yn, zn = reference_net(model, tn, xn)
    return xn, yn, zn, yn_tilde


def reference_solve(model, initial, ts, noise):
    x = initial
    y, z = reference_net(model, ts[0], x)
    xs, ys, zs, preds = [x], [y], [z], []
    for i in range(len(ts) - 1):
        x, y, z, pred = reference_step(model, x, y, z, ts[i], ts[i + 1], noise[i])
        xs.append(x)
        ys.append(y)
        zs.append(z)
        preds.append(pred)
    return tuple(jnp.stack(v) for v in (xs, ys, zs, preds))


def reference_components(model, x0, ts, dw):
    x, y, z, predicted = jax.vmap(lambda initial, noise: reference_solve(model, initial, ts, noise))(x0, dw)
    residual = jnp.array(0.0, dtype=x.dtype)
    for i in range(len(ts) - 1):
        residual = residual + jnp.sum(jnp.square(y[:, i + 1] - predicted[:, i]))
    terminal = jax.vmap(lambda v: jnp.sum(v * v))(x[:, -1])[:, None]
    terminal_gradient = jax.vmap(jax.grad(lambda v: jnp.sum(v * v)))(x[:, -1])
    return jnp.stack(
        (residual, jnp.sum((y[:, -1] - terminal) ** 2), jnp.sum((z[:, -1] - terminal_gradient) ** 2))
    )


def arrays(tree):
    return [np.asarray(a) for a in jax.tree_util.tree_leaves(tree) if hasattr(a, 'dtype')]


def compare(name, a, b):
    aa, bb = arrays(a), arrays(b)
    shapes = [x.shape for x in aa] == [x.shape for x in bb]
    a, b = (np.concatenate([x.ravel() for x in v]).astype(np.float64) for v in (aa, bb))
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    close = np.isclose(a, b, atol=1e-5, rtol=1e-4) if shapes else np.array([False])
    return dict(
        name=name,
        passed=shapes and finite and bool(close.all()),
        shapes_match=shapes,
        finite=finite,
        atol=1e-5,
        rtol=1e-4,
        max_abs=float(np.max(np.abs(a - b))) if shapes and finite else None,
        relative_l2=(
            float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)) if shapes and finite else None
        ),
        failed_elements=int(np.sum(~close)),
    )


@eqx.filter_jit
def scan_observe(model, x0, ts, dw, k):
    return jax.vmap(lambda x, w: model.solve(x, ts, w, k))(x0, dw)


@eqx.filter_jit
def scan_gradient(model, x0, ts, dw, k):
    return eqx.filter_value_and_grad(fbs.loss_fn)(model, x0, ts, dw, k)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scale', choices=SCALES, default='small')
    p.add_argument('--output-dir', type=Path, default=Path('results/verify-jax'))
    args = p.parse_args()
    if jax.default_backend() != 'gpu':
        raise RuntimeError('GPU execution is required')
    jax.config.update('jax_enable_x64', False)
    batch, dim, width, depth, n = SCALES[args.scale]
    # Small case additionally exercises nonzero t0, nonuniform grid, N % k != 0.
    ts = (
        jnp.linspace(0.0, 1.0, n + 1) ** 1.3 + 0.2 if args.scale == 'small' else jnp.linspace(0.0, 1.0, n + 1)
    ).astype(jnp.float32)
    mk, bk = jax.random.split(jax.random.PRNGKey(5678))
    model = fbs.NeuralFBSDE(dim, width, depth, key=mk)
    batches = [fbs.make_batch(jax.random.fold_in(bk, i), batch, dim, ts) for i in range(3)]
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        passed=False,
        scale=args.scale,
        batch=batch,
        dim=dim,
        width=width,
        depth=depth,
        activation='sin',
        observations=n + 1,
        integration_updates=n,
        training_updates=3,
        t0=float(ts[0]),
        terminal=float(ts[-1]),
        seed=5678,
        dtype=str(ts.dtype),
        python=sys.executable,
        devices=[str(d) for d in jax.devices()],
        versions={m.__name__: m.__version__ for m in [jax, jaxlib, eqx, optax]},
        reference='JAX translation of TF FBSNN f0a14d1b03cc17e89642106cf3ebba76ddf6bb0c; TF not executed',
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(fbs.__file__)]
        },
        checks=[],
    )

    def check(name, a, b):
        c = compare(name, a, b)
        report['checks'].append(c)
        (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(c), flush=True)

    x0, dw = batches[0]
    np.savez_compressed(
        out / 'inputs.npz',
        ts=np.asarray(ts),
        x0=np.asarray(x0),
        **{'dw' + str(i): np.asarray(b[1]) for i, b in enumerate(batches)},
        **{'param' + str(i): a for i, a in enumerate(arrays(model))},
    )
    ref = jax.vmap(lambda x, w: reference_solve(model, x, ts, w))(x0, dw)
    np.savez_compressed(
        out / 'reference_trajectory.npz', **dict(zip(['x', 'y', 'z', 'predicted'], arrays(ref)))
    )
    base = scan_observe(model, x0, ts, dw, 1)
    for k in [1, 2]:
        val = scan_observe(model, x0, ts, dw, k)
        for name, a, b in zip(['x', 'y', 'z', 'predicted'], val, ref):
            check(f'k{k}/{name}/reference', a, b)
        check(f'k{k}/trajectory/k1', val, base)
        check(
            f'k{k}/loss_components',
            fbs.loss_components(model, x0, ts, dw, k),
            reference_components(model, x0, ts, dw),
        )
        check(f'k{k}/initial_x', val[0][:, 0], x0)
        np.savez_compressed(
            out / f'k{k}_trajectory.npz', **dict(zip(['x', 'y', 'z', 'predicted'], arrays(val)))
        )
    # Closed-form discrete forward recurrence independently tests all X states.
    discrete = x0[:, None, :] * jnp.concatenate(
        (jnp.ones((batch, 1, dim)), jnp.cumprod(1 + 0.4 * dw, axis=1)), axis=1
    )
    check('forward_discrete_product', base[0], discrete)
    check(
        'terminal_analytic_boundary',
        fbs.u_exact(ts[-1], base[0][:, -1], terminal=ts[-1]),
        jnp.sum(base[0][:, -1] ** 2, axis=-1, keepdims=True),
    )
    optimizer = optax.adam(1e-3)
    models = [model, model, model]
    states = [optimizer.init(eqx.filter(m, eqx.is_array)) for m in models]
    for step, (x0, dw) in enumerate(batches):
        loss0, grad0 = eqx.filter_value_and_grad(lambda m: jnp.sum(reference_components(m, x0, ts, dw)))(
            models[0]
        )
        losses = [loss0]
        grads = [grad0]
        for k in [1, 2]:
            loss, gradient = scan_gradient(models[k], x0, ts, dw, k)
            losses.append(loss)
            grads.append(gradient)
            check(f'update{step+1}/k{k}/loss', loss, loss0)
            check(f'update{step+1}/k{k}/gradient', gradient, grad0)
        production = [fbs.train_step(models[k], states[k], optimizer, x0, ts, dw, k) for k in [1, 2]]
        for index in range(3):
            updates, states[index] = optimizer.update(grads[index], states[index])
            models[index] = eqx.apply_updates(models[index], updates)
        for k in [1, 2]:
            check(f'update{step+1}/k{k}/parameters', models[k], models[0])
            check(f'update{step+1}/k{k}/adam', states[k], states[0])
        check(f'update{step+1}/k2/k1_parameters', models[2], models[1])
        for k in [1, 2]:
            loss, updated, state = production[k - 1]
            check(
                f'update{step+1}/k{k}/production_step',
                (loss, updated, state),
                (losses[k], models[k], states[k]),
            )
    report['passed'] = all(c['passed'] for c in report['checks'])
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('PASS' if report['passed'] else 'FAIL', flush=True)
    sys.exit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
