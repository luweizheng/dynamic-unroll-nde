"""Direct GPU correctness checks; not a performance or convergence benchmark.

The independent reference reuses the model and cubic control interpolation,
but implements integration with a Python loop and explicit control derivatives.
Historical archive-regression checks remain in the original experiment archive.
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
import diffrax
import optax
import jax_neural_cde as ncde


class Reference(ncde.NeuralCDE):
    def solve(self, ts, coeffs, evolving_out=False):
        control = diffrax.CubicInterpolation(ts, coeffs)
        y = self.initial(control.evaluate(ts[0]))
        states = [y]

        def derivative(t, value):
            return self.func(t, value, None) @ control.derivative(t)

        for i in range(len(ts) - 1):
            t, h = ts[i], ts[i + 1] - ts[i]
            a = derivative(t, y)
            if self.solver == 'euler':
                y = y + h * a
            else:
                b = derivative(t + h / 2, y + h * a / 2)
                c = derivative(t + 3 * h / 4, y + 3 * h * b / 4)
                y = y + h * (2 * a / 9 + b / 3 + 4 * c / 9)
            states.append(y)
        return jnp.stack(states) if evolving_out else y


class Field(eqx.Module):
    def __call__(self, t, y, args=None):
        return (t + y).reshape(1, 1)


class Initial(eqx.Module):
    def __call__(self, x):
        return jnp.ones(1)


def arrays(tree):
    return [
        np.asarray(x) for x in jax.tree_util.tree_leaves(tree) if hasattr(x, 'dtype') and hasattr(x, 'shape')
    ]


def flat(tree):
    return np.concatenate([x.reshape(-1) for x in arrays(tree)])


def compare(name, x, y, atol=1e-5, rtol=1e-4):
    # Check leaf shapes before flattening, so broadcasting cannot hide mismatches.
    xs, ys = arrays(x), arrays(y)
    shapes_match = bool(xs) and [a.shape for a in xs] == [a.shape for a in ys]
    result = dict(name=name, passed=False, atol=atol, rtol=rtol, shapes_match=shapes_match)
    if shapes_match:
        a, b = flat(xs).astype(np.float64), flat(ys).astype(np.float64)
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        close = np.isclose(a, b, atol=atol, rtol=rtol)
        result.update(
            passed=finite and bool(close.all()),
            finite=finite,
            failed_elements=int(np.sum(~close)),
            elements=a.size,
            max_abs=float(np.max(np.abs(a - b))) if finite else None,
            relative_l2=float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)) if finite else None,
        )
    return result


@eqx.filter_jit
def observe(model, ts, coeffs):
    def one(t, c):
        control = diffrax.CubicInterpolation(t, c)
        return model.initial(control.evaluate(t[0]))

    return (
        jax.vmap(one)(ts, coeffs),
        jax.vmap(lambda t, c: model.solve(t, c, True))(ts, coeffs),
        jax.vmap(model.solve)(ts, coeffs),
        jax.vmap(model)(ts, coeffs),
    )


@eqx.filter_jit
def step(model, state, batch, optimizer):
    ts, labels, *coeffs = batch
    loss, gradient = ncde.batch_loss(model, ts, labels, coeffs)
    updates, state = optimizer.update(gradient, state)
    return loss, gradient, eqx.apply_updates(model, updates), state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--scale', choices=['small', 'default'], default='default')
    args = parser.parse_args()
    if jax.default_backend() != 'gpu':
        raise RuntimeError('Actual GPU execution is required')
    jax.config.update('jax_enable_x64', False)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    dataset, batch_size, n, hidden, width = (
        (8, 4, 8, 4, 8) if args.scale == 'small' else (256, 32, 100, 16, 128)
    )
    dk, _, mk, lk = jax.random.split(jax.random.PRNGKey(5678), 4)
    ts, coeffs, labels, ds = ncde.get_random_data(dataset, False, key=dk, num_timesteps=n)
    batches = list(
        b
        for _, b in zip(
            range(3), ncde.dataloader((ts, labels) + coeffs, batch_size, key=lk)
        )
    )
    checks = []
    report = dict(
        passed=False,
        scale=args.scale,
        seed=5678,
        dtype=str(ts.dtype),
        dataset=dataset,
        batch=batch_size,
        hidden=hidden,
        width=width,
        depth=2,
        observations=n,
        integration_updates=n - 1,
        training_updates=3,
        learning_rate=0.01,
        first_time=float(ts[0, 0]),
        last_time=float(ts[0, -1]),
        versions={m.__name__: m.__version__ for m in [jax, jaxlib, eqx, diffrax, optax]},
        python=sys.executable,
        devices=[str(d) for d in jax.devices()],
        sources={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(ncde.__file__)]
        },
        data_sha256=hashlib.sha256(flat((ts, coeffs, labels)).tobytes()).hexdigest(),
        checks=checks,
    )

    def check(name, x, y, **kwargs):
        checks.append(compare(name, x, y, **kwargs))

    def save(complete=False):
        report.update(complete=complete, passed=complete and all(c['passed'] for c in checks))
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    paths = [
        ('A', True, 1, ncde.NeuralCDE),
        ('B', False, 1, ncde.NeuralCDE),
        ('C', False, 2, ncde.NeuralCDE),
        ('reference', False, 1, Reference),
    ]
    save()
    for solver in ['euler', 'ralston']:
        outputs = {}
        for label, diff, k, cls in paths:
            print('START', solver, label, flush=True)
            model = cls(ds, hidden, width, 2, mk, k, diff, solver=solver)
            initial_parameters = arrays(model)
            t, _, *c = batches[0]
            observation = tuple(np.asarray(x) for x in observe(model, t, tuple(c)))
            h0, trajectory, end, pred = observation
            if trajectory.shape != (batch_size, n, hidden):
                raise AssertionError('Unexpected trajectory shape')
            check(solver + '/' + label + '/initial_state', trajectory[:, 0], h0, atol=0, rtol=0)
            check(solver + '/' + label + '/end_vs_trajectory', end, trajectory[:, -1])
            optimizer = optax.adam(0.01)
            state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
            training = []
            for b in batches:
                loss, gradient, model, state = step(model, state, b, optimizer)
                training.append(tuple(arrays(x) for x in (loss, gradient, model, state)))
            outputs[label] = (initial_parameters, observation, training)
            raw = dict(
                initial_parameters=flat(initial_parameters),
                initial_hidden=h0,
                trajectory=trajectory,
                endpoint=end,
                prediction=pred,
                times=np.asarray(t),
            )
            for i, values in enumerate(training):
                for name, value in zip(['loss', 'gradient', 'parameters', 'optimizer'], values):
                    raw[f'step{i + 1}_{name}'] = flat(value)
            np.savez(out / (solver + '-' + label + '.npz'), **raw)
            save()
        for left, right in [('A', 'B'), ('B', 'C'), ('B', 'reference')]:
            x, y = outputs[left], outputs[right]
            tag = solver + '/' + left + '-' + right
            check(tag + '/initial_parameters', x[0], y[0], atol=0, rtol=0)
            for i, name in enumerate(['initial_hidden', 'trajectory', 'endpoint', 'prediction']):
                check(tag + '/' + name, x[1][i], y[1][i])
            for i in range(3):
                for j, name in enumerate(['loss', 'gradient', 'parameters', 'optimizer']):
                    check(tag + f'/step{i + 1}/' + name, x[2][i][j], y[2][i][j])
        grid = jnp.array([0.0, 0.01, 0.05, 0.14, 0.3], dtype=jnp.float32)
        control = diffrax.backward_hermite_coefficients(grid, grid[:, None])
        z, expected = 1.0, [1.0]
        for t, h in zip(np.asarray(grid[:-1]), np.diff(np.asarray(grid))):
            a = t + z
            if solver == 'euler':
                z += h * a
            else:
                b = t + h / 2 + z + h * a / 2
                c = t + 3 * h / 4 + z + 3 * h * b / 4
                z += h * (2 * a / 9 + b / 3 + 4 * c / 9)
            expected.append(z)
        for label, diff, k, cls in paths:
            model = cls(1, 1, 8, 2, mk, k, diff, solver=solver)
            model = eqx.tree_at(lambda m: (m.func, m.initial), model, (Field(), Initial()))
            result = eqx.filter_jit(lambda m: m.solve(grid, control, True))(model)
            check(
                solver + '/nonuniform/' + label, result, np.asarray(expected)[:, None], atol=1e-6, rtol=1e-5
            )
        save()
    save(complete=True)
    print('FINISHED', report['passed'], len(checks), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
