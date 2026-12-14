"""GPU correctness regression, including an independent Python-loop integrator."""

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
import jax_latent_ode as lode


class Reference(lode.LatentODE):
    def _integrate(self, ts, y0):
        states = [y0]
        y = y0
        for i in range(len(ts) - 1):
            t, h = ts[i], ts[i + 1] - ts[i]
            a = self.func(t, y, None)
            if self.solver == 'euler':
                y = y + h * a
            else:
                b = self.func(t + h / 2, y + h * a / 2, None)
                c = self.func(t + 3 * h / 4, y + 3 * h * b / 4, None)
                y = y + h * (2 * a / 9 + b / 3 + 4 * c / 9)
            states.append(y)
        return jnp.stack(states)


class TimeField(eqx.Module):
    def __call__(self, t, y, args=None):
        return t + y


def flat(tree):
    leaves = [x for x in jax.tree_util.tree_leaves(tree) if hasattr(x, 'dtype') and hasattr(x, 'shape')]
    return np.concatenate([np.asarray(x).reshape(-1) for x in leaves])


def digest(tree):
    return hashlib.sha256(flat(tree).tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', required=True)
    p.add_argument('--scale', choices=['small', 'default'], default='small')
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if jax.default_backend() != 'gpu':
        raise RuntimeError('GPU execution is required')
    jax.config.update('jax_enable_x64', False)
    records = []

    def compare(name, x, y):
        x, y = flat(x), flat(y)
        passed = bool(
            np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(x, y, atol=1e-5, rtol=1e-4)
        )
        records.append(
            dict(
                name=name,
                passed=passed,
                max_abs=float(np.max(np.abs(x - y))),
                relative_l2=float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-30)),
            )
        )

    batch, n, hidden, width, latent = (4, 8, 4, 8, 4) if args.scale == 'small' else (256, 20, 16, 16, 16)
    dataset = 8 if args.scale == 'small' else 10000
    dk, mk, lk, tk, sk = jax.random.split(jax.random.PRNGKey(5678), 5)
    ts, ys = lode.get_random_data(dataset, n, key=dk)
    if not np.all(np.diff(np.asarray(ts), axis=1) > 0):
        raise ValueError('Expected strictly increasing observation times')
    batches = list(x for _, x in zip(range(3), lode.dataloader((ts, ys), batch, key=lk)))
    cfg = dict(data_size=2, hidden_size=hidden, latent_size=latent, width_size=width, depth=2, key=mk)
    metadata = dict(
        scale=args.scale,
        batch=batch,
        dataset=dataset,
        observations=n,
        updates=n - 1,
        training_updates=3,
        atol=1e-5,
        rtol=1e-4,
        executable=sys.executable,
        versions={m.__name__: m.__version__ for m in [jax, jaxlib, eqx, diffrax, optax]},
        devices=[str(d) for d in jax.devices()],
        data_sha=digest((ts, ys)),
        checks=records,
    )
    grad = eqx.filter_jit(lode.batch_loss)

    @eqx.filter_jit
    def observe(m, t, y, key):
        noise = lode.latent_noise(key, t.shape[0], m.latent_size)
        latent, mean, std = jax.vmap(m._latent)(t, y, noise)
        h0 = jax.vmap(m.latent_to_hidden)(latent)
        hidden_states = jax.vmap(m._integrate)(t, h0)
        pred = jax.vmap(jax.vmap(m.hidden_to_data))(hidden_states)
        reconstruction = 0.5 * jnp.sum((y - pred) ** 2, axis=(1, 2))
        kl = 0.5 * jnp.sum(mean**2 + std**2 - 2 * jnp.log(std) - 1, axis=1)
        return latent, mean, std, h0, hidden_states, pred, reconstruction, kl

    for solver in ['euler', 'ralston']:
        outputs = {}
        for label, diff, k, cls in [
            ('A', True, 1, lode.LatentODE),
            ('B', False, 1, lode.LatentODE),
            ('C', False, 2, lode.LatentODE),
            ('reference', False, 1, Reference),
        ]:
            print('START', args.scale, solver, label, flush=True)
            m = cls(**cfg, solver=solver, diffrax_solver=diff, unroll=k)
            optim = optax.adam(0.01)
            state = optim.init(eqx.filter(m, eqx.is_inexact_array))
            key = tk
            initial = observe(m, *batches[0], key)
            lode.synchronize(initial)
            np.testing.assert_array_equal(initial[4][:, 0], initial[3])
            if initial[4].shape != (batch, n, hidden):
                raise ValueError('Unexpected hidden trajectory shape')
            snapshots = [(flat(m), initial)]
            training = []
            for t, y in batches:
                noise = lode.latent_noise(key, t.shape[0], m.latent_size)
                loss, g = grad(m, t, y, noise)
                value, m, state = lode.make_step(m, state, t, y, noise, optim)
                key = jax.random.split(key, 1)[0]
                lode.synchronize((loss, g, value, m, state, key))
                np.testing.assert_allclose(loss, value, rtol=1e-6, atol=1e-6)
                training.append((np.asarray(loss), flat(g), flat(m), flat(state), np.asarray(key)))
            outputs[label] = (snapshots, training)
            np.savez(
                out / (solver + '-' + label + '.npz'),
                hidden=np.asarray(initial[4]),
                prediction=np.asarray(initial[5]),
                times=np.asarray(batches[0][0]),
                **{
                    'step%d_%s' % (i, name): v
                    for i, step in enumerate(training)
                    for name, v in zip(['loss', 'gradient', 'parameters', 'optimizer', 'key'], step)
                },
            )
            print('DONE', solver, label, flush=True)
        for left, right in [('A', 'B'), ('B', 'C'), ('B', 'reference')]:
            x, y = outputs[left], outputs[right]
            compare(solver + '/' + left + '-' + right + '/initial_parameters', x[0][0][0], y[0][0][0])
            for i, name in enumerate(
                [
                    'latent',
                    'mean',
                    'std',
                    'initial_hidden',
                    'hidden_trajectory',
                    'prediction',
                    'reconstruction',
                    'kl',
                ]
            ):
                compare(solver + '/' + left + '-' + right + '/' + name, x[0][0][1][i], y[0][0][1][i])
            for step in range(3):
                for i, name in enumerate(['loss', 'gradient', 'parameters', 'optimizer', 'key']):
                    compare(
                        solver + '/' + left + '-' + right + '/step%d/' % step + name,
                        x[1][step][i],
                        y[1][step][i],
                    )
        # Nonautonomous, nonuniform grid checks the solver separately from the VAE.
        grid = jnp.array([0.0, 0.01, 0.07, 0.2, 0.25, 0.6], dtype=jnp.float32)
        y0 = jnp.arange(hidden, dtype=jnp.float32) * 0.01
        trajectories = []
        for diff, k, cls in [
            (True, 1, lode.LatentODE),
            (False, 1, lode.LatentODE),
            (False, 2, lode.LatentODE),
            (False, 1, Reference),
        ]:
            m = cls(**cfg, solver=solver, diffrax_solver=diff, unroll=k)
            m = eqx.tree_at(lambda z: z.func, m, TimeField())
            trajectories.append(eqx.filter_jit(lambda m, t, y: m._integrate(t, y))(m, grid, y0))
        for i in range(3):
            compare(solver + '/time_field/' + str(i), trajectories[-1], trajectories[i])
        metadata['passed'] = all(r['passed'] for r in records)
        (out / 'report.json').write_text(json.dumps(metadata, indent=2))
        print('CHECKS', solver, 'failed', sum(not r['passed'] for r in records), flush=True)
    if not metadata['passed']:
        raise SystemExit('Verification failed; see report.json for individual checks')
    print('ALL PASSED', len(records), flush=True)


if __name__ == '__main__':
    main()
