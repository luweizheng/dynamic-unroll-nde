"""GPU regression checks for JAX NODE; no timing claims."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

import jax_neural_ode as node


BRANCHES = (('A', True, 1), ('B', False, 1), ('C', False, 2))
ATOL = 1e-5
RTOL = 1e-4
REFERENCE_ITERS = 3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('results/verify'))
    parser.add_argument('--euler-reference', type=Path, help='archived Euler Python source')
    parser.add_argument('--ralston-reference', type=Path, help='archived Ralston Python source')
    return parser.parse_args(argv)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def array_leaves(tree):
    return jax.tree_util.tree_leaves(eqx.filter(tree, eqx.is_array))


def digest(tree):
    checksum = hashlib.sha256()
    for value in array_leaves(tree):
        checksum.update(np.asarray(value).tobytes())
    return checksum.hexdigest()


def flatten(tree):
    return np.concatenate([np.asarray(value).reshape(-1) for value in array_leaves(tree)])


def make_data(config):
    data_key, model_key, loader_key = jax.random.split(jax.random.PRNGKey(config.seed), 3)
    times, targets = node.get_random_data(config.dataset_size, config.num_timesteps, key=data_key)
    loader = node.dataloader((targets,), config.batch_size, key=loader_key)
    batches = [next(loader)[0] for _ in range(REFERENCE_ITERS)]
    return times, targets, batches, model_key


def make_model(config, model_key, use_diffrax, unroll):
    return node.NeuralODE(
        node.STATE_DIM, config.width_size, config.depth, key=model_key,
        diffrax_solver=use_diffrax, unroll=unroll, solver=config.solver,
    )


def solver_stats(model, times, initial):
    solver = diffrax.Euler() if model.solver == 'euler' else diffrax.Bosh3()
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(model.func), solver, t0=times[0], t1=times[-1], dt0=None,
        y0=initial, stepsize_controller=diffrax.StepTo(ts=times),
        saveat=diffrax.SaveAt(ts=times), adjoint=diffrax.RecursiveCheckpointAdjoint(),
        max_steps=len(times) - 1,
    )
    stats = {str(key): None if value is None else int(value) for key, value in solution.stats.items()}
    np.testing.assert_equal(stats['num_steps'], len(times) - 1)
    return stats


def compare_branches(reference, candidate):
    for expected, actual in zip(reference, candidate):
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)
    trajectory, gradient, params, loss = reference
    other_trajectory, other_gradient, other_params, other_loss = candidate
    error = np.abs(trajectory - other_trajectory)
    grad_error = gradient - other_gradient
    return dict(
        trajectory_max_abs=float(error.max()), endpoint_max_abs=float(error[:, -1].max()),
        gradient_max_abs=float(np.abs(grad_error).max()),
        gradient_relative_l2=float(np.linalg.norm(grad_error) / max(np.linalg.norm(gradient), 1e-30)),
        updated_parameter_max_abs=float(np.abs(params - other_params).max()),
        loss_abs=abs(loss - other_loss),
    )


def check_correctness(config, data, output_dir):
    times, targets, batches, model_key = data
    batch = batches[0]
    optimizer = optax.adabelief(config.lr)
    records = {}
    results = {}
    data_digest = digest(targets)
    batch_digest = digest(batches)
    for branch, use_diffrax, unroll in BRANCHES:
        model = make_model(config, model_key, use_diffrax, unroll)
        state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
        predict = eqx.filter_jit(jax.vmap(model, in_axes=(None, 0)))
        trajectory = np.asarray(predict(times, batch[:, 0]))
        loss, gradients = eqx.filter_jit(node.grad_loss)(model, times, batch)
        _, updated_model, _ = node.make_step(times, batch, model, optimizer, state)
        gradient = flatten(gradients)
        params = flatten(updated_model)
        np.testing.assert_equal(trajectory.shape, batch.shape)
        np.testing.assert_array_equal(trajectory[:, 0], np.asarray(batch[:, 0]))
        values = (trajectory, gradient, params, float(loss))
        if not all(np.isfinite(value).all() for value in values):
            raise FloatingPointError(f'{config.solver} branch {branch}: non-finite result')
        results[branch] = values
        records[branch] = dict(
            k=unroll, shape=list(trajectory.shape), first_time=float(times[0]),
            last_time=float(times[-1]), updates=len(times) - 1, loss=float(loss),
            gradient_finite=True, initial_model_sha256=digest(model),
            data_sha256=data_digest, batches_sha256=batch_digest,
        )
        if use_diffrax:
            records[branch]['solver_stats'] = solver_stats(model, times, batch[0, 0])

    comparisons = {
        'A_B': compare_branches(results['A'], results['B']),
        'B_C': compare_branches(results['B'], results['C']),
    }
    trajectories = {branch: values[0] for branch, values in results.items()}
    np.savez(output_dir / f'{config.solver}-trajectories.npz', times=np.asarray(times), **trajectories)
    dump(output_dir / f'{config.solver}-correctness.json', dict(
        passed=True, atol=ATOL, rtol=RTOL, configurations=records, comparisons=comparisons,
    ))
    print(config.solver, 'CORRECTNESS PASS', comparisons, flush=True)


def compare_leaves(current, archived):
    np.testing.assert_equal(len(current), len(archived))
    max_error = 0.0
    for actual, expected in zip(current, archived):
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)
        max_error = max(max_error, float(np.abs(np.asarray(actual) - np.asarray(expected)).max()))
    return max_error


def compare_reference(config, data, path, output_dir):
    spec = importlib.util.spec_from_file_location('reference', path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    times, _, batches, model_key = data
    optimizer = optax.adabelief(config.lr)
    records = {}
    for branch, use_diffrax, unroll in BRANCHES:
        model = make_model(config, model_key, use_diffrax, unroll)
        archived = reference.NeuralODE(
            node.STATE_DIM, config.width_size, config.depth, key=model_key,
            diffrax_solver=use_diffrax, unroll=unroll,
        )
        state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
        old_state = optimizer.init(eqx.filter(archived, eqx.is_inexact_array))
        max_loss = max_param = 0.0
        for batch in batches:
            loss, model, state = node.make_step(times, batch, model, optimizer, state)
            old_loss, archived, old_state = reference.make_step(times, batch, archived, optimizer, old_state)
            np.testing.assert_allclose(loss, old_loss, atol=ATOL, rtol=RTOL)
            max_loss = max(max_loss, abs(float(loss) - float(old_loss)))
            max_param = max(max_param, compare_leaves(array_leaves(model), array_leaves(archived)))
            compare_leaves(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(old_state))
        records[branch] = dict(steps=len(batches), max_loss_abs=max_loss, max_parameter_abs=max_param)
    dump(output_dir / f'{config.solver}-reference.json', records)
    print(config.solver, 'REFERENCE PASS', records, flush=True)


class TimeDependent(eqx.Module):
    def __call__(self, time, state, args=None):
        return time + state


def check_time_grid(config, model_key, output_dir):
    times = jnp.array([0.0, 0.01, 0.05, 0.14, 0.3], dtype=jnp.float32)
    initial = jnp.array([0.2, -0.1], dtype=jnp.float32)
    state = np.asarray(initial)
    expected = [state]
    for time, delta in zip(np.asarray(times[:-1]), np.diff(np.asarray(times))):
        k1 = time + state
        if config.solver == 'euler':
            state = state + delta * k1
        else:
            k2 = time + delta / 2 + state + delta * k1 / 2
            k3 = time + 3 * delta / 4 + state + 3 * delta * k2 / 4
            state = state + delta * (2 * k1 / 9 + k2 / 3 + 4 * k3 / 9)
        expected.append(state)
    for _, use_diffrax, unroll in BRANCHES:
        model = make_model(config, model_key, use_diffrax, unroll)
        model = eqx.tree_at(lambda item: item.func, model, TimeDependent())
        np.testing.assert_allclose(model(times, initial), np.asarray(expected), atol=1e-6, rtol=1e-5)
    dump(output_dir / f'{config.solver}-nonuniform.json', dict(
        passed=True, times=np.asarray(times).tolist(), updates=len(times) - 1, atol=1e-6, rtol=1e-5,
    ))
    print(config.solver, 'NONUNIFORM PASS', flush=True)


def main():
    args = parse_args()
    jax.config.update('jax_enable_x64', False)
    if jax.default_backend() != 'gpu':
        raise RuntimeError('JAX NODE verification requires a GPU')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    marker = args.output_dir / 'PASS'
    marker.unlink(missing_ok=True)
    passed = []
    for solver, reference in [('euler', args.euler_reference), ('ralston', args.ralston_reference)]:
        config = node.parse_args(['--solver', solver])
        data = make_data(config)
        check_correctness(config, data, args.output_dir)
        check_time_grid(config, data[-1], args.output_dir)
        passed.append(f'{solver}: correctness and nonuniform time grid passed.')
        if reference is not None:
            compare_reference(config, data, reference, args.output_dir)
            passed.append(f'{solver}: archived regression passed.')
    marker.write_text('\n'.join(passed) + '\n')


if __name__ == '__main__':
    main()
