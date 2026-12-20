"""Check complete paired batches and export separate timing rows for each backend."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .collect import jobs
from .dynamics import dynamics, objective


def directional_error(problem, arrays):
    weights, initial, inputs = problem.sample()
    rng = np.random.default_rng(173)
    direction = tuple(rng.normal(size=param.shape) for param in weights)

    def evaluate(offset):
        params = tuple(param + offset * vector for param, vector in zip(weights, direction))
        initialize, step = dynamics(problem, params, np.tanh)
        carry = initialize(initial.astype(float))
        outputs = []
        for increment in inputs.astype(float):
            carry, value = step(carry, increment)
            if value is not None:
                outputs.append(value)
        return objective(problem, carry, np.stack(outputs) if outputs else None)

    epsilon = 1e-5
    expected = (evaluate(epsilon) - evaluate(-epsilon)) / (2 * epsilon)
    actual = sum(np.sum(arrays[f'grad_{index}'] * vector) for index, vector in enumerate(direction))
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4, err_msg=problem.pattern)
    return float(abs(actual - expected))


def check_row(row, problem, factor, plan, framework, mode):
    expected = dict(schema='synthetic-v3', problem=asdict(problem), unroll=factor,
                    features=problem.features(factor), mode=mode, framework=framework,
                    compiled_optimizer=framework == 'jax', num_iters=1 if mode == 'verify' else plan['num_iters'])
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f'{framework}: incorrect {key} for {problem.pattern} k={factor}')
    for name in ('benchmark.py', 'dynamics.py'):
        digest = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if row['source_sha256'][name] != digest:
            raise ValueError(f'Incompatible {name} hash')
    if mode == 'verify':
        if row['passed'] is not True:
            raise ValueError('Failed reference check')
        return
    first = row['first_iteration_seconds']
    steady = row['steady_iteration_seconds']
    count = row['num_iters'] - 1
    if not (count == row['subsequent_iterations'] > 0 and 0 < first < math.inf and 0 < steady < math.inf
            and math.isclose(row['subsequent_seconds'], count * steady)
            and math.isclose(row['total_seconds'], first + count * steady)
            and math.isfinite(row['first_loss']) and math.isfinite(row['final_loss'])):
        raise ValueError('Invalid training sample')


def compare(paths, problem, rows):
    shapes = {'loss': (), 'carry_0': (problem.batch, problem.dim)}
    coupled = problem.pattern == 'coupled'
    if coupled:
        shapes.update(carry_1=(problem.batch, 1), carry_2=(problem.batch, problem.dim))
    if problem.readout == 'path':
        shapes['outputs'] = (problem.steps, problem.batch, 1 if coupled else problem.dim)
    for index, param in enumerate(problem.sample()[0]):
        shapes[f'param_{index}'] = shapes[f'grad_{index}'] = param.shape
    errors = {}
    with np.load(paths[0].with_suffix('.npz')) as jax, np.load(paths[1].with_suffix('.npz')) as torch:
        if set(jax.files) != set(shapes) or set(torch.files) != set(shapes):
            raise ValueError('Missing verification arrays')
        for name, shape in shapes.items():
            left, right = jax[name], torch[name]
            if left.shape != shape or right.shape != shape or not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError(f'Invalid {name}')
            np.testing.assert_allclose(left, right, atol=1e-5, rtol=1e-4, equal_nan=False, err_msg=name)
            errors[name] = float(np.max(np.abs(left - right)))
        directional = dict(jax=directional_error(problem, jax), torch=directional_error(problem, torch))
    for row in rows:
        if set(row['max_abs_errors']) != set(shapes):
            raise ValueError('Incomplete per-framework checks')
    return dict(pattern=problem.pattern, solver=problem.solver, arrays=len(errors),
                cross_max_abs=max(errors.values()), directional_abs=directional,
                reference_max_abs={row['framework']: max(row['max_abs_errors'].values()) for row in rows})


def batch_folders(root, mode):
    if mode == 'verify':
        return root / 'jax-check', root / 'torch-check'
    fit = root / 'jax-fit', root / 'torch-fit'
    pilot = root / 'jax-pilot', root / 'torch-pilot'
    # Never combine a partial training run with older pilot data.
    if not any(path.exists() for path in fit) and all(path.is_dir() for path in pilot):
        return pilot
    return fit


def audit(root, mode):
    frameworks = ('jax', 'torch')
    folders = batch_folders(root, mode)
    plans = [json.loads((folder / 'plan.json').read_text()) for folder in folders]
    if plans[0] != plans[1]:
        raise ValueError('Backends have different plans')
    plan = plans[0]
    results = []
    expected = set()
    environments = {}
    for index, problem, factor, repeat in jobs(plan):
        stem = f'p{index}-{problem.pattern}-k{factor}-r{repeat}'
        expected.add(stem)
        paths = [folder / (stem + '.json') for folder in folders]
        rows = [json.loads(path.read_text()) for path in paths]
        for framework, row in zip(frameworks, rows):
            check_row(row, problem, factor, plan, framework, mode)
            env = (row['version'], row['device'], row['lr'])
            if environments.setdefault(framework, env) != env:
                raise ValueError('Mixed environments')
        if rows[0]['lr'] != rows[1]['lr'] or rows[0]['device'] != rows[1]['device']:
            raise ValueError('Unmatched learning rate or device')
        if mode == 'verify':
            results.append(dict(id=stem, **compare(paths, problem, rows)))
        else:
            group = hashlib.sha256(json.dumps(asdict(problem), sort_keys=True).encode()).hexdigest()
            for row, path in zip(rows, paths):
                results.append(dict(id=stem, group=group, repeat=repeat, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                    **row))
    for folder in folders:
        if {path.stem for path in folder.glob('*.json')} != expected | {'plan'}:
            raise ValueError(f'Unexpected or missing samples in {folder}')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    report = dict(checks=audit(args.root, 'verify'))
    if not args.verify_only:
        report['samples'] = audit(args.root, 'timing')
    print(json.dumps(report, indent=2, allow_nan=False))
