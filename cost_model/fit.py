"""Train XGBoost models that predict training time for each unroll factor.

Match synthetic timings to graph features and hold out one workload per
cross-validation fold. Refit each model pair on all synthetic workloads.
Application graphs supply prediction inputs only.

Save the regressors and manifest in the output directory. For example,
run this from the repository root after extracting the JAX graphs:

    python -m cost_model.fit results/raw/synthetic/a800 jax results/models/a800/jax-model
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import xgboost as xgb

from synthetic.audit import check_row
from synthetic.collect import jobs


PARAMS = dict(n_estimators=100, max_depth=3, learning_rate=0.07, reg_lambda=1.0,
              objective='reg:squarederror', tree_method='hist', n_jobs=1, random_state=5678)


def features(graph, factor, variant):
    """Build one ordered feature row for a candidate unroll factor.

    The first eight columns describe the workload and loop. Each graph
    adds six step statistics and three estimates for a full unrolled block.
    Column order must match the saved model manifest.
    """
    steps = graph['steps']
    if not 1 <= factor <= steps:
        raise ValueError('Invalid factor')
    blocks, tail = divmod(steps, factor)
    # body_steps counts one full block plus the separately handled tail.
    row = dict(batch=graph['batch'], steps=steps, carry=graph['carry'], output=graph['output'],
               factor=factor, blocks=blocks, remainder=tail, body_steps=factor + tail)
    if variant == 'loop':
        return row
    if variant not in ('forward', 'both'):
        raise ValueError('Unknown feature set')
    for side in (('forward', 'backward') if variant == 'both' else ('forward',)):
        for key in ('macs', 'output_bytes', 'ops', 'depth', 'contractions', 'reductions'):
            value = graph[side][key]
            row[f'{side}_{key}'] = value
            if key in ('ops', 'macs', 'output_bytes'):
                row[f'{side}_block_{key}'] = value * factor
    return row


def read(path):
    """Load a sampling plan, graph file, timing record or model manifest."""
    return json.loads(path.read_text())


def dataset(root, framework, batches):
    """Match audited timing records to graph traces by one-based plan index.
    Return groups keyed by workload, a common factor grid, file hashes and
    the shared measurement environment. Average repeats within each factor.
    """
    groups = {}
    hashes = {}
    environments = set()
    seen = set()
    for batch in batches:
        folder = root / f'{framework}-{batch}'
        plan = read(folder / 'plan.json')
        prefix = framework + ('-diverse' if batch == 'diverse' else '')
        graph = read(root / f'{prefix}-graph.json')
        if graph['problems'] != plan['problems'] or graph['framework'] != framework:
            raise ValueError('Plan and graph disagree')
        expected = {'plan.json'}
        for index, problem, factor, repeat in jobs(plan):
            path = folder / f'p{index}-{problem.pattern}-k{factor}-r{repeat}.json'
            expected.add(path.name)
            row = read(path)
            check_row(row, problem, factor, plan, framework, 'timing')
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
            environments.add((row['device'], row['version'], row['lr'], row['num_iters']))
            trace = graph['rows'][f'p{index}']
            if (trace['steps'], trace['batch']) != (problem.steps, problem.batch):
                raise ValueError('Wrong graph dimensions')
            group = groups.setdefault(problem, dict(graph=trace, times={}))
            key = (problem, factor, repeat)
            if key in seen:
                raise ValueError('Overlapping batches for the same configuration and factor')
            seen.add(key)
            group['times'].setdefault(factor, []).append([row['first_iteration_seconds'], row['steady_iteration_seconds']])
        if {path.name for path in folder.glob('*.json')} != expected:
            raise ValueError('Unexpected samples')
    if len(environments) != 1:
        raise ValueError('Mixed training environments')
    factors = sorted(next(iter(groups.values()))['times'])
    if 1 not in factors or any(sorted(group['times']) != factors for group in groups.values()):
        raise ValueError('Incomplete factor coverage')
    for group in groups.values():
        group['times'] = np.array([np.mean(group['times'][factor], axis=0) for factor in factors])
    return groups, factors, hashes, environments.pop()


def matrix(graph, factors, variant):
    """Stack one row per candidate, preserving factor order for decoding predictions."""
    return np.asarray([list(features(graph, factor, variant).values()) for factor in factors], dtype=float)


def train(groups, factors, variant):
    """Fit two regressors to log first-iteration time and log steady time per step.
    Normalizing the steady target by the integration length allows workloads
    with different step counts to share a model.
    """
    inputs = np.concatenate([matrix(group['graph'], factors, variant) for group in groups])
    labels = np.concatenate([group['times'] / [1, group['graph']['steps']] for group in groups])
    return [xgb.XGBRegressor(**PARAMS).fit(inputs, np.log(column)) for column in labels.T]


def predict(models, graph, factors, variant, budget):
    """Construct candidate features and score one workload at the requested budget."""
    return score(models, graph, factors, matrix(graph, factors, variant), budget)


def score(models, graph, factors, inputs, budget):
    """Recover times in seconds and return all candidates with the fastest factor.
    The first iteration includes compilation. Each remaining iteration costs
    the predicted steady time per integration step times the step count.
    """
    first, per_step = [np.exp(model.predict(inputs).astype(float)) for model in models]
    steady = per_step * graph['steps']
    total = first + (budget - 1) * steady
    if not np.isfinite(total).all() or np.min(total) <= 0:
        raise ValueError('Nonfinite or nonpositive times')
    return dict(selected=factors[int(np.argmin(total))], candidates=[
        dict(k=factor, first_seconds=cold, steady_seconds=warm, total_seconds=elapsed)
        for factor, cold, warm, elapsed in zip(factors, first, steady, total)])


def cross_validate(groups, factors, variant, budget):
    """Hold out one entire synthetic workload per fold, including all its factors.
    Compare the selected factor with the best measured choice at this budget.
    """
    results = []
    for held, group in groups.items():
        models = train([value for problem, value in groups.items() if problem != held], factors, variant)
        prediction = predict(models, group['graph'], factors, variant, budget)
        total = group['times'] @ [1, budget - 1]
        selected = factors.index(prediction['selected'])
        results.append(dict(problem=asdict(held), best=factors[int(np.argmin(total))],
                            regret=float(total[selected] / total.min() - 1), prediction=prediction,
                            measured_phases=group['times'].tolist()))
    return dict(mean_regret=statistics.mean(item['regret'] for item in results), folds=results)


def fit(root, framework, output, budget, batches):
    """Validate each feature set, refit on all synthetic groups and save both models.
    Application traces supply prediction inputs only. The resulting manifest
    lets replay verify those predictions without reading application timings.
    """
    groups, factors, hashes, environment = dataset(root, framework, batches)
    traces = read(root / f'{framework}-graph.json')['rows']
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(framework=framework, environment=environment, budget=budget, groups=len(groups), batches=batches,
                    factors=factors, xgboost=xgb.__version__, parameters=PARAMS, samples=hashes,
                    targets=['log(first_seconds)', 'log(steady_seconds / steps)'], variants={})
    for name in ('forward', 'both', 'loop'):
        validation = cross_validate(groups, factors, name, budget)
        models = train(list(groups.values()), factors, name)
        for model, phase in zip(models, ('first', 'steady')):
            model.save_model(output / f'{name}-{phase}.json')
        # Only application keys contain a slash, as in node/euler.
        predictions = {}
        for task, graph in traces.items():
            if '/' not in task:
                continue
            candidates = [factor for factor in factors if factor <= graph['steps']]
            predictions[task] = predict(models, graph, candidates, name, budget)
        manifest['variants'][name] = dict(features=list(features(next(iter(traces.values())), 1, name)),
                                          synthetic_cv=validation, predictions=predictions)
        print(framework, name, len(groups), factors, validation['mean_regret'], flush=True)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('framework', choices=('jax', 'torch'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--budget', type=int, default=1000)
    parser.add_argument('--batches', nargs='+', choices=('fit', 'extra', 'diverse'), default=['fit'])
    args = parser.parse_args()
    if args.budget < 1:
        parser.error('Budget must be positive')
    if len(set(args.batches)) != len(args.batches):
        parser.error('Duplicate batch')
    fit(args.root, args.framework, args.output, args.budget, args.batches)
