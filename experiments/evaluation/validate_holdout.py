"""Evaluate saved regressors on new physical problems and actual 257-update timings."""

import argparse
import hashlib
import json
import statistics
from dataclasses import asdict
from pathlib import Path

from cost_model.fit import predict, read
from cost_model.replay import restore
from synthetic.audit import check_row
from synthetic.collect import jobs

from .evaluate import metrics, phase_errors, report_dir


def validate(root, model):
    manifest = read(model / 'manifest.json')
    framework = manifest['framework']
    batch = root / f'{framework}-holdout'
    trace = read(root / f'{framework}-holdout-graph.json')
    plan = read(batch / 'plan.json')
    if (
        plan != read(Path(__file__).resolve().parents[2] / 'synthetic/configs/holdout.json')
        or plan['problems'] != trace['problems']
    ):
        raise ValueError('Unexpected validation design')
    if trace['framework'] != framework or not set(plan['factors']) <= set(manifest['factors']):
        raise ValueError('Unsupported graph or candidate set')
    train = [item['problem'] for item in manifest['variants']['forward']['synthetic_cv']['folds']]
    data, hashes = {}, {}
    for index, problem, factor, repeat in jobs(plan):
        if asdict(problem) in train:
            raise ValueError('Held-out configuration is present in the training set')
        graph = trace['rows'][f'p{index}']
        if (graph['steps'], graph['batch']) != (problem.steps, problem.batch):
            raise ValueError('Wrong holdout graph dimensions')
        path = batch / f'p{index}-{problem.pattern}-k{factor}-r{repeat}.json'
        row = read(path)
        check_row(row, problem, factor, plan, framework, 'timing')
        if [row['device'], row['version'], row['lr']] != manifest['environment'][:3]:
            raise ValueError('Hardware, runtime or learning rate mismatch')
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        data.setdefault(index, {}).setdefault(factor, []).append(row)
    if set(hashes) | {'plan.json'} != {path.name for path in batch.glob('*.json')}:
        raise ValueError('Unexpected validation rows')
    variants = {}
    for name in [*manifest['variants'], 'fixed-1', 'fixed-2', 'fixed-4']:
        fixed = name.startswith('fixed-')
        models = None if fixed else restore(model, name)
        rows = []
        for index, samples in sorted(data.items()):
            table = {}
            for factor, repeats in samples.items():
                table[factor] = {
                    f'{phase}_mean_seconds': statistics.mean(row[field] for row in repeats)
                    for phase, field in [
                        ('first', 'first_iteration_seconds'),
                        ('steady', 'steady_iteration_seconds'),
                        ('total', 'total_seconds'),
                    ]
                }
                table[factor]['total_std_seconds'] = statistics.stdev(row['total_seconds'] for row in repeats)
            if fixed:
                selected = int(name[-1])
                prediction = None
            else:
                prediction = predict(
                    models, trace['rows'][f'p{index}'], plan['factors'], name, plan['num_iters']
                )
                selected = prediction['selected']
            times = {factor: row['total_mean_seconds'] for factor, row in table.items()}
            best = min(times, key=times.get)
            regret = times[selected] / times[best] - 1
            rows.append(
                dict(
                    config=plan['problems'][index - 1],
                    selected=selected,
                    best=best,
                    measured=table,
                    prediction=prediction,
                    regret=regret,
                    supported_regret=regret,
                    speedup=times[1] / times[selected],
                    mape=None if fixed else phase_errors(prediction, table),
                )
            )
        stats = metrics(rows)
        if not fixed:
            stats['macro_mape'] = {
                phase: statistics.mean(row['mape'][phase] for row in rows)
                for phase in ('first', 'steady', 'total')
            }
        variants[name] = dict(metrics=stats, rows=rows)
    return dict(
        framework=framework,
        environment=manifest['environment'][:3],
        budget=plan['num_iters'],
        hashes=hashes,
        variants=variants,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('--output-dir', type=Path, help='Directory for the holdout report')
    args = parser.parse_args()
    result = validate(args.root, args.model)
    output = report_dir(args.model, args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'holdout.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for variant, details in result['variants'].items():
        print(variant, details['metrics'])
