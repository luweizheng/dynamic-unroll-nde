"""Validate native Diffrax baselines against matched, published JAX sweeps."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from cost_model.graph_features import MODULES
from experiments.search.summarize_unroll_results import summarize


def compare(gpu, root, sources=None):
    folder = root / 'raw/diffrax' / gpu / 'results'
    search = root / 'raw/unroll-search'
    if sources is None:
        sources = folder.parent / 'sources'
    if not sources.is_dir():
        raise FileNotFoundError(sources)
    manifest_path = root / 'models' / gpu / 'jax-model/manifest.json'
    predictions = None
    if manifest_path.exists():
        predictions = json.loads(manifest_path.read_text())['variants']['forward']['predictions']
    results = []
    for task, (directory, stem) in MODULES.items():
        if task == 'fbsde':
            continue
        for solver, method in [('euler', 'Euler'), ('ralston', 'Bosh3')]:
            sweep = search / gpu / 'jax' / task / solver
            manifest = json.loads((sweep / 'manifest.json').read_text())
            if manifest['status'] != 'current' or manifest['repeats'] != 3:
                raise ValueError(sweep)
            for name, digest in manifest['source_sha256'].items():
                if (
                    name.endswith('.py')
                    and hashlib.sha256((sources / directory / name).read_bytes()).hexdigest() != digest
                ):
                    raise ValueError(f'Source mismatch: {directory}/{name}')
            table = summarize(sweep, search)
            times = {row['k']: row['total_mean_seconds'] for row in table['results']}
            best = table['best_k']
            samples = []
            for repeat in (1, 2, 3):
                path = folder / directory / solver / f'{solver}-diffrax-r{repeat}.json'
                row = json.loads(path.read_text())
                expected = dict(
                    manifest['config'],
                    workload=task,
                    framework='jax',
                    backend='gpu',
                    diffrax_solver=True,
                    solver=solver,
                    implementation='diffrax',
                    integration_steps=manifest['integration_steps'],
                    unroll=None,
                    final_state_finite=True,
                    subsequent_iterations=999,
                    num_iters=1000,
                )
                actual = dict(row['config'], **row)
                actual['solver'] = row['config']['solver']
                if row['solver'] != (method if task == 'node' else solver):
                    raise ValueError(path)
                for key, value in expected.items():
                    if actual[key] != value:
                        raise ValueError(f'{path}: {key} mismatch')
                first, later, total = (
                    row[key] for key in ('first_iteration_seconds', 'subsequent_seconds', 'total_seconds')
                )
                if not (
                    0 < first < total < math.inf
                    and math.isclose(first + later, total)
                    and math.isfinite(row['first_loss'])
                    and math.isfinite(row['final_loss'])
                ):
                    raise ValueError(path)
                samples.append(total)
            results.append(
                dict(
                    task=f'{task}/{solver}',
                    diffrax_solver=method,
                    samples=samples,
                    diffrax_seconds=mean(samples),
                    diffrax_std_seconds=stdev(samples),
                    k1_seconds=times[1],
                    best_k=best,
                    best_seconds=times[best],
                    speedup_over_diffrax=mean(samples) / times[best],
                )
            )
            # Keep the model choice separate from the exhaustive optimum.
            if predictions is not None:
                k = predictions[f'{task}/{solver}']['selected']
                results[-1].update(
                    predicted_k=k, predicted_seconds=times[k], predicted_speedup=mean(samples) / times[k]
                )
    return dict(gpu=gpu, source=str(folder.relative_to(root)), results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gpu', choices=['a800', 'v100', 'rtx4090'])
    parser.add_argument('--root', type=Path, default=Path('results'))
    parser.add_argument('--sources', type=Path, help='Application source snapshot used for Diffrax')
    args = parser.parse_args()
    report = compare(args.gpu, args.root, args.sources)
    target = args.root / 'processed/diffrax' / args.gpu / 'summary.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
