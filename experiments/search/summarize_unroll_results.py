"""Validate all imported unroll-factor sweeps and rebuild their summaries.

Each <gpu>/<framework>/<workload>/<solver>/ directory needs a manifest.json
and the matching results/k<factor>-r<repeat>.json files. Validate every sweep
before writing its summary.json and the combined summary.csv under processed/unroll-search/ for a standard bundle.

Rank factors by mean total training time, including the first update, and
report speedup relative to k=1. Run this script directly to rebuild the index
after restoring existing results; importing a new sweep already runs it.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, stdev


DIMENSIONS = ('gpu', 'framework', 'workload', 'solver')


def read_sample(path, plan, factor):
    """Check one result against the manifest and return timings in seconds and final loss."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan['sha256'][path.name]:
        raise ValueError(f'{path}: checksum mismatch')
    row = json.loads(raw)
    expected = dict(plan['config'], solver=plan['solver'], unroll=factor,
                    subsequent_iterations=plan['config']['num_iters'] - 1)
    if plan['schema'] != 'training-v1':
        raise ValueError(f'{path}: unknown schema')
    historical_node = plan['status'] == 'historical' and plan['workload'] == 'node'
    expected.update(framework=plan['framework'], integration_steps=plan['integration_steps'],
                    workload=plan['workload'], implementation='gadus',
                    final_state_finite=None if historical_node else True)
    config = dict(row.get('config', {}), **row)
    for key, value in expected.items():
        if key not in config or config[key] != value:
            raise ValueError(f'{path}: inconsistent {key}')
    version = row['versions']['jax'] if plan['framework'] == 'jax' else row.get('torch')
    if version != plan['framework_version']:
        raise ValueError(f'{path}: framework version mismatch')
    first, later, total = row['first_iteration_seconds'], row['subsequent_seconds'], row['total_seconds']
    count = row['subsequent_iterations']
    final_loss = row['final_loss']
    values = [first, later, total, row['first_loss']]
    if final_loss is not None or not (historical_node and plan['framework'] == 'torch'):
        values.append(final_loss)
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
        raise ValueError(f'{path}: nonfinite result')
    if first <= 0 or later < 0 or (later == 0) != (count == 0) or not math.isclose(first + later, total):
        raise ValueError(f'{path}: invalid phase timings')
    return dict(first=first, steady=later / count if count else None, total=total, final_loss=final_loss)


def high_latency(sample, medians):
    """Post-hoc sensitivity rule. Only explicitly reviewed files may be excluded."""
    return sample['total'] > 1.5 * medians['total'] and sample['first'] > 3 * medians['first']


def summarize(folder, root):
    """Validate one sweep and compute per-factor statistics without writing files."""
    plan = json.loads((folder / 'manifest.json').read_text())
    identity = {key: plan[key] for key in DIMENSIONS}
    if folder.relative_to(root).parts != tuple(identity.values()):
        raise ValueError(f'{folder}: manifest does not match path')
    factors, repeats = plan['unroll_factors'], plan['repeats']
    if (1 not in factors or len(set(factors)) != len(factors) or repeats < 1 or plan['config']['num_iters'] < 1
            or not all(1 <= factor <= plan['integration_steps'] for factor in factors)):
        raise ValueError(f'{folder}: invalid search plan')
    overrides = plan.get('factor_overrides', {})
    if not set(overrides) <= set(map(str, factors)):
        raise ValueError(f'{folder}: unknown factor override')
    counts = {k: overrides.get(str(k), {}).get('repeats', repeats) for k in factors}
    if any(type(n) is not int or n < 1 for n in counts.values()):
        raise ValueError(f'{folder}: invalid repeat count')
    files = {factor: [folder / 'results' / f'k{factor}-r{repeat}.json' for repeat in range(1, counts[factor] + 1)]
             for factor in sorted(factors)}
    expected = {path.name for group in files.values() for path in group}
    actual = {path.name for path in (folder / 'results').glob('*.json')}
    if expected != actual or expected != set(plan['sha256']):
        raise ValueError(f'{folder}: incomplete or unexpected files: {sorted(expected ^ actual)}; check manifest hashes')
    sidecar = folder / 'exclusions.json'
    exclusions = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    for name, digest in exclusions.items():
        if name not in expected or plan['sha256'][name] != digest:
            raise ValueError(f'Stale exclusion: {folder}/{name}')
    rows = []
    for factor, paths in files.items():
        samples = [read_sample(path, plan, factor) for path in paths]
        if exclusions:
            medians = {key: median(r[key] for r in samples) for key in ('first', 'total')}
            for path, sample in zip(paths, samples):
                if path.name in exclusions and not high_latency(sample, medians):
                    raise ValueError(f'Exclusion fails timing rule: {path}')
            samples = [r for path, r in zip(paths, samples) if path.name not in exclusions]
            if len(samples) < 2:
                raise ValueError(f'Too few retained repeats: {folder}, k={factor}')
        row = dict(identity, status=plan['status'], data_source=plan['data_source'], run_id=overrides.get(str(factor), plan)['run_id'],
                   num_iters=plan['config']['num_iters'], integration_steps=plan['integration_steps'],
                   k=factor, repeats=len(samples))
        for key in samples[0]:
            values = [sample[key] for sample in samples if sample[key] is not None]
            suffix = '' if key == 'final_loss' else '_seconds'
            row[f'{key}_mean{suffix}'] = mean(values) if values else None
            row[f'{key}_std{suffix}'] = stdev(values) if len(values) > 1 else None
        row['speedup'] = (rows[0] if rows else row)['total_mean_seconds'] / row['total_mean_seconds']
        rows.append(row)
    best = min(rows, key=lambda row: row['total_mean_seconds'])
    return dict(status=plan['status'], best_k=best['k'], speedup=best['speedup'], results=rows)


def main(root, output_dir=None):
    # Keep support for standalone sweeps outside a results bundle.
    if output_dir is None:
        output_dir = root.parent.parent / 'processed' / root.name if root.parent.name == 'raw' else root
    folders = sorted(path.parent for path in root.glob('*/*/*/*/manifest.json'))
    if not folders:
        raise ValueError('No search manifests found')
    summaries = {folder: summarize(folder, root) for folder in folders}
    rows = []
    for folder, summary in summaries.items():
        target = output_dir / folder.relative_to(root)
        target.mkdir(parents=True, exist_ok=True)
        (target / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        rows.extend(summary['results'])
        print(folder.relative_to(root), f"best k={summary['best_k']}, speedup={summary['speedup']:.3f}x")
    with (output_dir / 'summary.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the GPU search results")
    parser.add_argument('--output-dir', type=Path, help='Override the summary directory')
    args = parser.parse_args()
    main(args.root, args.output_dir)
