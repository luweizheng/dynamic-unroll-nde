"""Join validated fourth-iteration GPU activity counts with independent training sweeps."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from experiments.search.summarize_unroll_results import summarize


def profile(folder, framework, search):
    if (folder / f'{framework}.exit').read_text().strip() != '0':
        raise ValueError(f'Incomplete {framework} capture')
    sweep = search / 'rtx4090' / framework / 'fbsde/euler-maruyama'
    plan = json.loads((sweep / 'manifest.json').read_text())
    source = f'{framework}_fbsde.py'
    if hashlib.sha256((folder / source).read_bytes()).hexdigest() != plan['source_sha256'][source]:
        raise ValueError(f'Training code differs: {source}')
    factors = plan['unroll_factors']
    paths = {factor: folder / framework / f'profile-k{factor}-r1.json' for factor in factors}
    if set(paths.values()) != set((folder / framework).glob('*.json')):
        raise ValueError(f'Incorrect {framework} coverage')
    rows = []
    for timing in summarize(sweep, search)['results']:
        factor = timing['k']
        path = paths[factor]
        sample = json.loads(path.read_text())
        expected = dict(
            framework=framework,
            backend='gpu',
            iteration=4,
            num_iters=4,
            seed=plan['config']['seed'],
            unroll=factor,
            solver=plan['solver'],
            dtype='float32',
        )
        if (
            any(sample[key] != value for key, value in expected.items())
            or sample[framework] != plan['framework_version']
        ):
            raise ValueError(f'Incompatible profile: {path}')
        counts = sample['by_name'].values()
        if (
            not counts
            or not all(type(value) is int and value > 0 for value in counts)
            or sum(counts) != sample['kernels']
        ):
            raise ValueError(f'Invalid kernel counts: {path}')
        if framework == 'jax':
            log = path.with_suffix('.log').read_text()
            for phase in ('started', 'ended'):
                if log.count(f'Capture range {phase} in the application.') != 1:
                    raise ValueError(f'Invalid capture window: {path}')
        rows.append(
            dict(
                framework=framework,
                k=factor,
                kernels=sample['kernels'],
                first_seconds=timing['first_mean_seconds'],
                steady_ms=1000 * timing['steady_mean_seconds'],
                total_seconds=timing['total_mean_seconds'],
                speedup=timing['speedup'],
            )
        )
    return rows


def aggregate(framework, profiles, search):
    counts = {row['k']: row['kernels'] for row in profiles}
    sweep = search / 'rtx4090' / framework / 'fbsde/euler-maruyama'
    rows = summarize(sweep, search)['results']
    (baseline,) = [row['total_mean_seconds'] for row in rows if row['k'] == 1]
    for row in rows:
        if (row['repeats'], row['integration_steps'], row['num_iters']) != (3, 100, 1000):
            raise ValueError('Unexpected FBSDE timing protocol')
        yield dict(
            framework=framework,
            k=row['k'],
            repeats=row['repeats'],
            first_s=row['first_mean_seconds'],
            first_sd_s=row['first_std_seconds'],
            steady_ms=1000 * row['steady_mean_seconds'],
            steady_sd_ms=1000 * row['steady_std_seconds'],
            kernels=counts[row['k']],
            total_s=row['total_mean_seconds'],
            total_sd_s=row['total_std_seconds'],
            normalized_total=row['total_mean_seconds'] / baseline,
            normalized_sd=row['total_std_seconds'] / baseline,
        )


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results'))
    root = parser.parse_args().root
    folder = root / 'raw/kernel-profile/rtx4090/fbsde'
    search = root / 'raw/unroll-search'
    profiles, records = [], []
    for framework in ('jax', 'torch'):
        rows = profile(folder, framework, search)
        profiles.extend(rows)
        records.extend(aggregate(framework, rows, search))
    write(root / 'processed/kernel-profile/rtx4090/fbsde/summary.csv', profiles)
    write(root / 'processed/kernel-profile/fig3.csv', records)
