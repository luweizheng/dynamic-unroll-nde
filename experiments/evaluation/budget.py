"""Compare frozen predictions at two budgets against complete RTX 4090 measurements."""

import argparse
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path


def run(root):
    folder_root = root / 'raw/budgets/rtx4090'
    output = root / 'processed/budgets/rtx4090'
    # The published short sweep combines two batches. Fresh sweeps use one
    # directory per framework and do not require the historical batch index.
    index = folder_root / 'provenance.csv'
    if index.exists():
        with index.open() as stream:
            hashes = {row['path']: row['sha256'] for row in csv.DictReader(stream)}
        actual = {
            str(path.relative_to(folder_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder_root.glob('*-short/*-k*-r*.json')
        }
        if actual != hashes:
            raise ValueError('Short-budget records differ from the provenance index')
    ks = (1, 2, 4, 5, 8, 10, 16, 20)
    budgets = (100, 1000)
    with (root / 'processed/unroll-search/summary.csv').open() as f:
        long = [
            r
            for r in csv.DictReader(f)
            if r['gpu'] == 'rtx4090' and r['num_iters'] == '1000' and r['status'] == 'current'
        ]

    def config(d):
        return {k: v for k, v in d.get('config', {}).items() if k not in ('output', 'unroll')}

    def save(name, rows):
        output.mkdir(parents=True, exist_ok=True)
        with (output / name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    results, times = [], []
    for fw in ('jax', 'torch'):
        folder = fw + '-short'
        manifest = root / 'models/rtx4090' / (fw + '-model') / 'manifest.json'
        predictions = json.loads(manifest.read_text())['variants']['forward']['predictions']
        for task in ('node/euler', 'node/ralston', 'fbsde/euler-maruyama'):
            work, solver = task.split('/')
            n = 199 if work == 'node' else 100
            ref = json.loads((folder_root / folder / f'{solver}-k1-r1.json').read_text())
            lookup = {100: {}, 1000: {}}
            for k in (*ks, n):
                group = []
                for rep in range(1, 4):
                    file = folder_root / folder / f'{solver}-k{k}-r{rep}.json'
                    d = json.loads(file.read_text())
                    assert (
                        d['framework'],
                        d['workload'],
                        d['solver'],
                        d['integration_steps'],
                        d['unroll'],
                        d['num_iters'],
                        d['subsequent_iterations'],
                    ) == (fw, work, solver, n, k, 100, 99), file
                    assert config(d) == config(ref), file
                    for key in (
                        'versions',
                        'torch',
                        'cuda',
                        'python',
                        'dtype',
                        'backend',
                        'optimizer',
                        'gpu',
                        'seed',
                        'lr',
                        'batch_size',
                        'dataset_size',
                        'depth',
                        'width_size',
                        'num_timesteps',
                        'matmul_precision',
                    ):
                        assert d.get(key) == ref.get(key), (file, key)
                    assert d['final_state_finite'] and all(
                        math.isfinite(d[key]) for key in ('first_loss', 'final_loss')
                    ), file
                    a, b, total = (
                        d[key] for key in ('first_iteration_seconds', 'subsequent_seconds', 'total_seconds')
                    )
                    assert a > 0 and b > 0 and math.isfinite(total) and math.isclose(a + b, total), file
                    group.append(d)
                if len(group) == 3:
                    for key in ('first_iteration_seconds', 'subsequent_seconds', 'total_seconds'):
                        vals = [r[key] for r in group]
                        if max(vals) / min(vals) > 1.2:
                            print('Spread >20%', fw, task, k, key, [round(x, 3) for x in vals])
                    lookup[100][k] = st.mean(r['total_seconds'] for r in group)
                (row,) = [
                    r
                    for r in long
                    if r['framework'] == fw
                    and r['workload'] == work
                    and r['solver'] == solver
                    and int(r['k']) == k
                ]
                assert int(row['integration_steps']) == n and int(row['repeats']) == 3
                lookup[1000][k] = float(row['total_mean_seconds'])
                assert 0 < lookup[1000][k] < math.inf
            candidates = [v for v in predictions[task]['candidates'] if v['k'] in ks]
            assert sorted(v['k'] for v in candidates) == list(ks)
            for m, measured in lookup.items():
                if len(measured) != 9:
                    continue
                best = min(measured, key=measured.get)
                for k, seconds in measured.items():
                    times.append(dict(framework=fw, task=task, budget=m, k=k, total_mean_seconds=seconds))
                for b in budgets:
                    k = min(candidates, key=lambda v: v['first_seconds'] + (b - 1) * v['steady_seconds'])['k']
                    results.append(
                        dict(
                            framework=fw,
                            task=task,
                            budget=m,
                            score_budget=b,
                            selected=k,
                            best=best,
                            regret_pct=100 * (measured[k] / measured[best] - 1),
                        )
                    )
                    print(fw, task, m, b, k, best, round(results[-1]['regret_pct'], 3))
    means = []
    for m in budgets:
        for b in budgets:
            vals = [r['regret_pct'] for r in results if (r['budget'], r['score_budget']) == (m, b)]
            if len(vals) == 6:
                means.append(dict(budget=m, score_budget=b, mean_regret_pct=st.mean(vals)))
                print(means[-1])
    assert len(results) == 24 and len(times) == 108 and len(means) == 4
    save('budgets.csv', results)
    save('measured.csv', times)
    save('means.csv', means)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results'))
    run(parser.parse_args().root)
