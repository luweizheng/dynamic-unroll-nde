"""Retrain feature and target ablations on synthetic data and score 42 application cases."""

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

from cost_model import fit
from synthetic.dynamics import Problem


def run(results_root):
    out = results_root / 'processed/analysis'
    out.mkdir(parents=True, exist_ok=True)
    read = fit.read
    rows = []
    data = defaultdict(dict)
    with (results_root / 'processed/unroll-search/summary.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['status'] != 'current':
                continue
            key = row['gpu'], row['framework'], row['workload'] + '/' + row['solver']
            factor = int(row['k'])
            if int(row['num_iters']) != 1000 or factor in data[key]:
                raise ValueError(f'Invalid timing for {key}, k={factor}')
            data[key][factor] = float(row['total_mean_seconds'])
    for gpu in ['rtx4090', 'v100', 'a800']:
        for fw in ['jax', 'torch']:
            root = results_root / 'raw/synthetic' / gpu
            model = results_root / 'models' / gpu / (fw + '-model')

            meta = read(model / 'manifest.json')
            assert fit.xgb.__version__ == meta['xgboost']
            groups, ks, _, _ = fit.dataset(root, fw, ['fit'])
            graphs = read(root / (fw + '-graph.json'))['rows']
            assert len(groups) == 48
            ordered = [Problem(**x) for x in read(root / (fw + '-fit/plan.json'))['problems']]
            methods = {}
            for key, problems in [
                ('full', ordered),
                ('shared32', ordered[16:]),
                ('extra16', ordered[:16]),
            ]:
                subset = {p: v for p, v in groups.items() if p in problems}
                methods[key] = fit.train(subset.values(), ks, 'forward')
            x = np.concatenate([fit.matrix(v['graph'], ks, 'forward') for v in groups.values()])
            y = np.concatenate([v['times'] for v in groups.values()])

            def reg(label):
                return fit.xgb.XGBRegressor(**fit.PARAMS).fit(x, np.log(label))

            raw = reg(y[:, 1])
            drop = {}
            names = list(fit.features(next(iter(groups.values()))['graph'], 1, 'forward'))
            for group, cols in [
                ('workload', names[:4]),
                ('loop', names[4:8]),
                ('step', [n for n in names[8:] if 'block' not in n]),
                ('block', [n for n in names if '_block_' in n]),
            ]:
                keep = [i for i, n in enumerate(names) if n not in cols]
                target = np.concatenate([v['times'] / [1, v['graph']['steps']] for v in groups.values()])
                drop[group] = (
                    keep,
                    [fit.xgb.XGBRegressor(**fit.PARAMS).fit(x[:, keep], np.log(t)) for t in target.T],
                )
            budget = 1000
            direct = reg(y[:, 0] + (budget - 1) * y[:, 1])
            for task in meta['variants']['forward']['predictions']:
                graph = graphs[task]
                n = graph['steps']
                factors = [k for k in ks if k <= n]
                table = data[gpu, fw, task]
                assert set(table) == set(factors + [n])
                f = fit.matrix(graph, factors, 'forward')

                def pick(score):
                    return min(factors, key=score)

                def saved(variant, phase='total'):
                    c = {v['k']: v for v in meta['variants'][variant]['predictions'][task]['candidates']}
                    return pick(
                        lambda k: (
                            c[k]['first_seconds'] + (budget - 1) * c[k]['steady_seconds']
                            if phase == 'total'
                            else c[k][phase + '_seconds']
                        )
                    )

                def choose(values):
                    return factors[int(values.argmin())]

                first = np.exp(methods['full'][0].predict(f).astype(float))
                choices = {
                    key: fit.predict(m, graph, factors, 'forward', budget)['selected']
                    for key, m in methods.items()
                }
                assert choices['full'] == saved('forward'), (gpu, fw, task)
                choices.update(
                    loop=saved('loop'),
                    both=saved('both'),
                    steady=saved('forward', 'steady'),
                    first=saved('forward', 'first'),
                    direct=choose(direct.predict(f)),
                    no_norm=choose(first + (budget - 1) * np.exp(raw.predict(f).astype(float))),
                    paper=fit.predict(methods['full'], graph, factors, 'forward', budget + 1)['selected'],
                    oracle=min(table, key=table.get),
                    supported=pick(table.get),
                )
                for group, (keep, pair) in drop.items():
                    a, b = [np.exp(m.predict(f[:, keep]).astype(float)) for m in pair]
                    choices['drop_' + group] = choose(a + (budget - 1) * n * b)
                for k in factors:
                    choices['fixed' + str(k)] = k
                choices['static'] = n
                for method, k in choices.items():
                    rows.append(
                        dict(
                            gpu=gpu,
                            framework=fw,
                            task=task,
                            budget=budget,
                            method=method,
                            k=k,
                            seconds=table[k],
                            regret_pct=100 * (table[k] / min(table.values()) - 1),
                            speedup=table[1] / table[k],
                        )
                    )
    if len(data) != 42:
        raise ValueError('Expected 42 complete sweeps')
    for file in ['cases', 'summary']:
        with (out / (file + '.csv')).open('w') as fp:
            if file == 'cases':
                results = rows
            else:
                results = []
                budget = 1000
                for group in [
                    'all',
                    'main',
                    'rtx4090-jax',
                    'rtx4090-torch',
                    'v100-jax',
                    'v100-torch',
                    'a800-jax',
                    'a800-torch',
                ]:
                    for method in sorted({r['method'] for r in rows}):
                        subset = [
                            r
                            for r in rows
                            if r['budget'] == budget
                            and r['method'] == method
                            and (
                                group == 'all'
                                or (group == 'main' and r['gpu'] != 'a800')
                                or r['gpu'] + '-' + r['framework'] == group
                            )
                        ]
                        if not subset:
                            continue
                        loss = [r['regret_pct'] for r in subset]
                        results.append(
                            dict(
                                group=group,
                                budget=budget,
                                method=method,
                                cases=len(loss),
                                mean_regret_pct=round(st.mean(loss), 3),
                                worst_pct=round(max(loss), 3),
                                within5=sum(x <= 5 for x in loss),
                                geomean_speedup=round(st.geometric_mean(r['speedup'] for r in subset), 7),
                            )
                        )
            writer = csv.DictWriter(fp, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results'))
    run(parser.parse_args().root)
