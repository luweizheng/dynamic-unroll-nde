"""Validate all 420 selections and aggregate independent wall-clock intervals."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def run(root):
    output = root / 'processed/online-overhead'
    metrics = ['graph_ms', 'feature_ms', 'prediction_ms', 'total_ms', 'load_ms']
    cases, summary = [], []

    def aggregate(rows):
        return {name: median(r[name] for r in rows) for name in metrics}

    for target in ('rtx4090', 'v100', 'a800'):
        for framework in ('jax', 'torch'):
            path = root / 'raw/online-overhead' / f'{target}-{framework}.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            folder = root / 'models' / target
            meta = json.loads((folder / f'{framework}-model/manifest.json').read_text())
            preds = meta['variants']['forward']['predictions']
            assert len(rows) == 70 and len(preds) == 7
            for r in rows:
                assert (r['target'], r['framework']) == (target, framework)
                assert r['version'] == meta['environment'][1] and r['xgb'] == meta['xgboost']
                assert r['k'] == preds[r['task']]['selected']
                assert r['candidates'] == len(preds[r['task']]['candidates'])
                assert all(r[key] > 0 for key in metrics)
                assert abs(sum(r[key] for key in metrics[:3]) - r['total_ms']) < 1e-6
            for task in preds:
                group = [r for r in rows if r['task'] == task]
                assert sorted(r['repeat'] for r in group) == list(range(1, 11))
                cases.append(
                    dict(
                        target=target,
                        framework=framework,
                        task=task,
                        k=group[0]['k'],
                        **aggregate(group),
                        graph_share_pct=median(100 * r['graph_ms'] / r['total_ms'] for r in group),
                    )
                )
            summary.append(dict(target=target, framework=framework, **aggregate(cases[-7:])))

    output.mkdir(parents=True, exist_ok=True)
    for name, data in [('cases', cases), ('summary', summary)]:
        with (output / (name + '.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            for row in data:
                writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    print('Median graph share (%)', median(r['graph_share_pct'] for r in cases))

    training = root / 'processed/analysis/cases.csv'
    if training.exists():
        with training.open() as f:
            lookup = {
                (r['gpu'], r['framework'], r['task']): r
                for r in csv.DictReader(f)
                if r['method'] == 'full' and r['budget'] == '1000'
            }
        ratios = []
        for row in cases:
            match = lookup[row['target'], row['framework'], row['task']]
            assert int(match['k']) == row['k']
            tune = row['total_ms'] / 1000
            ratios.append(100 * tune / (tune + float(match['seconds'])))
        print('Estimated tuning share (%), median and maximum', median(ratios), max(ratios))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results'))
    run(parser.parse_args().root)
