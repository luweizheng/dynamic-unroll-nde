"""Replay frozen predictions on validated search results, never fit on application data."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from cost_model.graph_features import MODULES
from experiments.search.summarize_unroll_results import summarize

ROOT = Path(__file__).resolve().parents[2]


def report_dir(model, output_dir=None):
    """Route bundled model reports outside the immutable checkpoint directory."""
    if output_dir is not None:
        return output_dir
    if model.parent.parent.name == 'models' and model.name.endswith('-model'):
        return model.parent.parent.parent / 'processed/evaluation' / model.parent.name / model.name.removesuffix('-model')
    return model


def measured(root, framework, task, graph, budget, version, gpu, search_root=None):
    """Validate the sweep configuration and source hashes before summarizing timings.

    Some historical runs used archived FBSDE code or JAX launch scripts.
    The archive must match the hash recorded at measurement time.
    """
    workload, solver = task.split('/')
    folder, stem = MODULES[workload]
    if search_root is None and root.parent.name == 'synthetic' and root.parent.parent.name == 'raw':
        search_root = root.parent.parent / 'unroll-search'
    search = search_root or root / 'search'
    relative = Path(gpu) / framework / workload / solver
    if search_root is None and not (search / relative / 'manifest.json').exists():
        search = ROOT / 'results/raw/unroll-search'
    path = search / relative
    plan = json.loads((path / 'manifest.json').read_text())
    if (plan['framework_version'] != version or plan['config']['num_iters'] != budget
            or plan['status'] != 'current' or plan['repeats'] != 3
            or plan['integration_steps'] != graph['steps'] or plan['config']['batch_size'] != graph['batch']):
        raise ValueError(f'Incompatible search: {task}')
    if graph['source_sha256'] != plan['source_sha256'][f'{framework}_{stem}.py']:
        raise ValueError('Wrong step source')
    for name, digest in plan['source_sha256'].items():
        # Historical sweeps can pin an older source revision alongside the data.
        source = path / 'sources' / name
        if not source.exists():
            source = ROOT / folder / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source differs: {source}')
    summary = summarize(path, search)
    return {row['k']: row for row in summary['results']}


def metrics(rows):
    """Aggregate task-level regrets, selection counts and geometric mean speedup."""
    values = [row['regret'] for row in rows]
    return dict(mean_regret=statistics.mean(values), worst_regret=max(values),
                within_5pct=sum(value <= 0.05 for value in values),
                mean_supported_regret=statistics.mean(row['supported_regret'] for row in rows),
                exact=sum(row['selected'] == row['best'] for row in rows),
                faster_than_k1=sum(row['speedup'] > 1 for row in rows),
                geomean_speedup=statistics.geometric_mean(row['speedup'] for row in rows))


def phase_errors(prediction, table):
    """Average abs(predicted / measured - 1) over factors for each timing phase.

    Errors are fractions, so 0.05 represents a 5% error.
    """
    result = {}
    for phase in ('first', 'steady', 'total'):
        errors = []
        for item in prediction['candidates']:
            actual = table[item['k']][f'{phase}_mean_seconds']
            errors.append(abs(item[f'{phase}_seconds'] / actual - 1))
        result[phase] = statistics.mean(errors)
    return result


def gpu_name(device):
    if device == 'NVIDIA A800' or device.startswith(('NVIDIA A800-', 'NVIDIA A800 ')):
        return 'a800'
    return {'Tesla V100-PCIE-32GB': 'v100', 'NVIDIA GeForce RTX 4090': 'rtx4090'}[device]


def evaluate(root, model, transfer_from=None, *, search_root=None, transfer_graphs=None):
    """Evaluate seven workload and solver pairs for one framework on one GPU.

    By default, use the predictions saved during training. For cross-GPU
    transfer, verify the source model on its original traces before scoring
    the target traces. Both modes use measured times from the target GPU.
    """
    manifest = json.loads((model / 'manifest.json').read_text())
    framework = manifest['framework']
    traces = json.loads((root / f'{framework}-graph.json').read_text())['rows']
    device, version = manifest['environment'][:2]
    target = gpu_name(device)
    if transfer_from:
        from cost_model.fit import predict
        from cost_model.replay import replay, restore

        source = json.loads((transfer_from / 'manifest.json').read_text())
        if (source['framework'] != framework or source['environment'][0] == device
                or source['factors'] != manifest['factors'] or source['budget'] != manifest['budget']):
            raise ValueError('Transfer requires another GPU with the same framework, grid and budget')
        for name, variant in manifest['variants'].items():
            if source['variants'][name]['features'] != variant['features']:
                raise ValueError('Incompatible feature schema')
            replay(transfer_graphs or transfer_from.parent, transfer_from, name, manifest['budget'])
            models = restore(transfer_from, name)
            for task in variant['predictions']:
                graph = traces[task]
                factors = [factor for factor in source['factors'] if factor <= graph['steps']]
                variant['predictions'][task] = predict(models, graph, factors, name, source['budget'])
    tasks = {}
    for task, graph in traces.items():
        if '/' not in task:
            continue
        tasks[task] = measured(root, framework, task, graph, manifest['budget'], version, target, search_root)
    if len(tasks) != 7:
        raise ValueError('Incomplete application suite')
    variants = {}
    for name in [*manifest['variants'], 'fixed-1', 'fixed-2', 'fixed-4']:
        rows = []
        for task, table in tasks.items():
            candidates = [factor for factor in manifest['factors'] if factor <= traces[task]['steps']]
            if name.startswith('fixed-'):
                selected = int(name.split('-')[1])
            else:
                prediction = manifest['variants'][name]['predictions'][task]
                if candidates != [item['k'] for item in prediction['candidates']]:
                    raise ValueError('Wrong candidate set')
                selected = prediction['selected']
            if selected not in candidates:
                raise ValueError('Unsupported prediction')
            times = {factor: row['total_mean_seconds'] for factor, row in table.items()}
            # T(k) is the measured mean total training time. Exhaustive search
            # can include additional factors outside the model's candidate set.
            # regret = T(selected) / min T(k) - 1 over all measured factors.
            # supported_regret restricts the minimum to model candidates.
            # speedup = T(1) / T(selected).
            best = min(times, key=times.get)
            supported = min(candidates, key=times.get)
            errors = None if name.startswith('fixed-') else phase_errors(prediction, table)
            rows.append(dict(task=task, selected=selected, best=best, supported_best=supported,
                             mape=errors, trace_seconds=traces[task]['trace_seconds'],
                             best_std_seconds=table[best]['total_std_seconds'],
                             selected_std_seconds=table[selected]['total_std_seconds'],
                             selected_seconds=times[selected], best_seconds=times[best],
                             regret=times[selected] / times[best] - 1,
                             supported_regret=times[selected] / times[supported] - 1,
                             speedup=times[1] / times[selected], measured=times))
        summary = metrics(rows)
        if not name.startswith('fixed-'):
            # Give each task equal weight regardless of its candidate count.
            summary['macro_mape'] = {phase: statistics.mean(row['mape'][phase] for row in rows)
                                     for phase in ('first', 'steady', 'total')}
        variants[name] = dict(metrics=summary, rows=rows)
    return dict(framework=framework, gpu=target, target_environment=manifest['environment'],
                training_environment=source['environment'] if transfer_from else manifest['environment'],
                search_samples=sum(row['repeats'] for group in tasks.values() for row in group.values()),
                budget=manifest['budget'], variants=variants)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('--transfer-from', type=Path, help='Frozen model directory on the other GPU')
    parser.add_argument('--search-root', type=Path, help='Directory of application sweeps')
    parser.add_argument('--transfer-graphs', type=Path, help='Graph directory of the source platform')
    parser.add_argument('--output-dir', type=Path, help='Directory for evaluation or transfer reports')
    args = parser.parse_args()
    result = evaluate(args.root, args.model, args.transfer_from, search_root=args.search_root,
                      transfer_graphs=args.transfer_graphs)
    filename = 'transfer.json' if args.transfer_from else 'evaluation.json'
    output = report_dir(args.model, args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / filename).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for name, variant in result['variants'].items():
        print(name, variant['metrics'])
        if not name.startswith('fixed-'):
            for row in variant['rows']:
                print(row['task'], row['selected'], row['best'], round(100 * row['regret'], 2))
