"""Measure CPU selection overhead for a configured application and verify the result."""
import argparse
import importlib
import json
from pathlib import Path
import socket
import sys
from time import perf_counter_ns as clock
from types import SimpleNamespace

import numpy as np
import xgboost

from cost_model import graph_features as gf
from cost_model.fit import matrix, read, score
from cost_model.replay import restore


def run(target, framework, index, repeat, *, base=None, budget=None, graphs=None):
    """Time one selection for a zero-based application index in the manifest.

    The backend records the start and end of tracing in marks. Feature
    construction ends at middle, and scoring ends at end. Model loading,
    workload setup and historical checks fall outside total_ms.
    """
    root = Path(__file__).resolve().parents[2]
    if base is None:
        base = root / 'results/models' / target
    if graphs is None and base.parent.name == 'models':
        graphs = base.parent.parent / 'raw/synthetic' / target
    folder = base / (framework + '-model')
    manifest = read(folder / 'manifest.json')
    if manifest['framework'] != framework:
        raise ValueError('Model framework mismatch')
    if budget is None:
        budget = manifest['budget']
    if budget < 1:
        raise ValueError('Budget must be positive')
    expected = manifest['variants']['forward']['predictions']
    task = list(expected)[int(index)]
    name, solver = task.split('/')
    directory, stem = gf.MODULES[name]
    sys.path.insert(0, str(root / directory))
    module = importlib.import_module(framework + '_' + stem)
    config = read(root / 'experiments/configs' / f'{name}.json')
    args = SimpleNamespace(**config['args'])
    # FBSDE counts intervals directly. The other workloads count grid points.
    n = args.num_timesteps - int(name != 'fbsde')
    marks = []
    start = clock()
    models = restore(folder, 'forward')
    load = clock() - start
    graph = gf.workload_features(framework, (module, name, solver), args, n, forward_only=True, marks=marks)
    graph.update(steps=n, batch=args.batch_size)
    factors = [k for k in manifest['factors'] if k <= n]
    inputs = matrix(graph, factors, 'forward')
    middle = clock()
    result = score(models, graph, factors, inputs, budget)
    end = clock()
    # Check the complete feature matrix before comparing the original selection.
    # A different requested budget may legitimately change the selected factor.
    archived = read((graphs or base) / (framework + '-forward.json'))['rows'][task]
    np.testing.assert_array_equal(inputs, matrix(archived, factors, 'forward'))
    baseline = result if budget == manifest['budget'] else score(models, graph, factors, inputs, manifest['budget'])
    if baseline['selected'] != expected[task]['selected']:
        raise ValueError((task, baseline, expected[task]))
    return dict(host=socket.gethostname(), target=target, framework=framework,
                version=sys.modules[framework].__version__, xgb=xgboost.__version__,
                task=task, repeat=int(repeat), k=result['selected'], candidates=len(factors),
                load_ms=load/1e6, graph_ms=(marks[1]-marks[0])/1e6,
                feature_ms=(middle-marks[1])/1e6, prediction_ms=(end-middle)/1e6,
                total_ms=(end-marks[0])/1e6)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', help='GPU label for the trained models')
    parser.add_argument('framework', choices=('jax', 'torch'))
    parser.add_argument('index', type=int, help='Zero-based task index in the model manifest')
    parser.add_argument('repeat', type=int)
    parser.add_argument('--base', type=Path, help='Directory containing model folders')
    parser.add_argument('--graphs', type=Path, help='Directory containing forward traces')
    parser.add_argument('--budget', type=int, help='Training iteration budget (default: model manifest)')
    print(json.dumps(run(**vars(parser.parse_args()))))
