"""Check saved application predictions and rescore them at a new training budget.

Load the application graphs and model pairs, then reproduce every candidate
time and selected factor at the original budget recorded in the manifest.
Print predictions for the requested budget as JSON. Replay needs no new
GPU measurements or retraining.

    python -m cost_model.replay results/raw/synthetic/a800 results/models/a800/jax-model --budget 100
"""

import argparse
import json
from pathlib import Path

import xgboost as xgb

from .fit import features, predict, read


def restore(folder, variant):
    """Load the first-iteration and steady-state regressors in prediction order."""
    models = []
    for phase in ('first', 'steady'):
        model = xgb.XGBRegressor(n_jobs=1)
        model.load_model(folder / f'{variant}-{phase}.json')
        models.append(model)
    return models


def replay(root, folder, variant, budget):
    """Return candidate times and the selected factor for each application.

    The manifest budget is the reference for checking the saved predictions.
    The requested budget determines the results returned to the caller.
    """
    manifest = read(folder / 'manifest.json')
    framework = manifest['framework']
    records = read(root / f'{framework}-graph.json')['rows']
    models = restore(folder, variant)
    results = {}
    for task, expected in manifest['variants'][variant]['predictions'].items():
        trace = records[task]
        factors = [factor for factor in manifest['factors'] if factor <= trace['steps']]
        # The regressors consume positional columns, so feature order matters.
        if list(features(trace, 1, variant)) != manifest['variants'][variant]['features']:
            raise ValueError('Feature schema changed')
        # Check every candidate time as well as the selected factor at the
        # original budget. A changed model can still choose the same factor.
        prediction = predict(models, trace, factors, variant, manifest['budget'])
        if prediction != expected:
            raise ValueError('Saved model does not reproduce predictions')
        # Reuse both models. Only the weighting changes with budget B:
        # total = first + (B - 1) * steady.
        results[task] = predict(models, trace, factors, variant, budget)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory containing the saved framework graph JSON')
    parser.add_argument('folder', type=Path, help='Directory containing manifest.json and the regressors')
    parser.add_argument('--budget', type=int, default=1000,
                        help='Training iteration budget for rescoring (default: 1000)')
    args = parser.parse_args()
    if args.budget < 1:
        parser.error('Budget must be positive')
    result = {}
    for variant in read(args.folder / 'manifest.json')['variants']:
        result[variant] = dict(budget=args.budget, predictions=replay(args.root, args.folder, variant, args.budget))
    print(json.dumps(result, indent=2, allow_nan=False))
