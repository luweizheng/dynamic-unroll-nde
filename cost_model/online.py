"""Select an unroll factor for a user-defined JAX or PyTorch step.

Create one Autotuner per framework and target GPU using the model directory
written by cost_model.fit. Each select call traces one forward step and
scores all eligible factors for the requested number of training iterations.
The first iteration includes compilation, so the best factor can change
with the training budget.
"""

from pathlib import Path

from .fit import features, matrix, read, score
from .graph_features import step_features
from .replay import restore


class Autotuner:
    """Load a platform's forward regressors once and reuse them across calls."""

    def __init__(self, framework, model_dir):
        """Read the candidate grid and ordered feature names from the training manifest.

        Choose a model directory trained for the intended GPU and framework.
        The caller can reuse this instance for different steps and budgets.
        """
        if framework not in ('jax', 'torch'):
            raise ValueError('Expected jax or torch')
        folder = Path(model_dir)
        manifest = read(folder / 'manifest.json')
        if framework != manifest['framework']:
            raise ValueError('Model framework mismatch')
        self.framework = framework
        self.factors = manifest['factors']
        self.columns = manifest['variants']['forward']['features']
        self.models = restore(folder, 'forward')

    def select(self, step, initial_state, step_input, *, batch_size, num_steps,
               training_iteration_budget):
        """Return the factor with the lowest predicted total training time.

        step(state, step_input) must return (next_state, output). Supply one
        representative input and use None for a terminal-only readout.
        The step should be deterministic and free of side effects during tracing.
        """
        for name, value in (('batch_size', batch_size), ('num_steps', num_steps),
                            ('training_iteration_budget', training_iteration_budget)):
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        # Nondivisible factors are valid. The feature row includes the remainder.
        factors = [k for k in self.factors if 1 <= k <= num_steps]
        if not factors:
            raise ValueError('No eligible unroll factors')
        # Trace once per call. Only the loop and block features vary across factors.
        graph = step_features(self.framework, step, initial_state, step_input)
        graph.update(batch=batch_size, steps=num_steps)
        # Check column order before passing a positional matrix to XGBoost.
        if list(features(graph, 1, 'forward')) != self.columns:
            raise ValueError('Feature schema changed')
        inputs = matrix(graph, factors, 'forward')
        return score(self.models, graph, factors, inputs, training_iteration_budget)['selected']
