"""Exercise user-defined steps without requiring archived experiments or a GPU."""
from importlib.util import find_spec
import unittest
from unittest.mock import Mock, patch

import numpy as np


@unittest.skipUnless(find_spec('xgboost'), 'Online selection requires XGBoost')
class OnlineTests(unittest.TestCase):
    def make_tuner(self, framework, factors=(1, 4, 8)):
        from cost_model.online import Autotuner
        from cost_model.fit import features

        graph = dict(batch=2, steps=4, carry=6, output=6,
                     forward=dict(macs=18, output_bytes=24, ops=1, depth=1,
                                  contractions=1, reductions=0))
        columns = list(features(graph, 1, 'forward'))
        manifest = dict(framework=framework, factors=factors,
                        variants={'forward': dict(features=columns)})
        first, steady = Mock(), Mock()
        first.predict.return_value = np.log([1., 4.])
        steady.predict.return_value = np.log([0.25, 0.0625])
        with patch('cost_model.online.read', return_value=manifest), \
                patch('cost_model.online.restore', return_value=(first, steady)):
            return Autotuner(framework, 'model')

    def exercise(self, framework, ones):
        from cost_model.graph_features import step_features

        tuner = self.make_tuner(framework)
        state = ones((2, 3))
        weight = ones((3, 3))
        dt = ones(())

        def step(y, h):
            updated = y + h * (y @ weight)
            return updated, updated

        def coupled(pair, h):
            y, z = pair
            return (y + h * (z @ weight), z), None

        for fn, initial, sizes in [(step, state, (6, 6)), (coupled, (state, state), (12, 0))]:
            trace = step_features(framework, fn, initial, dt)
            self.assertEqual((trace['carry'], trace['output']), sizes)
            self.assertEqual(trace['forward']['macs'], 18)
            for budget, expected in [(1, 1), (1000, 4)]:
                factor = tuner.select(fn, initial, dt, batch_size=2, num_steps=4,
                                      training_iteration_budget=budget)
                self.assertEqual(factor, expected)
            inputs = tuner.models[0].predict.call_args.args[0]
            self.assertEqual(inputs.shape, (2, 17))
            np.testing.assert_array_equal(inputs[:, 4], [1, 4])

    @unittest.skipUnless(find_spec('jax'), 'Requires JAX')
    def test_jax(self):
        import jax.numpy as jnp
        self.exercise('jax', jnp.ones)

    @unittest.skipUnless(find_spec('torch'), 'Requires PyTorch')
    def test_torch(self):
        import torch
        self.exercise('torch', torch.ones)

    def test_invalid_inputs(self):
        from cost_model.online import Autotuner
        with patch('cost_model.online.read', return_value={'framework': 'torch'}):
            with self.assertRaisesRegex(ValueError, 'framework mismatch'):
                Autotuner('jax', 'model')
        tuner = self.make_tuner('jax', factors=(8,))
        for budget, error in [(0, 'positive integer'), (1, 'No eligible')]:
            with self.assertRaisesRegex(ValueError, error):
                tuner.select(None, None, None, batch_size=2, num_steps=4,
                             training_iteration_budget=budget)
