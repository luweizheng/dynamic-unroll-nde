"""Exercise replay with deterministic regressors and no archived experiments."""
from importlib.util import find_spec
import unittest
from unittest.mock import Mock, patch

import numpy as np


@unittest.skipUnless(find_spec('xgboost'), 'Cost model tests require XGBoost')
class ReplayTests(unittest.TestCase):
    def setUp(self):
        from cost_model import replay

        self.module = replay
        self.graph = dict(steps=4, batch=8, carry=16, output=2)
        self.task = 'node/euler'
        # k=1 starts faster, but k=4 has a lower steady-state cost.
        models = [Mock(), Mock()]
        models[0].predict.return_value = np.log([1., 4.])
        models[1].predict.return_value = np.log([0.25, 0.0625])
        self.saved = replay.predict(models, self.graph, [1, 4], 'loop', 1000)
        self.columns = list(replay.features(self.graph, 1, 'loop'))
        variant = dict(features=self.columns, predictions={self.task: self.saved})
        self.manifest = dict(framework='jax', factors=[1, 4, 8], budget=1000,
                             variants={'loop': variant})
        self.models = models

    def run_replay(self, budget):
        from pathlib import Path

        records = dict(rows={self.task: self.graph})
        with patch.object(self.module, 'read', side_effect=[self.manifest, records]), \
                patch.object(self.module, 'restore', return_value=self.models):
            return self.module.replay(Path('results'), Path('model'), 'loop', budget)[self.task]

    def test_budget_changes_selection(self):
        self.assertEqual(self.run_replay(1000), self.saved)
        self.assertEqual(self.saved['selected'], 4)
        short = self.run_replay(1)
        self.assertEqual(short['selected'], 1)
        self.assertEqual([row['k'] for row in short['candidates']], [1, 4])
        for row in short['candidates']:
            self.assertEqual(row['total_seconds'], row['first_seconds'])

    def test_rejects_reordered_features(self):
        self.columns.reverse()
        with self.assertRaisesRegex(ValueError, 'Feature schema changed'):
            self.run_replay(1)

    def test_rejects_changed_candidate_time(self):
        self.saved['candidates'][0]['total_seconds'] += 1
        with self.assertRaisesRegex(ValueError, 'does not reproduce predictions'):
            self.run_replay(1)
