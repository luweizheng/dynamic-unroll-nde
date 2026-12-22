from pathlib import Path
import unittest

from cost_model.graph_features import describe
from experiments.evaluation.evaluate import phase_errors, report_dir


class TraceTests(unittest.TestCase):
    def test_report_location(self):
        model = Path('other/models/v100/torch-model')
        self.assertEqual(report_dir(model), Path('other/processed/evaluation/v100/torch'))
        self.assertEqual(report_dir(model, Path('reports')), Path('reports'))
        self.assertEqual(report_dir(Path('standalone')), Path('standalone'))

    def test_branches(self):
        graph = describe([('mm', [], ['left'], 32, 64), ('mm', [], ['right'], 32, 64),
                          ('add', ['left', 'right'], ['sum'], 32, 0),
                          ('reduce_sum', ['sum'], ['scalar'], 4, 0)])
        self.assertEqual(graph['depth'], 3)
        self.assertEqual(graph['ops'], 4)
        self.assertEqual(graph['contractions'], 2)
        self.assertEqual(graph['macs'], 128)
        self.assertEqual(graph['reductions'], 1)
        self.assertEqual(graph['output_bytes'], 100)

    def test_phase_errors(self):
        table = {1: dict(first_mean_seconds=2, steady_mean_seconds=0.5, total_mean_seconds=4),
                 4: dict(first_mean_seconds=4, steady_mean_seconds=0.25, total_mean_seconds=5)}
        prediction = dict(candidates=[dict(k=4, first_seconds=3, steady_seconds=0.25, total_seconds=4)])
        errors = phase_errors(prediction, table)
        self.assertAlmostEqual(errors['first'], 0.25)
        self.assertAlmostEqual(errors['steady'], 0)
        self.assertAlmostEqual(errors['total'], 0.2)


if __name__ == '__main__':
    unittest.main()
