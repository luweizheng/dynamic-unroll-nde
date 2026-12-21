"""Exercise the two search CLIs on a portable, single-factor training record."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class SearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name)
        self.root = self.batch / 'custom-output'
        self.sample = self.batch / 'search-k1-r1.json'
        self.sample.write_text(json.dumps(dict(
            framework='torch', torch='test', workload='node', solver='euler',
            implementation='gadus', integration_steps=2, num_iters=2, unroll=1,
            subsequent_iterations=1, first_iteration_seconds=3, subsequent_seconds=1,
            total_seconds=4, final_state_finite=True, first_loss=1, final_loss=0.5)))
        self.args = [self.batch, '--root', self.root, '--gpu', 'v100', '--run-id', 'example',
                     '--sources', __file__, '--factors', '1', '--repeats', '1']

    def invoke(self, module, *args, success=True):
        proc = subprocess.run([sys.executable, '-m', 'experiments.search.' + module, *args],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode == 0, success, proc.stderr)
        return proc.stderr

    def test_round_trip_and_tampering(self):
        self.invoke('import_unroll_results', *self.args)
        index = self.root / 'summary.csv'
        expected = index.read_bytes()
        index.unlink()
        self.invoke('summarize_unroll_results', self.root)
        self.assertEqual(index.read_bytes(), expected)
        with index.open() as f:
            row, = csv.DictReader(f)
        self.assertEqual(float(row['total_mean_seconds']), 4)
        self.assertIn('FileExistsError', self.invoke('import_unroll_results', *self.args, success=False))
        sample = self.root / 'v100/torch/node/euler/results/k1-r1.json'
        sample.write_text('{}')
        self.assertIn('checksum mismatch', self.invoke('summarize_unroll_results', self.root, success=False))
        self.assertEqual(index.read_bytes(), expected)

    def test_bundle_separates_inputs_and_summaries(self):
        raw = self.root / 'raw/unroll-search'
        output = self.root / 'processed/unroll-search'
        args = self.args.copy()
        args[args.index(self.root)] = raw
        self.invoke('import_unroll_results', *args)
        sweep = Path('v100/torch/node/euler')
        self.assertTrue((raw / sweep / 'manifest.json').is_file())
        self.assertTrue((output / sweep / 'summary.json').is_file())
        self.assertFalse(list(raw.rglob('summary.*')))
        before = {p: p.read_bytes() for p in raw.rglob('*') if p.is_file()}
        (output / 'summary.csv').unlink()
        self.invoke('summarize_unroll_results', raw)
        self.assertTrue((output / 'summary.csv').is_file())
        self.assertEqual(before, {p: p.read_bytes() for p in raw.rglob('*') if p.is_file()})

    def test_incomplete_batch_is_not_published(self):
        self.args[-1] = '2'
        self.invoke('import_unroll_results', *self.args, success=False)
        self.assertFalse(list(self.root.rglob('manifest.json')))
        self.assertFalse((self.root / 'summary.csv').exists())
