"""Runner lifecycle tests; fixture timings are fabricated, never benchmark data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.out = self.base / 'out'
        self.config = self.base / 'config.json'
        self.config.write_text(json.dumps(dict(schema=1, repeats=1, unrolls=[1, 2], workloads=[dict(
            id='tiny', kind='mu', args=dict(batch_size=2, hidden_size=4, noise_size=4,
            num_timesteps=7, num_iters=3, width_size=8, depth=2))])))
        self.fake = self.base / 'python'
        self.fake.write_text('#!' + sys.executable + '\n' + '''
import json, os, sys, time
from pathlib import Path
v = dict(zip(sys.argv[2::2], sys.argv[3::2]))
marker = Path(__file__).with_name('mode')
mode = marker.read_text() if marker.exists() else ''
if mode == 'sleep':
    Path(__file__).with_name('started').touch()
    time.sleep(30)
if mode == 'fail': sys.exit(7)
a = {k[2:]: int(x) for k,x in v.items() if k != '--output'}
d = dict(schema='synthetic-v2', backend='gpu', config=a,
features=[0]*13+[a['batch_size'],a['num_timesteps'],a['unroll']],
losses=[1.]*a['num_iters'], subsequent_steps=a['num_iters']-1,
first_step_seconds=1., subsequent_seconds=2., steady_step_seconds=1., total_seconds=3.)
if mode == 'nan': d['losses'][0] = float('nan')
Path(v['--output']).write_text(json.dumps(d))
''')
        self.fake.chmod(0o755)
        self.cmd = [sys.executable, str(ROOT/'collect.py'), '--config', str(self.config),
                    '--output-dir', str(self.out), '--python', str(self.fake), '--gpu', 'fixture']

    def run_collector(self, *args, expected=0):
        p = subprocess.run(self.cmd + list(args), capture_output=True, text=True, timeout=15)
        self.assertEqual(p.returncode, expected, p.stdout+p.stderr)
        return p

    def records(self):
        return [json.loads(x) for x in (self.out/'runs.jsonl').read_text().splitlines()]

    def test_dry_run(self):
        p = self.run_collector('--dry-run')
        self.assertEqual(json.loads(p.stdout)['total'], 2)
        self.assertFalse(self.out.exists())

    def test_workload_selection_and_resume(self):
        c = json.loads(self.config.read_text())
        c['workloads'].append(dict(c['workloads'][0], id='other'))
        self.config.write_text(json.dumps(c))
        plan = json.loads(self.run_collector('--workload-ids', 'other', '--dry-run').stdout)
        self.assertEqual(plan['total'], 2)
        self.assertTrue(all(x['workload'] == 'other' for x in plan['plan']))
        self.run_collector('--workload-ids', 'other')
        self.run_collector('--workload-ids', 'other')
        self.assertEqual(len(self.records()), 2)
        manifest = json.loads((self.out/'manifest.json').read_text())
        self.assertEqual([x['id'] for x in manifest['identity']['config']['workloads']], ['other'])
        self.assertIn('Resume rejected', self.run_collector(expected=2).stderr)
        self.assertIn('Resume rejected', self.run_collector('--workload-ids', 'tiny', expected=2).stderr)

    def test_unknown_workload_selection(self):
        self.assertIn('Unknown workload IDs',
                      self.run_collector('--workload-ids', 'missing', expected=2).stderr)
        self.assertFalse(self.out.exists())

    def test_success_resume_corruption_and_partial_journal(self):
        self.run_collector()
        self.run_collector()
        self.assertEqual(len(self.records()), 2)
        next((self.out/'results').glob('*.json')).write_text('{}')
        with (self.out/'runs.jsonl').open('a') as f: f.write('{"id":')
        self.run_collector()
        self.assertEqual(len(self.records()), 3)
        self.assertEqual(json.loads((self.out/'status.json').read_text())['completed'], 2)
        self.assertEqual(len(list(self.out.glob('journal-tail-*'))), 1)

    def test_failure_and_retry(self):
        (self.base/'mode').write_text('fail')
        self.run_collector(expected=1)
        self.assertTrue(all(x['returncode']==7 and not x['valid'] for x in self.records()))
        (self.base/'mode').unlink()
        self.run_collector()
        self.assertEqual(len(self.records()), 4)

    def test_nonfinite_rejected(self):
        (self.base/'mode').write_text('nan')
        self.run_collector(expected=1)
        self.assertEqual(list((self.out/'results').glob('*')), [])

    def test_timeout(self):
        (self.base/'mode').write_text('sleep')
        self.run_collector('--timeout', '0.1', expected=1)
        self.assertTrue(all(x['returncode']==124 for x in self.records()))

    def test_interrupt_lock_and_resume(self):
        (self.base/'mode').write_text('sleep')
        p = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.addCleanup(lambda: p.kill() if p.poll() is None else None)
        deadline = time.monotonic()+5
        while not (self.base/'started').exists() and time.monotonic()<deadline: time.sleep(.02)
        self.assertTrue((self.base/'started').exists())
        self.run_collector(expected=2)
        p.terminate()
        _, err = p.communicate(timeout=10)
        self.assertEqual(p.returncode, 130, err)
        self.assertTrue(json.loads((self.out/'status.json').read_text())['interrupted'])
        (self.base/'mode').unlink()
        self.run_collector()
        self.assertEqual(json.loads((self.out/'status.json').read_text())['completed'], 2)

    def test_identity_rejection(self):
        self.run_collector()
        c = json.loads(self.config.read_text()); c['repeats']=2
        self.config.write_text(json.dumps(c))
        self.assertIn('Resume rejected', self.run_collector(expected=2).stderr)

    def test_invalid_config(self):
        c = json.loads(self.config.read_text()); c['unrolls']=[0]
        self.config.write_text(json.dumps(c))
        self.run_collector(expected=2)
        self.assertFalse(self.out.exists())


if __name__ == '__main__': unittest.main()
