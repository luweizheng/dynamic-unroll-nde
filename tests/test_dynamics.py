from dataclasses import asdict
import hashlib
import json
import shlex
from pathlib import Path
import unittest
from unittest.mock import patch
import tempfile

import numpy as np

from synthetic.audit import batch_folders, check_row
from synthetic.collect import jobs, main
from synthetic.design import design
from synthetic.dynamics import Problem, dynamics


CONFIGS = Path(__file__).resolve().parents[1] / 'synthetic' / 'configs'
PILOT = Path(__file__).parent / 'fixtures' / 'pilot.json'


class SyntheticTest(unittest.TestCase):
    def test_source_compatibility(self):
        problem = Problem('ode')
        hashes = {name: hashlib.sha256((CONFIGS.parent / name).read_bytes()).hexdigest()
                  for name in ('benchmark.py', 'dynamics.py')}
        row = dict(schema='synthetic-v3', problem=asdict(problem), unroll=1,
                   features=problem.features(1), mode='verify', framework='jax',
                   compiled_optimizer=True, num_iters=1, passed=True, source_sha256=hashes)

        def validate():
            check_row(row, problem, 1, {}, 'jax', 'verify')

        validate()
        hashes['benchmark.py'] = '1b7b5a726e7c02214223b261948bc060810a17fa8b557336d1774a1ccf2c5b65'
        validate()
        hashes['dynamics.py'] = 'cadfd6545ab7339293e10fcca6da7b656174dc9e5ce069d18fe61012da9c7882'
        validate()
        for name in hashes:
            with patch.dict(hashes, {name: '0' * 64}), self.assertRaisesRegex(ValueError, name):
                validate()

        read_bytes = Path.read_bytes

        def modified_source(path):
            if path.name == 'dynamics.py':
                return b'changed model logic'
            return read_bytes(path)

        with patch.object(Path, 'read_bytes', modified_source), self.assertRaisesRegex(ValueError, 'dynamics.py'):
            validate()

    def test_audit_batch_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fit = root / 'jax-fit', root / 'torch-fit'
            pilot = root / 'jax-pilot', root / 'torch-pilot'
            self.assertEqual(batch_folders(root, 'timing'), fit)
            for path in pilot:
                path.mkdir()
            self.assertEqual(batch_folders(root, 'timing'), pilot)
            for path in fit:
                path.mkdir()
                self.assertEqual(batch_folders(root, 'timing'), fit)
            self.assertEqual(batch_folders(root, 'verify'), (root / 'jax-check', root / 'torch-check'))

    def test_dry_run(self):
        plan = CONFIGS / 'verify.json'
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'no outputs'
            argv = ['collect.py', 'torch', str(plan), str(out), '--dry-run', '--num-shards', '2']
            with patch('sys.argv', argv), patch('builtins.print') as log, patch('subprocess.run') as run:
                main()
            run.assert_not_called()
            self.assertFalse(out.exists())
            self.assertEqual(log.call_count, 4)
            for call in log.call_args_list:
                command = shlex.split(call.args[0])
                self.assertEqual(Path(command[1]).resolve(), CONFIGS.parent / 'benchmark.py')
                self.assertEqual(command[2], 'torch')
                self.assertIn('--verify', command)

    def test_workload_configurations(self):
        shared = json.loads((CONFIGS / 'shared.json').read_text())
        specific = json.loads((CONFIGS / 'pattern_specific.json').read_text())['problems']
        self.assertEqual(len(shared['templates']), 8)
        self.assertEqual(len(shared['profiles']), 4)
        self.assertEqual(len(specific), 16)
        problems = design()['problems']
        self.assertEqual(problems[:16], specific)
        for index, profile in enumerate(shared['profiles']):
            start = 16 + index * 8
            for template, problem in zip(shared['templates'], problems[start:start + 8]):
                self.assertEqual(problem['pattern'], template['pattern'])
                self.assertEqual(problem['steps'], profile['steps'])
                if problem['pattern'] in ('dense', 'controlled'):
                    self.assertEqual(problem['channels'], profile['channels'])
                else:
                    self.assertNotIn('channels', problem)

    def test_holdout_split(self):
        held = jobs(json.loads((CONFIGS / 'holdout.json').read_text()))
        training = {row[1] for row in jobs(design())}
        self.assertEqual(len(held), 24)
        self.assertEqual(len({row[1] for row in held}), 4)
        self.assertTrue(training.isdisjoint(row[1] for row in held))
        self.assertEqual({(factor, repeat) for _, _, factor, repeat in held},
                         {(factor, repeat) for factor in (1, 2, 4) for repeat in (1, 2)})

    def test_plans(self):
        for plan, count in [(CONFIGS / 'verify.json', 7), (PILOT, 8)]:
            with tempfile.TemporaryDirectory() as folder, patch('synthetic.collect.subprocess.run') as run:
                with patch('sys.argv', ['collect.py', 'jax', str(plan), folder + '/results']):
                    main()
                self.assertEqual(run.call_count, count)
                for invocation in run.call_args_list:
                    self.assertEqual('--verify' in invocation.args[0], plan.stem == 'verify')
                self.assertEqual(json.loads((Path(folder) / 'results/plan.json').read_text()),
                                 json.loads(plan.read_text()))

    def test_sampling_design(self):
        plan = design()
        self.assertEqual(plan['factors'], [1, 2, 4, 5, 8, 10, 16, 20])
        configs = jobs(plan)
        self.assertEqual(len(configs), 384)
        for count in (2, 24):
            self.assertEqual(len({task for shard in range(count) for task in configs[shard::count]}), 384)
        self.assertEqual(len({row[1] for row in configs}), 48)
        self.assertEqual(len(jobs(design(stability=True))), 24)

    def test_shards_and_resume(self):
        plan = PILOT
        with tempfile.TemporaryDirectory() as folder, patch('synthetic.collect.subprocess.run') as run:
            paths = []
            for shard in range(3):
                argv = ['collect.py', 'torch', str(plan), folder + '/out', '--resume',
                        '--shard-index', str(shard), '--num-shards', '3']
                with patch('sys.argv', argv):
                    main()
                for invocation in run.call_args_list:
                    command = invocation.args[0]
                    paths.append(Path(command[command.index('--output') + 1]))
                run.reset_mock()
            self.assertEqual(len(paths), len(set(paths)))
            self.assertEqual(len(paths), 8)
            paths[-1].write_text('{}')
            with patch('sys.argv', argv), self.assertRaises(KeyError):
                main()
            with patch('sys.argv', argv), patch('synthetic.audit.check_row') as check:
                run.reset_mock()
                main()
                self.assertEqual(check.call_count, 1)
                self.assertEqual(run.call_count, 1)

    def test_scalar_euler_maruyama(self):
        for pattern in ('additive', 'diagonal', 'dense'):
            with self.subTest(pattern=pattern):
                problem = Problem(pattern, dim=1, width=1, depth=1, batch=1, steps=4, channels=2)
                params = (np.array([[0.3]]), np.array([0.2]), np.array([[0.5]]), np.array([0.1]))
                state = np.array([[0.4]])
                field = np.tanh(0.32) * 0.5 + 0.1
                if pattern == 'dense':
                    params += (*params[:2], np.array([[0.5, 0.0]]), np.array([0.1, 1.0]))
                    increment = np.array([[0.3, -0.2]])
                    noise = (0.3 * field - 0.2) / np.sqrt(2)
                else:
                    increment = np.array([[0.3]])
                    noise = 0.3
                    if pattern == 'diagonal':
                        params += params
                        noise *= field
                initialize, step = dynamics(problem, params, np.tanh)
                carry, value = step(initialize(state), increment)
                np.testing.assert_allclose(value, 0.4 + field / 4 + 0.2 * noise)
                np.testing.assert_array_equal(carry[0], value)

    def test_gradient_by_central_difference(self):
        problem = Problem('coupled', dim=4, batch=3, depth=3)
        params, state, increments = problem.sample()
        initialize, step = dynamics(problem, tuple(item.astype(float) for item in params), np.tanh)
        state = state.astype(float)
        carry = initialize(state)
        for axis in range(problem.dim):
            perturbation = np.eye(problem.dim)[axis] * 1e-5
            derivative = (initialize(state + perturbation)[1] - initialize(state - perturbation)[1]) / 2e-5
            np.testing.assert_allclose(derivative[:, 0], carry[2][:, axis], atol=1e-8)
        next_carry, residual = step(carry, increments[0])
        noise = 0.4 * state * increments[0]
        driver = (carry[1][:, 0] - np.einsum('ij,ij->i', state, carry[2])) / (20 * problem.steps)
        np.testing.assert_allclose(next_carry[0], state + noise)
        np.testing.assert_allclose(residual[:, 0], next_carry[1][:, 0] - carry[1][:, 0]
                                   - driver - np.einsum('ij,ij->i', carry[2], noise))

    def test_ralston_and_control(self):
        params = (np.ones((1, 1)), np.zeros(1), np.ones((1, 1)), np.zeros(1))
        state = np.array([[0.6]])
        delta = np.array([[0.25]])
        problem = Problem('ode', depth=1, dim=1, width=1, batch=1, solver='ralston')
        initialize, step = dynamics(problem, params, np.tanh)
        first = np.tanh(state)
        second = np.tanh(state + first / 8)
        third = np.tanh(state + 3 * second / 16)
        np.testing.assert_allclose(step(initialize(state), delta)[1],
                                   state + (2 * first + 3 * second + 4 * third) / 36)
        problem = Problem('controlled', depth=1, dim=1, width=1, batch=1, channels=1, readout='terminal')
        initialize, step = dynamics(problem, params, np.tanh)
        carry, output = step(initialize(state), delta)
        self.assertIsNone(output)
        np.testing.assert_allclose(carry[0], state + delta * first)

    def test_descriptors_and_guards(self):
        for pattern in ('ode', 'controlled', 'dense', 'coupled', 'additive', 'diagonal'):
            problem = Problem(pattern, steps=19)
            params, initial, inputs = problem.sample()
            features = problem.features(4)
            self.assertEqual(features['params'], sum(item.size for item in params))
            self.assertEqual((features['blocks'], features['remainder']), (4, 3))
            initialize, step = dynamics(problem, params, np.tanh)
            carry, output = step(initialize(initial), inputs[0])
            self.assertEqual(features['carry_elements'], sum(item.size for item in carry))
            self.assertEqual(features['output_elements'], output.size)
        with self.assertRaises(ValueError):
            Problem('dense', solver='ralston')
        with self.assertRaises(ValueError):
            Problem('coupled', readout='terminal')
        with self.assertRaises(ValueError):
            Problem('ode').features(20)


if __name__ == '__main__':
    unittest.main()
