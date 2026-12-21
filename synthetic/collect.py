"""Run a sampling plan on one backend, one benchmark process per task.

Use the same plan for JAX and PyTorch with separate output directories.
The plan selects verification or timing. Each task runs one workload at
one unroll factor for one repetition and writes its own record and log.

Use --dry-run to preview commands without launching workers or creating
results. Use --resume to validate completed records and run missing tasks.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tempfile

from .dynamics import Problem


def jobs(plan):
    """Expand a plan into shuffled (workload ID, problem, factor, repeat) tuples.

    Assign one-based IDs before shuffling so filenames identify the same
    workloads across backends, execution orders and shards.
    """
    if type(plan['num_iters']) is not int or plan['num_iters'] < 2:
        raise ValueError('Timing needs a first and at least one subsequent update')
    if any(type(value) is not int for value in [plan['repeats'], *plan['factors']]):
        raise ValueError('Use integer repeats and factors')
    tasks = []
    seen = set()
    for config in plan['problems']:
        problem = Problem(**config)
        if problem in seen:
            raise ValueError('Duplicate configuration')
        seen.add(problem)
        for factor in plan['factors']:
            problem.features(factor)
            for repeat in range(1, plan['repeats'] + 1):
                tasks.append((len(seen), problem, factor, repeat))
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError('Empty or duplicated sampling plan')
    random.Random(plan['order_seed']).shuffle(tasks)
    return tasks


def run_task(command, log_path, target, env):
    """Run one worker and capture both output streams in its log.

    The command already includes the target path. Alternative runners also
    receive it separately so they can manage the result file directly.
    """
    with log_path.open('w') as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main(runner=run_task):
    """Validate the plan, select this shard and dispatch its tasks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('framework', choices=('jax', 'torch'))
    parser.add_argument('plan', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--verify', action='store_true', help='Require a verification plan')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--dry-run', action='store_true',
                      help='Validate the plan and print commands without reading or writing results')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    tasks = jobs(plan)
    if plan.get('mode') not in ('verify', 'timing'):
        parser.error('Set mode to verify or timing in the sampling plan')
    if args.verify and plan['mode'] != 'verify':
        parser.error('Expected a verification plan')
    if plan['mode'] == 'verify' and plan['repeats'] != 1:
        parser.error('Verification needs only one repeat')
    if not 0 <= args.shard_index < args.num_shards:
        parser.error('Invalid shard')
    if not args.dry_run:
        if args.resume and args.out.exists():
            if json.loads((args.out / 'plan.json').read_text()) != plan:
                parser.error('Existing plan differs')
        else:
            args.out.mkdir(parents=True, exist_ok=False)
            (args.out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    failures = []
    # Every shard reconstructs the same shuffled list and takes every Nth task.
    for index, problem, factor, repeat in tasks[args.shard_index::args.num_shards]:
        stem = f'p{index}-{problem.pattern}-k{factor}-r{repeat}'
        target = args.out / (stem + '.json')
        if args.resume and target.exists():
            # A completed verification task needs both the record and the
            # arrays used later for cross-framework comparisons.
            from .audit import check_row

            check_row(json.loads(target.read_text()), problem, factor, plan, args.framework, plan['mode'])
            if plan['mode'] == 'verify' and not target.with_suffix('.npz').exists():
                raise ValueError(f'Missing verification arrays for {stem}')
            continue
        command = [sys.executable, str(Path(__file__).with_name('benchmark.py')),
                   args.framework, problem.pattern, '--output', str(target),
                   '--num-iters', str(plan['num_iters']), '--unroll', str(factor)]
        for key, value in asdict(problem).items():
            if key != 'pattern':
                command.extend(['--' + key, str(value)])
        if plan['mode'] == 'verify':
            command.append('--verify')
        if args.dry_run:
            print(shlex.join(command))
            continue
        print(stem, flush=True)
        # Isolate compiler caches so earlier tasks cannot warm up later ones.
        with tempfile.TemporaryDirectory() as cache:
            env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache, TRITON_CACHE_DIR=cache + '/triton',
                       JAX_ENABLE_COMPILATION_CACHE='false')
            try:
                runner(command, target.with_suffix('.log'), target, env)
            except subprocess.CalledProcessError as error:
                print(f'FAILED {stem}: exit {error.returncode}', flush=True)
                failures.append(stem)
    if failures:
        sys.exit('Failed tasks: ' + ', '.join(failures))


if __name__ == '__main__':
    main()
