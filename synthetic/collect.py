"""Sequential, resumable collection. Run under nohup or a Slurm allocation."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
FIELDS = ('batch_size', 'hidden_size', 'noise_size', 'num_timesteps', 'num_iters')


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def expand(config):
    if config.get('schema') != 1:
        raise ValueError('Unsupported configuration schema')
    ks = config['unrolls']
    repeats = config['repeats']
    if not ks or len(set(ks)) != len(ks) or any(type(k) is not int or k < 1 for k in ks):
        raise ValueError('unrolls must be unique positive integers')
    if type(repeats) is not int or repeats < 1:
        raise ValueError('repeats must be positive')
    ids, base = set(), []
    for item in config['workloads']:
        name, kind, args = item['id'], item['kind'], item['args']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in ids:
            raise ValueError('Invalid or duplicate workload id')
        ids.add(name)
        if kind not in ('mu', 'mu_sigma'):
            raise ValueError('Unknown workload kind')
        network = ('width_size', 'depth') if kind == 'mu' else ('mu_width_size', 'sigma_width_size', 'mu_depth', 'sigma_depth')
        if set(args) != set(FIELDS + network):
            raise ValueError('Missing or unexpected workload arguments')
        if any(type(v) is not int or v < 1 for v in args.values()) or args['num_iters'] < 2:
            raise ValueError('Arguments must be positive integers; num_iters >= 2')
        if max(ks) > args['num_timesteps']:
            raise ValueError('k must not exceed integration updates')
        for k in ks:
            base.append(dict(workload=name, kind=kind, args=dict(args, unroll=k)))
    if not base:
        raise ValueError('Empty workloads')
    plan = []
    for repeat in range(1, repeats + 1):
        block = [dict(x, repeat=repeat, id=f'{x["workload"]}-k{x["args"]["unroll"]}-r{repeat}') for x in base]
        random.Random(config.get('order_seed', 5678) + repeat).shuffle(block)
        plan.extend(block)
    return plan


def valid_result(path, item):
    try:
        data = json.loads(path.read_text())
        args = item['args']
        if data['schema'] != 'synthetic-v2' or data['backend'] != 'gpu':
            return False
        if any(data['config'].get(k) != v for k, v in args.items()):
            return False
        if len(data['features']) != 16 or data['features'][-3:] != [args['batch_size'], args['num_timesteps'], args['unroll']]:
            return False
        if len(data['losses']) != args['num_iters'] or data['subsequent_steps'] != args['num_iters'] - 1:
            return False
        values = data['features'] + data['losses'] + [data[k] for k in ('first_step_seconds', 'subsequent_seconds', 'steady_step_seconds', 'total_seconds')]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            return False
        first, later, steady = (data[k] for k in ('first_step_seconds', 'subsequent_seconds', 'steady_step_seconds'))
        return (first > 0 and later > 0 and steady > 0
                and math.isclose(steady * data['subsequent_steps'], later, rel_tol=1e-7)
                and math.isclose(first + later, data['total_seconds'], rel_tol=1e-7))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def stop_child(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def collect(args):
    config = json.loads(args.config.read_text())
    # Validate the full file before selecting a subset; preserve canonical order.
    plan = expand(config)
    if args.workload_ids:
        selected = set(args.workload_ids)
        known = {item['id'] for item in config['workloads']}
        unknown = selected - known
        if unknown:
            raise ValueError('Unknown workload IDs: ' + ', '.join(sorted(unknown)))
        config = dict(config, workloads=[item for item in config['workloads']
                                        if item['id'] in selected])
        plan = expand(config)
    python = str(Path(shutil.which(args.python) or args.python).resolve())
    if not Path(python).is_file():
        raise ValueError('--python must name an existing interpreter')
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [Path(__file__), *(ROOT / f'synthetic_{k}_eqx.py' for k in ('mu', 'mu_sigma'))]}
    identity = dict(config=config, sources=sources, python=python,
                    python_sha256=hashlib.sha256(Path(python).read_bytes()).hexdigest(),
                    gpu=args.gpu, host=socket.gethostname())
    if args.dry_run:
        print(json.dumps(dict(total=len(plan), plan=plan), indent=2))
        return 0
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another collector holds this output directory')
        manifest_path = out / 'manifest.json'
        if manifest_path.exists():
            if json.loads(manifest_path.read_text())['identity'] != identity:
                raise ValueError('Resume rejected: configuration/source/interpreter/GPU/host changed; use a new directory')
        else:
            if any(out.glob('results/*.json')) or (out / 'runs.jsonl').exists():
                raise ValueError('Existing results without a manifest; use a new directory')
            write_json(manifest_path, dict(identity=identity, plan=plan, created=time.time()))
        for folder in ('results', 'logs', 'attempts'):
            (out / folder).mkdir(exist_ok=True)
        successes = {}
        journal = out / 'runs.jsonl'
        if journal.exists():
            raw = journal.read_bytes()
            # A crash may interrupt the last append; retain the complete records.
            if raw and not raw.endswith(b'\n'):
                boundary = raw.rfind(b'\n') + 1
                (out / ('journal-tail-' + str(time.time_ns()) + '.bin')).write_bytes(raw[boundary:])
                journal.write_bytes(raw[:boundary])
                raw = raw[:boundary]
            for line in raw.decode().splitlines():
                record = json.loads(line)
                successes[record['id']] = record.get('valid', False)
        def completed():
            return sum(successes.get(x['id'], False) and valid_result(out / 'results' / (x['id'] + '.json'), x) for x in plan)
        def status(current=None, interrupted=False):
            write_json(out / 'status.json', dict(total=len(plan), completed=completed(), current=current,
                       failed_this_invocation=failed, interrupted=interrupted, updated=time.time(), pid=os.getpid()))
        failed = 0
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, JAX_PLATFORM_NAME='gpu',
                   XLA_PYTHON_CLIENT_PREALLOCATE='false', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        for item in plan:
            result = out / 'results' / (item['id'] + '.json')
            if successes.get(item['id'], False) and valid_result(result, item):
                continue
            stamp = f'{item["id"]}-{time.time_ns()}'
            candidate = out / 'attempts' / (stamp + '.json')
            logpath = out / 'logs' / (stamp + '.log')
            command = [python, str(ROOT / f'synthetic_{item["kind"]}_eqx.py')]
            for key, value in item['args'].items():
                command += ['--' + key, str(value)]
            command += ['--output', str(candidate)]
            status(item['id'])
            start = time.time()
            print('START', item['id'], flush=True)
            interrupted = False
            with logpath.open('w') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = child.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    stop_child(child); rc = 124
                except KeyboardInterrupt:
                    stop_child(child); rc = 130; interrupted = True
            valid = rc == 0 and valid_result(candidate, item)
            if valid:
                candidate.replace(result)
            successes[item['id']] = valid
            failed += int(not valid)
            record = dict(id=item['id'], returncode=rc, valid=valid, command=command,
                          log=str(logpath), wall_seconds=time.time() - start)
            with journal.open('a') as journal_file:
                journal_file.write(json.dumps(record) + '\n'); journal_file.flush(); os.fsync(journal_file.fileno())
            print('END', item['id'], 'valid', valid, flush=True)
            status(interrupted=interrupted)
            if interrupted:
                return 130
        status()
        return int(failed > 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'sampling_configs.json')
    p.add_argument('--workload-ids', nargs='+', help='Select workload IDs from the configuration')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--gpu', required=True, help='Allocated GPU UUID; one GPU per collector')
    p.add_argument('--timeout', type=float, default=3600)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error('timeout must be finite and positive')
    # SIGTERM follows the same child cleanup and resumable-status path as Ctrl-C.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return collect(args)
    except (ValueError, OSError) as exc:
        p.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    sys.exit(main())
