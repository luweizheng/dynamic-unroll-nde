"""Shared experiment contract for LODE."""

import argparse
import json
import math
import sys
import time
from pathlib import Path


def parse_args(framework, argv=None, *, fixed_iters=None):
    parser = argparse.ArgumentParser(description=f'{framework} LODE')
    parser.set_defaults(workload='lode')
    parser.add_argument('--solver', choices=('euler', 'ralston'), default='ralston')
    parser.add_argument('--unroll', type=int, default=1)
    parser.add_argument('--num-timesteps', type=int, default=20, help='observation count')
    parser.add_argument('--dataset-size', type=int, default=10000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--hidden-size', type=int, default=16)
    parser.add_argument('--width-size', type=int, default=16)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=5678)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--latent-size', type=int, default=16)
    if framework == 'jax':
        parser.add_argument('--diffrax-solver', action='store_true')
    if fixed_iters is None:
        parser.add_argument('--num-iters', type=int, default=1000, help='Adam training iterations')
    else:
        parser.set_defaults(num_iters=fixed_iters)
    args = parser.parse_args(argv)
    if not 0 < args.batch_size < args.dataset_size:
        parser.error('require 0 < batch-size < dataset-size')
    if (
        min(args.hidden_size, args.width_size, getattr(args, 'latent_size', 1), args.num_iters) < 1
        or args.depth < 0
    ):
        parser.error('sizes and iteration count must be positive; depth must be nonnegative')
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('require a finite positive learning rate')
    if not 1 <= args.unroll < args.num_timesteps:
        parser.error('require 1 <= unroll < num-timesteps')
    if getattr(args, 'diffrax_solver', False) and args.unroll != 1:
        parser.error('Diffrax does not support unroll')
    return args


def measure(step, batches, state, synchronize):
    synchronize((batches, state))
    start = time.perf_counter()
    loss, state = step(state, batches[0])
    synchronize((loss, state))
    first = time.perf_counter() - start
    losses = [loss]
    subsequent = 0.0
    if len(batches) > 1:
        start = time.perf_counter()
        for batch in batches[1:]:
            loss, state = step(state, batch)
            losses.append(loss)
        synchronize((losses, state))
        subsequent = time.perf_counter() - start
    return first, subsequent, losses, state


def training_result(args, first, subsequent, losses):
    diffrax = getattr(args, 'diffrax_solver', False)
    return dict(
        optimizer='adam',
        lr=args.lr,
        batch_size=args.batch_size,
        num_timesteps=args.num_timesteps,
        observations=args.num_timesteps,
        integration_steps=args.num_timesteps - 1,
        implementation='diffrax' if diffrax else 'gadus',
        first_iteration_seconds=first,
        subsequent_iterations=args.num_iters - 1,
        subsequent_seconds=subsequent,
        total_seconds=first + subsequent,
        first_loss=losses[0],
        final_loss=losses[-1],
        final_state_finite=True,
        timing='First iteration includes compilation and execution; batches prepared before timing.',
    )


def write_result(args, result, **metadata):
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    result.update(
        config=config,
        workload=args.workload,
        solver=args.solver,
        seed=args.seed,
        num_iters=args.num_iters,
        unroll=None if getattr(args, 'diffrax_solver', False) else args.unroll,
        python=sys.executable,
        dtype='float32',
        **metadata,
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')
    print(text, flush=True)
