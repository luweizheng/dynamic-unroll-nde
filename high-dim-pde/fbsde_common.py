"""Shared FBSDE experiment settings and result format (no framework imports)."""

import argparse
import json
import math
import sys
from pathlib import Path


SCALES = {
    'small': (4, 4, 16, 2, 7),
    'gadus': (128, 100, 64, 3, 100),
    'reference': (100, 100, 256, 4, 50),
}


def parse_args(argv=None, *, fixed_iters=None):
    parser = argparse.ArgumentParser(description='Black–Scholes–Barenblatt FBSDE with Euler–Maruyama')
    batch, dim, width, depth, steps = SCALES['gadus']
    parser.add_argument('--batch-size', '--batch_size', type=int, default=batch)
    parser.add_argument('--dim', type=int, default=dim)
    parser.add_argument('--width-size', type=int, default=width)
    parser.add_argument('--depth', type=int, default=depth)
    parser.add_argument('--num-timesteps', type=int, default=steps, help='Euler–Maruyama steps per path')
    parser.add_argument('--t0', type=float, default=0.)
    parser.add_argument('--terminal-time', type=float, default=1.)
    parser.add_argument('--dt', type=float, help='override terminal time with t0 + num_timesteps * dt')
    if fixed_iters is None:
        parser.add_argument('--num-iters', type=int, default=1000, help='Adam training iterations')
    else:
        parser.set_defaults(num_iters=fixed_iters)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--unroll', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--reference-config', action='store_true', help='use the original FBSNN example sizes')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.reference_config:
        args.batch_size, args.dim, args.width_size, args.depth, args.num_timesteps = SCALES['reference']
    if min(args.batch_size, args.dim, args.width_size, args.depth, args.num_timesteps, args.num_iters) < 1:
        parser.error('sizes and iteration counts must be positive')
    if not 1 <= args.unroll <= args.num_timesteps:
        parser.error('require 1 <= unroll <= num-timesteps')
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('--lr must be finite and positive')
    if args.dt is not None:
        args.terminal_time = args.t0 + args.num_timesteps * args.dt
    if not math.isfinite(args.t0) or not math.isfinite(args.terminal_time) or args.terminal_time <= args.t0:
        parser.error('require finite times with terminal-time > t0')
    return args


def training_result(args, first, subsequent, first_loss, final_loss):
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    return dict(
        workload='fbsde', implementation='gadus', config=config,
        solver='euler-maruyama', optimizer='adam', activation='sin',
        dim=args.dim, batch_size=args.batch_size, width_size=args.width_size, depth=args.depth,
        seed=args.seed, lr=args.lr, unroll=args.unroll, num_iters=args.num_iters,
        num_timesteps=args.num_timesteps, integration_steps=args.num_timesteps,
        observations=args.num_timesteps + 1, t0=args.t0, terminal_time=args.terminal_time,
        first_iteration_seconds=first, subsequent_iterations=args.num_iters - 1,
        subsequent_seconds=subsequent, total_seconds=first + subsequent,
        first_loss=first_loss, final_loss=final_loss, final_state_finite=True,
        timing='First iteration includes compilation and execution; Brownian sampling excluded; synchronized at phase boundaries.',
    )


def write_result(result, output):
    text = json.dumps(dict(result, python=sys.executable), indent=2, allow_nan=False)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + '\n')
    print(text, flush=True)
