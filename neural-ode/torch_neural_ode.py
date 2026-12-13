import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch._higher_order_ops.scan import scan

STATE_DIM = 2
TIME_SPAN = (0.0, 10.0)
DEFAULT_LR = 3e-3


class VectorField(nn.Module):
    def __init__(self, data_size, width_size, depth, *, device=None):
        super().__init__()
        layers = []
        in_size = data_size
        for _ in range(depth):
            layers.extend([nn.Linear(in_size, width_size, device=device), nn.Softplus()])
            in_size = width_size
        layers.append(nn.Linear(in_size, data_size, device=device))
        self.mlp = nn.Sequential(*layers)

    def forward(self, state):
        return self.mlp(state)


class NeuralODE(nn.Module):
    def __init__(self, data_size, width_size, depth, *, solver='euler', unroll=1, device=None):
        super().__init__()
        self.func = VectorField(data_size, width_size, depth, device=device)
        self.step = STEPS[solver]
        self.unroll = unroll

    def forward(self, initial, dt):
        return solve(self.func, self.step, self.unroll, initial, dt)


def parse_args(argv=None, *, fixed_iters=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--solver', choices=['euler', 'ralston'], default='euler')
    parser.add_argument('--matmul-precision', choices=['highest', 'high', 'medium'], default='highest')
    parser.add_argument('--unroll', type=int, default=1)
    parser.add_argument('--dataset-size', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--width-size', type=int, default=64)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--num-timesteps', type=int, default=200)
    parser.add_argument('--seed', type=int, default=5678)
    parser.add_argument('--lr', type=float, default=DEFAULT_LR)
    parser.add_argument('--output', type=Path, help='write results as JSON')
    if fixed_iters is None:
        parser.add_argument('--num-iters', type=int, default=1000, help='number of optimizer updates')
    else:
        parser.set_defaults(num_iters=fixed_iters)
    args = parser.parse_args(argv)
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('--lr must be finite and positive')
    if args.num_iters < 1:
        parser.error('--num-iters must be positive')
    if args.width_size < 1 or args.depth < 0:
        parser.error('require width-size > 0 and depth >= 0')
    if not 0 < args.batch_size < args.dataset_size:
        parser.error('require 0 < batch-size < dataset-size')
    if not 1 <= args.unroll < args.num_timesteps:
        parser.error('require 1 <= unroll < num-timesteps')
    return args


def get_random_data(dataset_size, num_timesteps, device):
    def field(state):
        scaled = state / (1 + state)
        return torch.stack((scaled[:, 1], -scaled[:, 0]), dim=1)

    times = torch.linspace(*TIME_SPAN, num_timesteps, device=device)
    state = torch.empty(dataset_size, STATE_DIM, device=device).uniform_(-0.6, 1)
    states = [state]
    substeps = math.ceil((TIME_SPAN[1] - TIME_SPAN[0]) / (num_timesteps - 1) / 0.1)
    for delta in times.diff() / substeps:
        for _ in range(substeps):
            k1 = field(state)
            k2 = field(state + delta * 0.5 * k1)
            k3 = field(state + delta * 0.5 * k2)
            k4 = field(state + delta * k3)
            state = state + delta / 6 * (k1 + 2 * (k2 + k3) + k4)
        states.append(state)
    return times, torch.stack(states, dim=1)


def dataloader(dataset_size, batch_size, num_iters, device):
    batches = []
    while len(batches) < num_iters:
        perm = torch.randperm(dataset_size, device=device)
        for start in range(0, dataset_size - batch_size, batch_size):
            batches.append(perm[start:start + batch_size])
            if len(batches) == num_iters:
                break
    return torch.stack(batches)


def validate_data(args, times, targets, indices):
    if times.shape != (args.num_timesteps,) or times.dtype != torch.float32 or not torch.all(times.diff() > 0):
        raise ValueError(f'Expected {args.num_timesteps} increasing FP32 observation times')
    if times[0] != TIME_SPAN[0] or times[-1] != TIME_SPAN[1]:
        raise ValueError(f'Expected observation interval {TIME_SPAN}')
    shape = (args.dataset_size, len(times), STATE_DIM)
    if targets.shape != shape or targets.dtype != times.dtype or not torch.isfinite(targets).all():
        raise ValueError(f'Expected finite FP32 trajectories of shape {shape}')
    if indices.shape != (args.num_iters, args.batch_size) or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f'Expected {args.num_iters} integer index batches of size {args.batch_size}')
    if indices.min() < 0 or indices.max() >= len(targets) or (indices.sort().values.diff() == 0).any():
        raise ValueError('Batch indices must be in range and unique within each batch')


def load_workload(args, device='cuda'):
    torch.set_float32_matmul_precision(args.matmul_precision)
    torch.manual_seed(args.seed)
    model = NeuralODE(
        STATE_DIM, args.width_size, args.depth,
        solver=args.solver, unroll=args.unroll, device=device,
    )
    times, targets = get_random_data(args.dataset_size, args.num_timesteps, device)
    indices = dataloader(args.dataset_size, args.batch_size, args.num_iters, device)
    validate_data(args, times, targets, indices)
    return model, times.diff(), targets, indices


def euler_step_fn(network, state, delta):
    return state + delta * network(state)


def ralston_step_fn(network, state, delta):
    k1 = network(state)
    k2 = network(state + 0.5 * delta * k1)
    k3 = network(state + 0.75 * delta * k2)
    return state + delta * ((2 / 9) * k1 + (1 / 3) * k2 + (4 / 9) * k3)


STEPS = {'euler': euler_step_fn, 'ralston': ralston_step_fn}


def solve(network, step, factor, initial, steps):
    def block(state, deltas):
        states = []
        for index in range(factor):
            state = step(network, state, deltas[index])
            states.append(state)
        return state, torch.stack(states)

    bound = steps.shape[0] // factor * factor
    state, groups = scan(block, initial, steps[:bound].reshape(-1, factor))
    parts = [initial.unsqueeze(0), groups.flatten(0, 1)]
    for delta in steps[bound:].unbind():
        state = step(network, state, delta)
        parts.append(state.unsqueeze(0))
    return torch.cat(parts).transpose(0, 1)


def adabelief(params, grads, means, variances, count, lr):
    with torch.no_grad():
        for param, grad, mean, variance in zip(params, grads, means, variances):
            mean.mul_(0.9).add_(grad, alpha=0.1)
            variance.mul_(0.999).addcmul_(grad - mean, grad - mean, value=0.001).add_(1e-16)
            param.addcdiv_(mean / (1 - 0.9**count), (variance / (1 - 0.999**count)).sqrt().add_(1e-16), value=-lr)


@torch.compiler.allow_in_graph
def parameter_grads(loss, parameters):
    return torch.autograd.grad(loss, parameters)


def make_train_step(model, dt, lr=DEFAULT_LR):
    params = list(model.parameters())
    means, variances = list(map(torch.zeros_like, params)), list(map(torch.zeros_like, params))
    counter = torch.zeros((), device=dt.device, dtype=torch.int64)

    def full_update(batch, count):
        prediction = model(batch[:, 0].contiguous(), dt)
        loss = (prediction - batch).square().mean()
        grads = parameter_grads(loss, tuple(params))
        adabelief(params, grads, means, variances, count, lr)
        return loss.detach()

    compiled = torch.compile(full_update, fullgraph=True, backend='inductor')

    def train_step(batch, count):
        return compiled(batch, counter.fill_(count))

    return train_step, means, variances


def solve_eager(model, initial, steps):
    states = [initial]
    for delta in steps.unbind():
        states.append(model.step(model.func, states[-1], delta))
    return torch.stack(states, dim=1)


def train(args):
    model, dt, targets, indices = load_workload(args)
    batches = [targets[idx] for idx in indices.unbind()]
    train_step, _, _ = make_train_step(model, dt, args.lr)
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = [train_step(batches[0], 1)]
    torch.cuda.synchronize()
    first = time.perf_counter() - start

    subsequent = 0.0
    if len(batches) > 1:
        start = time.perf_counter()
        for count, batch in enumerate(batches[1:], 2):
            losses.append(train_step(batch, count))
        torch.cuda.synchronize()
        subsequent = time.perf_counter() - start
    if not torch.isfinite(torch.stack(losses)).all().item():
        raise FloatingPointError('Non-finite training loss')
    with torch.no_grad():
        probe = solve_eager(model, batches[0][:, 0].contiguous(), dt)
    first_loss = losses[0].item()
    integration_steps = args.num_timesteps - 1
    subsequent_iterations = len(losses) - 1
    return dict(
        num_timesteps=args.num_timesteps, integration_steps=integration_steps,
        first_iteration_seconds=first, subsequent_iterations=subsequent_iterations,
        first_loss=first_loss, final_loss=losses[-1].item(),
        solver=args.solver, matmul_precision=torch.get_float32_matmul_precision(), k=args.unroll,
        data_source='torch',
        dataset_size=args.dataset_size, batch_size=args.batch_size, observations=args.num_timesteps,
        width_size=args.width_size, depth=args.depth,
        integration_updates=integration_steps,
        first_seconds=first, subsequent_steps=subsequent_iterations, subsequent_seconds=subsequent,
        total_seconds=first + subsequent, updates=len(losses), initial_batch_loss=first_loss,
        initial_batch_loss_after_training=(probe - batches[0]).square().mean().item(),
    )


def write_result(result, args):
    result = dict(
        result, framework='torch', unroll=args.unroll, num_iters=args.num_iters,
        seed=args.seed, lr=args.lr, torch=torch.__version__, cuda=torch.version.cuda,
        python=sys.executable, gpu=torch.cuda.get_device_name(), visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
    )
    output = args.output
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def main():
    args = parse_args()
    write_result(train(args), args)


if __name__ == '__main__':
    main()
