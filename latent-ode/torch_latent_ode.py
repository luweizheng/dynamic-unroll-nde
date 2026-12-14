"""Reverse-GRU encoder, reparameterized latent sample and ODE decoder."""

import math
import torch
from torch import nn
from torch._higher_order_ops.scan import scan

from lode_common import measure, parse_args, training_result, write_result


DATA_SIZE = 2


def mlp(in_size, out_size, args, device, *, vector_field=False):
    layers = []
    for _ in range(args.depth):
        layers.extend(
            [nn.Linear(in_size, args.width_size, device=device), nn.Softplus() if vector_field else nn.ReLU()]
        )
        in_size = args.width_size
    layers.append(nn.Linear(in_size, out_size, device=device))
    if vector_field:
        layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def batch_indices(args, device):
    stop = args.dataset_size - args.batch_size + 1
    count = 0
    while count < args.num_iters:
        indices = torch.randperm(args.dataset_size, device=device)
        for start in range(0, stop, args.batch_size):
            yield indices[start : start + args.batch_size]
            count += 1
            if count == args.num_iters:
                return


def validate_data(times, *arrays):
    if times.dtype != torch.float32 or not torch.all(times.diff() > 0):
        raise ValueError('Expected increasing FP32 observation times')
    if not all(torch.isfinite(array).all() for array in (times, *arrays)):
        raise ValueError('Nonfinite input data')


def integrate(step, initial, intervals, factor, *, trajectory):
    """Scan full blocks along the time axis, then integrate any remaining intervals."""

    def block(state, inputs):
        states = []
        for index in range(factor):
            state = step(state, inputs[index])
            if trajectory:
                states.append(state)
        return state, torch.stack(states) if trajectory else state.new_empty(0)

    bound = len(intervals) // factor * factor
    blocks = intervals[:bound].unflatten(0, (-1, factor))
    state, groups = scan(block, initial, blocks)
    if trajectory:
        parts = [initial.unsqueeze(0), groups.flatten(0, 1)]
    for index in range(bound, len(intervals)):
        state = step(state, intervals[index])
        if trajectory:
            parts.append(state.unsqueeze(0))
    return torch.cat(parts).transpose(0, 1) if trajectory else state


class LatentODE(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.rnn_cell = nn.GRUCell(DATA_SIZE + 1, args.hidden_size, bias=False, device=device)
        self.hidden_to_latent = nn.Linear(args.hidden_size, 2 * args.latent_size, device=device)
        self.latent_to_hidden = mlp(args.latent_size, args.hidden_size, args, device)
        self.func = mlp(args.hidden_size, args.hidden_size, args, device, vector_field=True)
        self.scale = nn.Parameter(torch.ones((), device=device))
        self.hidden_to_data = nn.Linear(args.hidden_size, DATA_SIZE, device=device)
        self.solver = args.solver
        self.unroll = args.unroll

    def encode(self, times, values, noise):
        data = torch.cat((times.unsqueeze(-1), values), dim=-1)
        hidden = values.new_zeros((len(values), self.rnn_cell.hidden_size))
        for index in reversed(range(times.shape[1])):
            hidden = self.rnn_cell(data[:, index], hidden)
        mean, log_std = self.hidden_to_latent(hidden).chunk(2, dim=-1)
        std = log_std.exp()
        return mean + noise * std, mean, std

    def euler_step_fn(self, state, delta):
        return state + delta * (self.scale * self.func(state))

    def ralston_step_fn(self, state, delta):
        k1 = self.scale * self.func(state)
        k2 = self.scale * self.func(state + 0.5 * delta * k1)
        k3 = self.scale * self.func(state + 0.75 * delta * k2)
        return state + delta * (2 / 9 * k1 + 1 / 3 * k2 + 4 / 9 * k3)

    def solve(self, times, latent):
        step = self.euler_step_fn if self.solver == 'euler' else self.ralston_step_fn
        deltas = times.diff().transpose(0, 1).unsqueeze(-1)
        return integrate(step, self.latent_to_hidden(latent), deltas, self.unroll, trajectory=True)

    def forward(self, times, values, noise):
        latent, mean, std = self.encode(times, values, noise)
        prediction = self.hidden_to_data(self.solve(times, latent))
        reconstruction = 0.5 * (values - prediction).square().sum(dim=(1, 2))
        kl = 0.5 * (mean.square() + std.square() - 2 * std.log() - 1).sum(dim=1)
        return (reconstruction + kl).mean()


def get_random_data(args, device):
    initial = torch.randn(args.dataset_size, DATA_SIZE, device=device)
    ends = 2 + torch.rand(args.dataset_size, 1, device=device)
    times = (torch.rand(args.dataset_size, args.num_timesteps, device=device) * ends).sort(dim=1).values
    for _ in range(8):
        repeated = (times.diff() <= 0).any(dim=1)
        if not repeated.any():
            break
        times[repeated] = (torch.rand_like(times[repeated]) * ends[repeated]).sort(dim=1).values
    elapsed = times - times[:, :1]
    frequency = math.sqrt(1.3)
    rotation = torch.stack((1.3 * initial[:, 1], -initial[:, 0]), dim=-1)
    angle = (frequency * elapsed).unsqueeze(-1)
    values = (-0.1 * elapsed).exp().unsqueeze(-1) * (
        angle.cos() * initial[:, None] + angle.sin() * rotation[:, None] / frequency
    )
    validate_data(times, values)
    return times, values


def load_workload(args, device='cuda'):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    model = LatentODE(args, device)
    times, values = get_random_data(args, device)
    batches = []
    for index in batch_indices(args, device):
        noise = torch.randn(args.batch_size, args.latent_size, device=device)
        batches.append((times[index], values[index], noise))
    return model, batches


@torch.compiler.allow_in_graph
def parameter_grads(loss, parameters):
    return torch.autograd.grad(loss, parameters)


def make_train_step(model, lr):
    parameters = tuple(model.parameters())
    optimizer = torch.optim.Adam(parameters, lr=lr, foreach=False)

    @torch.compile(fullgraph=True, backend='inductor')
    def loss_and_grads(batch):
        loss = model(*batch)
        return loss.detach(), parameter_grads(loss, parameters)

    def train_step(batch):
        loss, grads = loss_and_grads(batch)
        for param, grad in zip(parameters, grads):
            param.grad = grad
        optimizer.step()
        return loss

    return train_step, optimizer


def run_training(args, model, batches):
    train_step, optimizer = make_train_step(model, args.lr)

    def step(state, batch):
        return train_step(batch), state

    first, subsequent, losses, _ = measure(step, batches, None, lambda _: torch.cuda.synchronize())
    values = torch.stack(losses)
    state = [value for entry in optimizer.state.values() for value in entry.values()]
    if not all(torch.isfinite(value).all() for value in (values, *model.parameters(), *state)):
        raise FloatingPointError('Nonfinite training loss or final state')
    return training_result(args, first, subsequent, values.tolist())


def write_torch_result(args, result):
    write_result(
        args,
        result,
        framework='torch',
        backend='gpu',
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
    )


def train(args):
    model, batches = load_workload(args)
    return run_training(args, model, batches)


if __name__ == '__main__':
    args = parse_args('torch')
    write_torch_result(args, train(args))
