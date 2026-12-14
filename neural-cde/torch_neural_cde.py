"""Neural CDE classification with a backward-Hermite control."""

import math
import torch
from torch import nn
from torch.nn import functional
from torch._higher_order_ops.scan import scan

from ncde_common import measure, parse_args, training_result, write_result


DATA_SIZE = 3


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
    stop = args.dataset_size - args.batch_size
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


class NeuralCDE(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.initial = mlp(DATA_SIZE, args.hidden_size, args, device)
        self.func = mlp(args.hidden_size, args.hidden_size * DATA_SIZE, args, device, vector_field=True)
        self.linear = nn.Linear(args.hidden_size, 1, device=device)
        self.unroll = args.unroll
        self.solver = args.solver

    def field(self, state, derivative):
        matrix = self.func(state).reshape(len(state), -1, DATA_SIZE)
        return (matrix * derivative.unsqueeze(1)).sum(-1)

    def euler_step_fn(self, state, interval):
        return state + interval[:, :1] * self.field(state, interval[:, 1:4])

    def ralston_step_fn(self, state, interval):
        delta, slope, quadratic, cubic = interval.split((1, 3, 3, 3), dim=-1)

        def derivative(offset):
            return slope + offset * (2 * quadratic + 3 * offset * cubic)

        k1 = self.field(state, slope)
        k2 = self.field(state + 0.5 * delta * k1, derivative(0.5 * delta))
        k3 = self.field(state + 0.75 * delta * k2, derivative(0.75 * delta))
        return state + delta * (2 / 9 * k1 + 1 / 3 * k2 + 4 / 9 * k3)

    def solve(self, initial, intervals, evolving_out=False):
        step = self.euler_step_fn if self.solver == 'euler' else self.ralston_step_fn
        return integrate(
            step, self.initial(initial), intervals.transpose(0, 1), self.unroll, trajectory=evolving_out
        )

    def forward(self, initial, intervals, labels):
        logits = self.linear(self.solve(initial, intervals)).squeeze(-1)
        return functional.binary_cross_entropy_with_logits(logits, labels)


def hermite_intervals(times, values):
    delta = times.diff().reshape(1, -1, 1).expand(len(values), -1, -1)
    secant = values.diff(dim=1) / delta
    slope = torch.cat((secant[:, :1], secant[:, :-1]), dim=1)
    change = secant - slope
    return torch.cat((delta, slope, 2 * change / delta, -change / delta.square()), dim=-1)


def get_random_data(args, device):
    times = torch.linspace(0, 4 * math.pi, args.num_timesteps, device=device)
    angle = 2 * math.pi * torch.rand(args.dataset_size, 1, device=device) - 2 * times
    radius = torch.exp(-0.3 * times)
    values = torch.stack((times.expand_as(angle), radius * angle.cos(), radius * angle.sin()), dim=-1)
    values[: args.dataset_size // 2, :, 1].neg_()
    if args.add_noise:
        values += 0.1 * torch.randn_like(values)
    labels = (torch.arange(args.dataset_size, device=device) < args.dataset_size // 2).float()
    intervals = hermite_intervals(times, values)
    validate_data(times, values, intervals, labels)
    return values[:, 0].contiguous(), intervals, labels


def load_workload(args, device='cuda'):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    model = NeuralCDE(args, device)
    data = get_random_data(args, device)
    batches = [
        tuple(array[index] for array in data) for index in batch_indices(args, device)
    ]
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
    result = run_training(args, model, batches)
    with torch.no_grad():
        initial, intervals, labels = get_random_data(args, 'cuda')
        logits = model.linear(model.solve(initial, intervals)).squeeze(-1)
        result.update(
            test_loss=functional.binary_cross_entropy_with_logits(logits, labels).item(),
            test_accuracy=((logits > 0) == labels.bool()).float().mean().item(),
        )
    return result


if __name__ == '__main__':
    args = parse_args('torch')
    write_torch_result(args, train(args))
