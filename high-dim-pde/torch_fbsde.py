"""PyTorch FBSNN for the Black–Scholes–Barenblatt equation."""

import math
import time

import torch
from torch import nn
from torch._higher_order_ops.scan import scan

from fbsde_common import parse_args, training_result, write_result


class FNN(nn.Module):
    def __init__(self, dim, width_size, depth, *, device):
        super().__init__()
        sizes = [dim + 1] + [width_size] * depth + [1]
        self.layers = nn.ModuleList()
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            layer = nn.Linear(fan_in, fan_out, device=device)
            std = math.sqrt(2 / (fan_in + fan_out))
            nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
            nn.init.zeros_(layer.bias)
            self.layers.append(layer)

    def forward(self, time_point, state):
        """Differentiate the sine MLP in space without detaching its parameters."""
        hidden = torch.cat((time_point.expand(state.shape[0], 1), state), dim=1)
        activations = []
        for layer in self.layers[:-1]:
            linear = layer(hidden)
            activations.append(linear)
            hidden = torch.sin(linear)
        value = self.layers[-1](hidden)
        gradient = self.layers[-1].weight
        for index in range(len(activations) - 1, -1, -1):
            gradient = (gradient * torch.cos(activations[index])) @ self.layers[index].weight
        return value, gradient[:, 1:].contiguous()


class NeuralFBSDE(nn.Module):
    def __init__(self, dim, width_size, depth, *, device, unroll=1):
        super().__init__()
        self.unet = FNN(dim, width_size, depth, device=device)
        self.unroll = unroll

    def euler_maruyama_step_fn(self, carry, interval):
        state, value, gradient = carry
        start, end, noise = interval
        diffusion = 0.4 * state * noise
        next_state = state + diffusion
        drift = 0.05 * (value - (state * gradient).sum(dim=-1, keepdim=True))
        predicted = value + drift * (end - start) + (gradient * diffusion).sum(dim=-1, keepdim=True)
        next_value, next_gradient = self.unet(end, next_state)
        return (next_state, next_value, next_gradient), predicted

    def forward(self, initial, times, increments):
        factor = self.unroll
        bound = increments.shape[1] // factor * factor
        initial_carry = (initial, *self.unet(times[0], initial))

        def block(carry, inputs):
            outputs = []
            for index in range(factor):
                carry, predicted = self.euler_maruyama_step_fn(carry, tuple(part[index] for part in inputs))
                outputs.append((*carry, predicted))
            return carry, tuple(torch.stack(column) for column in zip(*outputs))

        steps = (times[:-1], times[1:], increments.transpose(0, 1))
        blocks = tuple(part[:bound].unflatten(0, (-1, factor)) for part in steps)
        carry, groups = scan(block, initial_carry, blocks)
        parts = [[item.unsqueeze(0)] for item in initial_carry] + [[]]
        for column, group in zip(parts, groups):
            column.append(group.flatten(0, 1))
        for index in range(bound, increments.shape[1]):
            carry, predicted = self.euler_maruyama_step_fn(carry, tuple(part[index] for part in steps))
            for column, item in zip(parts, (*carry, predicted)):
                column.append(item.unsqueeze(0))
        return tuple(torch.cat(column).transpose(0, 1) for column in parts)


def make_batch(batch_size, dim, times):
    initial = torch.where(torch.arange(dim, device=times.device) % 2 == 0, 1., .5)
    noise = torch.randn(batch_size, len(times) - 1, dim, device=times.device)
    return initial.expand(batch_size, -1).contiguous(), noise * times.diff().sqrt()[None, :, None]


def loss_components(trajectory):
    states, values, gradients, predicted = trajectory
    terminal = states[:, -1]
    return torch.stack((
        (values[:, 1:] - predicted).square().sum(),
        (values[:, -1] - terminal.square().sum(dim=-1, keepdim=True)).square().sum(),
        (gradients[:, -1] - 2 * terminal).square().sum(),
    ))


@torch.compiler.allow_in_graph
def parameter_grads(loss, parameters):
    return torch.autograd.grad(loss, parameters)


def make_train_step(model, times, lr):
    parameters = tuple(model.parameters())
    optimizer = torch.optim.Adam(parameters, lr=lr, foreach=False)

    @torch.compile(fullgraph=True, backend='inductor')
    def loss_and_grads(initial, increments):
        loss = loss_components(model(initial, times, increments)).sum()
        return loss.detach(), parameter_grads(loss, parameters)

    def train_step(initial, increments):
        loss, grads = loss_and_grads(initial, increments)
        for param, grad in zip(parameters, grads):
            param.grad = grad
        optimizer.step()
        return loss

    return train_step, optimizer


def load_workload(args):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    times = torch.linspace(args.t0, args.terminal_time, args.num_timesteps + 1, device='cuda')
    if not torch.all(times.diff() > 0) or not torch.isfinite(times).all():
        raise ValueError('Expected a finite increasing FP32 time grid')
    model = NeuralFBSDE(args.dim, args.width_size, args.depth, device='cuda', unroll=args.unroll)
    batches = [make_batch(args.batch_size, args.dim, times) for _ in range(args.num_iters)]
    return model, times, batches


def train(args):
    model, times, batches = load_workload(args)
    train_step, optimizer = make_train_step(model, times, args.lr)
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = [train_step(*batches[0])]
    torch.cuda.synchronize()
    first = time.perf_counter() - start
    subsequent = 0.0
    if len(batches) > 1:
        start = time.perf_counter()
        for batch in batches[1:]:
            losses.append(train_step(*batch))
        torch.cuda.synchronize()
        subsequent = time.perf_counter() - start
    state = [value for entry in optimizer.state.values() for value in entry.values()]
    if not all(torch.isfinite(value).all() for value in (torch.stack(losses), *model.parameters(), *state)):
        raise FloatingPointError('Nonfinite training loss or final state')
    return training_result(args, first, subsequent, losses[0].item(), losses[-1].item())


def write_torch_result(result, args):
    result.update(framework='torch', backend='gpu', dtype='float32', torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), solver='euler-maruyama',
                  unroll=args.unroll, num_iters=args.num_iters, seed=args.seed)
    write_result(result, args.output)


if __name__ == '__main__':
    args = parse_args()
    write_torch_result(train(args), args)
