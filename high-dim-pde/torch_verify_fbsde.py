"""Check compiled FBSDE training against an eager loop with spatial autograd."""

from copy import deepcopy

import torch

from torch_fbsde import load_workload, loss_components, make_train_step, parse_args, write_torch_result


def reference_net(model, time_point, state):
    state = state.detach().requires_grad_()
    hidden = torch.cat((time_point.expand(len(state), 1), state), dim=-1)
    for layer in model.unet.layers[:-1]:
        hidden = torch.sin(layer(hidden))
    value = model.unet.layers[-1](hidden)
    gradient, = torch.autograd.grad(value.sum(), state, create_graph=True)
    return value, gradient


def reference_solve(model, initial, times, increments):
    state = initial
    value, gradient = reference_net(model, times[0], state)
    states, values, gradients, predictions = [state], [value], [gradient], []
    for index, noise in enumerate(increments.unbind(1)):
        delta = times[index + 1] - times[index]
        diffusion = 0.4 * state * noise
        drift = 0.05 * (value - (state * gradient).sum(-1, keepdim=True))
        predictions.append(value + drift * delta + (gradient * diffusion).sum(-1, keepdim=True))
        state = state + diffusion
        value, gradient = reference_net(model, times[index + 1], state)
        states.append(state)
        values.append(value)
        gradients.append(gradient)
    return tuple(torch.stack(column, dim=1) for column in (states, values, gradients, predictions))


def check(args):
    model, times, batches = load_workload(args)
    reference = deepcopy(model)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=args.lr, foreach=False)
    step, optimizer = make_train_step(model, times, args.lr)
    tolerances = dict(atol=1e-5, rtol=1e-4)
    checks = []

    @torch.no_grad()
    def compare(name, actual, expected):
        if actual.shape != expected.shape:
            raise ValueError(f'{name}: {actual.shape} != {expected.shape}')
        finite = bool(torch.isfinite(actual).all() & torch.isfinite(expected).all())
        error = actual.double() - expected.double()
        failed = int((~torch.isclose(actual, expected, **tolerances)).sum())
        checks.append(dict(
            name=name, passed=finite and not failed, failed_elements=failed, elements=actual.numel(),
            max_abs=error.abs().max().item() if finite else None,
            relative_l2=(error.norm() / expected.double().norm().clamp_min(1e-30)).item() if finite else None,
        ))

    for iteration, (initial, increments) in enumerate(batches, 1):
        reference_optimizer.zero_grad(set_to_none=True)
        expected = reference_solve(reference, initial, times, increments)
        if iteration == 1:
            with torch.no_grad():
                actual = model(initial, times, increments)
                for name, computed, target in zip(('x', 'y', 'z', 'predicted'), actual, expected):
                    compare(name, computed, target)
                compare('loss_components', loss_components(actual), loss_components(expected))
        loss = loss_components(expected).sum()
        loss.backward()
        reference_optimizer.step()
        actual_loss = step(initial, increments)
        compare(f'iteration{iteration}/loss', actual_loss, loss)
        for (name, param), target in zip(model.named_parameters(), reference.parameters()):
            prefix = f'iteration{iteration}/{name}'
            compare(f'{prefix}/parameter', param, target)
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                compare(f'{prefix}/{key}', optimizer.state[param][key], reference_optimizer.state[target][key])
    return dict(passed=all(item['passed'] for item in checks), checked_iterations=args.num_iters,
                checks=checks, **tolerances)


if __name__ == '__main__':
    args = parse_args(fixed_iters=3)
    result = check(args)
    write_torch_result(result, args)
    if not result['passed']:
        raise SystemExit(1)
