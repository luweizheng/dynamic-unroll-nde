"""Compare the compiled NCDE to a Python loop with explicit matrix products."""

from copy import deepcopy

import torch
from torch.nn import functional

from torch_neural_cde import load_workload, make_train_step, parse_args, write_torch_result


def reference_loss(model, batch, compare):
    initial, intervals, labels = batch
    state = model.initial(initial)
    states = [state]

    def field(hidden, interval, offset):
        slope, quadratic, cubic = interval[:, 1:].chunk(3, dim=1)
        derivative = slope + 2 * quadratic * offset + 3 * cubic * offset**2
        matrix = model.func(hidden).reshape(len(hidden), -1, 3)
        return torch.bmm(matrix, derivative.unsqueeze(-1)).squeeze(-1)

    for interval in intervals.unbind(1):
        delta = interval[:, :1]
        first = field(state, interval, 0)
        if model.solver == 'euler':
            state = state + delta * first
        else:
            second = field(state + delta * first / 2, interval, delta / 2)
            third = field(state + 0.75 * delta * second, interval, 0.75 * delta)
            state = state + delta * (2 * first / 9 + second / 3 + 4 * third / 9)
        states.append(state)
    if compare:
        with torch.no_grad():
            compare('hidden', model.solve(initial, intervals, True), torch.stack(states, dim=1))
            compare('final', model.solve(initial, intervals), state)
    return functional.binary_cross_entropy_with_logits(model.linear(state).squeeze(-1), labels)


def verify(args):
    model, batches = load_workload(args)
    reference = deepcopy(model)
    step, optimizer = make_train_step(model, args.lr)
    eager = torch.optim.Adam(reference.parameters(), lr=args.lr, foreach=False)
    checks = []
    tolerances = dict(atol=1e-5, rtol=1e-4)

    @torch.no_grad()
    def compare(name, actual, expected):
        if actual.shape != expected.shape:
            raise ValueError(f'{name}: {actual.shape} != {expected.shape}')
        finite = bool(torch.isfinite(actual).all() & torch.isfinite(expected).all())
        failed = int((~torch.isclose(actual, expected, **tolerances)).sum())
        error = actual.double() - expected.double()
        checks.append(
            dict(
                name=name,
                passed=finite and not failed,
                failed_elements=failed,
                elements=actual.numel(),
                max_abs=error.abs().max().item() if finite else None,
                relative_l2=(error.norm() / expected.double().norm().clamp_min(1e-30)).item()
                if finite
                else None,
            )
        )

    for iteration, batch in enumerate(batches, 1):
        eager.zero_grad(set_to_none=True)
        expected = reference_loss(reference, batch, compare if iteration == 1 else None)
        expected.backward()
        eager.step()
        actual = step(batch)
        compare(f'iteration{iteration}/loss', actual, expected)
        for (name, param), target in zip(model.named_parameters(), reference.parameters()):
            prefix = f'iteration{iteration}/{name}'
            compare(f'{prefix}/gradient', param.grad, target.grad)
            compare(f'{prefix}/parameter', param, target)
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                compare(f'{prefix}/{key}', optimizer.state[param][key], eager.state[target][key])
    passed = all(check['passed'] for check in checks)
    write_torch_result(
        args, dict(passed=passed, checked_iterations=len(batches), checks=checks, **tolerances)
    )
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    verify(parse_args('torch', fixed_iters=3))
