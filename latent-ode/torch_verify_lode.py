"""Compare the compiled latent ODE with an eager encoder and Python-loop decoder."""

from copy import deepcopy

import torch

from torch_latent_ode import load_workload, make_train_step, parse_args, write_torch_result


def reference_loss(model, batch, compare):
    times, values, noise = batch
    hidden = None
    for sample in torch.cat((times.unsqueeze(-1), values), dim=-1).flip(1).unbind(1):
        hidden = model.rnn_cell(sample, hidden)
    mean, log_std = model.hidden_to_latent(hidden).chunk(2, dim=-1)
    scale = log_std.exp()
    latent = mean + scale * noise
    state = model.latent_to_hidden(latent)
    states = [state]
    for delta in times.diff().unsqueeze(-1).unbind(1):
        first = model.scale * model.func(state)
        if model.solver == 'euler':
            state = state + delta * first
        else:
            second = model.scale * model.func(state + delta * first / 2)
            third = model.scale * model.func(state + 0.75 * delta * second)
            state = state + delta * (2 * first / 9 + second / 3 + 4 * third / 9)
        states.append(state)
    trajectory = torch.stack(states, dim=1)
    if compare:
        with torch.no_grad():
            sample, center, std = model.encode(times, values, noise)
            compare('mean', center, mean)
            compare('std', std, log_std.exp())
            compare('latent', sample, latent)
            compare('hidden', model.solve(times, sample), trajectory)
    prediction = model.hidden_to_data(trajectory)
    reconstruction = (prediction - values).square().sum(dim=(1, 2))
    kl = (mean.square() + scale.square() - 2 * scale.log() - 1).sum(dim=1)
    return 0.5 * (reconstruction + kl).mean()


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
