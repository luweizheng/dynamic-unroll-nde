import torch


from torch_neural_ode import adabelief, load_workload, make_train_step, parse_args, solve_eager, write_result


def check(args):
    model, dt, targets, indices = load_workload(args)
    params = list(model.parameters())
    train_step, means, variances = make_train_step(model, dt, args.lr)
    counter = torch.zeros((), device=dt.device, dtype=torch.int64)
    reference_means, reference_variances = list(map(torch.zeros_like, params)), list(map(torch.zeros_like, params))
    for iteration in range(args.num_iters):
        batch = targets[indices[iteration]]
        before = [param.detach().clone() for param in params]
        prediction = solve_eager(model, batch[:, 0].contiguous(), dt)
        expected_loss = (prediction-batch).square().mean()
        gradients = torch.autograd.grad(expected_loss, params)
        counter.add_(1)
        adabelief(before, gradients, reference_means, reference_variances, counter, args.lr)
        actual_loss = train_step(batch, iteration + 1)
        torch.testing.assert_close(actual_loss, expected_loss, atol=1e-5, rtol=1e-4)
        for actual, expected in zip(params + means + variances, before + reference_means + reference_variances):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    return dict(solver=args.solver, k=args.unroll, scope='full', checked_updates=args.num_iters, passed=True)


if __name__ == '__main__':
    args = parse_args(fixed_iters=2)
    write_result(check(args), args)
