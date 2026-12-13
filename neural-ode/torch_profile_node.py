import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.profiler import ProfilerActivity, profile

from torch_neural_ode import load_workload, make_train_step, parse_args, write_result


def profile_iteration(args):
    model, dt, targets, indices = load_workload(args)
    train_step, _, _ = make_train_step(model, dt, args.lr)
    for count, index in enumerate(indices[:-1], 1):
        train_step(targets[index], count)
        torch.cuda.synchronize()

    batch = targets[indices[-1]]
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        train_step(batch, args.num_iters)
        torch.cuda.synchronize()

    with TemporaryDirectory() as directory:
        path = Path(directory) / 'trace.json'
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())['traceEvents']
    kernels = Counter(event['name'] for event in events if event.get('cat') == 'kernel' and event.get('ph') == 'X')
    if not kernels:
        raise RuntimeError('No GPU kernel events captured')
    return dict(solver=args.solver, k=args.unroll, iteration=args.num_iters,
                kernels=sum(kernels.values()), by_name=kernels)


if __name__ == '__main__':
    args = parse_args(fixed_iters=4)
    write_result(profile_iteration(args), args)
