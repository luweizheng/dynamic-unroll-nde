"""Count GPU kernel launches in the fourth FBSDE training iteration."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.profiler import ProfilerActivity, profile

from torch_fbsde import load_workload, make_train_step, parse_args, write_torch_result


def profile_iteration(args):
    model, times, batches = load_workload(args)
    step, _ = make_train_step(model, times, args.lr)
    for batch in batches[:-1]:
        step(*batch)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        step(*batches[-1])
        torch.cuda.synchronize()
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'trace.json'
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())['traceEvents']
    kernels = Counter(event['name'] for event in events if event.get('cat') == 'kernel' and event.get('ph') == 'X')
    if not kernels:
        raise RuntimeError('No GPU kernel events captured')
    return dict(iteration=args.num_iters, kernels=sum(kernels.values()), by_name=kernels)


if __name__ == '__main__':
    args = parse_args(fixed_iters=4)
    write_torch_result(profile_iteration(args), args)
