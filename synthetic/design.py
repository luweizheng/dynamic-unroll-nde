"""Build the matched 48-workload design and an independent timing repeat plan."""
import argparse
import json
from pathlib import Path

from .collect import jobs


def design(framework='jax', stability=False):
    configs = Path(__file__).parent / 'configs'
    problems = []
    for name in ('transfer', 'diversity'):
        problems.extend(json.loads((configs / f'{name}.json').read_text())['problems'])
    templates = [dict(pattern='ode'), dict(pattern='ode', solver='ralston'),
                 dict(pattern='additive'), dict(pattern='diagonal'), dict(pattern='dense'),
                 dict(pattern='controlled'), dict(pattern='controlled', readout='terminal'),
                 dict(pattern='coupled')]
    profiles = [(4, 16, 1, 32, 199, 2), (16, 64, 2, 64, 100, 4),
                (32, 128, 4, 128, 21, 8), (100, 64, 3, 16, 99, 4)]
    for dim, width, depth, batch, steps, channels in profiles:
        for template in templates:
            problem = dict(template, dim=dim, width=width, depth=depth, batch=batch, steps=steps)
            if template['pattern'] in ('dense', 'controlled'):
                problem['channels'] = channels
            problems.append(problem)
    factors = [1, 2, 4, 5, 8, 10, 16, 20]
    if stability:
        problems = [problems[index - 1] for index in (18, 31, 37, 48)]
        factors = [1, 4, 8]
    plan = dict(mode='timing', order_seed=5678, num_iters=65, repeats=2 if stability else 1,
                factors=factors, problems=problems)
    jobs(plan)
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--framework', choices=('jax', 'torch'), required=True)
    parser.add_argument('--stability', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.output.open('x') as output:
        print(json.dumps(design(args.framework, args.stability), indent=2), file=output)
