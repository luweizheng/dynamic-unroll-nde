"""Build the matched 48-workload design and an independent timing repeat plan."""
import argparse
import json
from pathlib import Path

from .collect import jobs


def design(framework='jax', stability=False):
    configs = Path(__file__).parent / 'configs'
    shared = json.loads((configs / 'shared.json').read_text())
    # Preserve the workload IDs used in saved measurements and the stability subset.
    problems = json.loads((configs / 'pattern_specific.json').read_text())['problems']
    for profile in shared['profiles']:
        for template in shared['templates']:
            problem = {**template, **profile}
            if template['pattern'] not in ('dense', 'controlled'):
                problem.pop('channels', None)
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
