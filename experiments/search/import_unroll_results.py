"""Import one complete unroll-factor sweep from a benchmark runner.

Read search-k<factor>-r<repeat>.json files from a single run directory.
Pass the planned factors and repeats, plus the source files actually executed.
Preserve the result bytes and record source and result hashes in manifest.json
under <gpu>/<framework>/<workload>/<solver>/ in the output directory.

The importer refuses to overwrite a nonempty destination. After publication,
it rebuilds all summaries. It does not launch training or read config*.json.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .summarize_unroll_results import DIMENSIONS, read_sample
from .summarize_unroll_results import main as rebuild


def publish(plan, samples, root):
    """Validate the staged files before moving the complete sweep into place."""
    target = root.joinpath(*(plan[key] for key in DIMENSIONS))
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f'Archive the existing batch before replacing {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary) / 'batch'
        results = stage / 'results'
        results.mkdir(parents=True)
        plan['sha256'] = {}
        for factor in plan['unroll_factors']:
            for repeat in range(1, plan['repeats'] + 1):
                path = results / f'k{factor}-r{repeat}.json'
                if path.name not in samples:
                    raise ValueError(f'Missing search-{path.name}')
                raw = samples[path.name]
                path.write_bytes(raw)
                plan['sha256'][path.name] = hashlib.sha256(raw).hexdigest()
                read_sample(path, plan, factor)
        if set(plan['sha256']) != set(samples):
            raise ValueError('Unexpected samples outside the search plan')
        (stage / 'manifest.json').write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n')
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('input', type=Path, help='Directory containing search-k<factor>-r<repeat>.json files')
    parser.add_argument('--root', type=Path, default=Path('results/raw/unroll-search'))
    parser.add_argument('--output-dir', type=Path, help='Override the summary directory')
    parser.add_argument('--gpu', required=True, choices=('rtx4090', 'a800', 'v100'))
    parser.add_argument('--gpu-uuid')
    parser.add_argument('--driver')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--commit', help='Exact benchmark revision, if committed')
    parser.add_argument(
        '--sources', type=Path, nargs='+', required=True, help='Actual files used for this run'
    )
    parser.add_argument(
        '--factors', type=int, nargs='+', required=True, help='Planned unroll factors, including k=1'
    )
    parser.add_argument('--repeats', type=int, default=3, help='Planned runs per factor (default: 3)')
    args = parser.parse_args()
    samples = {path.name[len('search-') :]: path.read_bytes() for path in args.input.glob('search-*.json')}
    if 'k1-r1.json' not in samples:
        parser.error('Missing search-k1-r1.json')
    first = json.loads(samples['k1-r1.json'])
    if (
        args.repeats < 1
        or len(set(args.factors)) != len(args.factors)
        or 1 not in args.factors
        or not all(1 <= factor <= first['integration_steps'] for factor in args.factors)
    ):
        parser.error('Invalid factors or repeats')
    framework, workload, solver = first['framework'], first['workload'], first['solver']
    if (
        framework not in ('jax', 'torch')
        or workload not in ('node', 'ncde', 'lode', 'fbsde')
        or solver not in (('euler-maruyama',) if workload == 'fbsde' else ('euler', 'ralston'))
    ):
        parser.error('Invalid framework, workload or solver')
    config = {key: value for key, value in first.get('config', {}).items() if key not in ('output', 'unroll')}
    for key in (
        'num_iters',
        'num_timesteps',
        'seed',
        'lr',
        'batch_size',
        'optimizer',
        'dataset_size',
        'width_size',
        'depth',
        'matmul_precision',
        'dtype',
        'gpu',
        'cuda',
        'versions',
    ):
        if key in first:
            config[key] = first[key]
    plan = dict(
        schema='training-v1',
        status='current',
        run_id=args.run_id,
        gpu=args.gpu,
        framework=framework,
        workload=workload,
        solver=solver,
        data_source=framework,
        framework_version=first['versions']['jax'] if framework == 'jax' else first['torch'],
        config=config,
        integration_steps=first['integration_steps'],
        unroll_factors=args.factors,
        repeats=args.repeats,
        git_commit=args.commit,
        gpu_uuid=args.gpu_uuid,
        driver=args.driver,
        timing=first.get('timing'),
        source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.sources},
    )
    publish(plan, samples, args.root)
    rebuild(args.root, args.output_dir)


if __name__ == '__main__':
    main()
