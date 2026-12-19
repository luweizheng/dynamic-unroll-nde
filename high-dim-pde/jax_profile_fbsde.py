"""Count device kernels in the fourth FBSDE iteration using Nsight Systems."""

import ctypes
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

from fbsde_common import parse_args, write_result


def capture(args):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import optax
    from jax_fbsde import NeuralFBSDE, make_batch, synchronize, train_step

    device, = jax.devices()
    if device.platform != 'gpu':
        raise RuntimeError('Expected one CUDA GPU')
    times = jnp.linspace(args.t0, args.terminal_time, args.num_timesteps + 1, dtype=jnp.float32)
    model_key, key = jr.split(jr.PRNGKey(args.seed))
    model = NeuralFBSDE(args.dim, args.width_size, args.depth, key=model_key)
    optimizer = optax.adam(args.lr)
    state = optimizer.init(eqx.filter(model, eqx.is_array))
    batches = []
    for _ in range(args.num_iters):
        key, batch_key = jr.split(key)
        batches.append(make_batch(batch_key, args.batch_size, args.dim, times))
    synchronize((model, state, times, batches))
    for initial, increments in batches[:-1]:
        loss, model, state = train_step(model, state, optimizer, initial, times, increments, args.unroll)
    synchronize((loss, model, state))
    driver = ctypes.CDLL('libcuda.so.1')
    initial, increments = batches[-1]
    if driver.cuProfilerStart() != 0:
        raise RuntimeError('Cannot start CUDA capture')
    result = train_step(model, state, optimizer, initial, times, increments, args.unroll)
    synchronize(result)
    if driver.cuProfilerStop() != 0:
        raise RuntimeError('Cannot stop CUDA capture')


def profile_iteration(args):
    import jax
    import jaxlib

    with TemporaryDirectory() as directory:
        base = Path(directory) / 'capture'
        subprocess.run([os.environ.get('NSYS', 'nsys'), 'profile', '--trace=cuda', '--sample=none',
                        '--cpuctxsw=none', '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                        '--export=sqlite', '--output', str(base), sys.executable, __file__,
                        '--capture', *sys.argv[1:]], check=True)
        with sqlite3.connect(f'file:{base}.sqlite?mode=ro', uri=True) as db:
            kernels = dict(db.execute('SELECT names.value, COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel '
                                      'JOIN StringIds AS names ON names.id = kernel.demangledName '
                                      'GROUP BY names.value'))
            count, devices = db.execute('SELECT COUNT(*), COUNT(DISTINCT deviceId) '
                                        'FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()
            if not count or devices != 1 or count != sum(kernels.values()):
                raise RuntimeError('Invalid CUDA kernel capture')
    return dict(iteration=args.num_iters, kernels=count, by_name=kernels, framework='jax',
                backend='gpu', dtype='float32', jax=jax.__version__, jaxlib=jaxlib.__version__,
                solver='euler-maruyama', unroll=args.unroll, num_iters=args.num_iters, seed=args.seed)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--capture']:
        capture(parse_args(sys.argv[2:], fixed_iters=4))
    else:
        args = parse_args(fixed_iters=4)
        write_result(profile_iteration(args), args.output)
