"""One cold training sample or a separate compiled-versus-loop check per process."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from dynamics import PATTERNS, Problem, dynamics, objective


def loop(problem, step, carry, inputs, stack):
    outputs = []
    for index in range(problem.steps):
        carry, output = step(carry, inputs[index])
        if output is not None:
            outputs.append(output)
    return carry, stack(outputs) if outputs else None


def snapshot(loss, carry, outputs, grads, updated):
    result = {'loss': loss}
    if outputs is not None:
        result['outputs'] = outputs
    for name, values in [('carry', carry), ('grad', grads), ('param', updated)]:
        result.update({f'{name}_{index}': value for index, value in enumerate(values)})
    return result


def measure(count, iteration, synchronize):
    synchronize()
    start = time.perf_counter()
    first_loss = iteration()
    synchronize()
    first = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(count - 1):
        final_loss = iteration()
    synchronize()
    subsequent = time.perf_counter() - start
    return dict(first_iteration_seconds=first, subsequent_iterations=count - 1,
                subsequent_seconds=subsequent, total_seconds=first + subsequent,
                steady_iteration_seconds=subsequent / (count - 1),
                first_loss=float(first_loss), final_loss=float(final_loss))


def run_jax(problem, args):
    import jax
    import jax.numpy as jnp
    import optax

    device, = jax.devices()
    if device.platform != 'gpu':
        raise RuntimeError('Select one GPU')
    metadata = dict(version=jax.__version__, device=device.device_kind, compiled_optimizer=True)
    params, initial, inputs = jax.device_put(problem.sample())
    optimizer = optax.adam(args.lr)
    state = optimizer.init(params)

    def update(weights, adam, start, increments, reference=False):
        def loss_fn(current):
            initialize, step = dynamics(problem, current, jnp.tanh)
            carry = initialize(start)
            if reference:
                carry, outputs = loop(problem, step, carry, increments, jnp.stack)
            else:
                carry, outputs = jax.lax.scan(step, carry, increments, unroll=args.unroll)
            return objective(problem, carry, outputs), (carry, outputs)

        (loss, (carry, outputs)), grads = jax.value_and_grad(loss_fn, has_aux=True)(weights)
        updates, next_state = optimizer.update(grads, adam, weights)
        updated = optax.apply_updates(weights, updates)
        if args.verify:
            return snapshot(loss, carry, outputs, grads, updated)
        return updated, next_state, loss

    compiled = jax.jit(update)
    if args.verify:
        actual = compiled(params, state, initial, inputs)
        expected = update(params, state, initial, inputs, True)
        return metadata, verify(args, jax.device_get(actual), jax.device_get(expected))

    def iteration():
        nonlocal params, state
        params, state, loss = compiled(params, state, initial, inputs)
        return loss

    def sync():
        jax.block_until_ready((params, state, initial, inputs))

    result = measure(args.num_iters, iteration, sync)
    for item in jax.tree_util.tree_leaves((params, state)):
        if not np.isfinite(np.asarray(item)).all():
            raise ValueError('Nonfinite training state')
    return metadata, result


def run_torch(problem, args):
    import torch
    from torch._higher_order_ops.scan import scan

    if torch.cuda.device_count() != 1:
        raise RuntimeError('Select one GPU')
    torch.set_float32_matmul_precision('highest')
    metadata = dict(version=torch.__version__, device=torch.cuda.get_device_name(), compiled_optimizer=False)
    weights, start, increments = problem.sample()
    initial = torch.tensor(start, device='cuda')
    inputs = torch.tensor(increments, device='cuda')
    factor = args.unroll
    bound = problem.steps // factor * factor

    @torch.compiler.allow_in_graph
    def gradients(loss, params):
        return torch.autograd.grad(loss, params)

    def solve(params, reference=False):
        initialize, step = dynamics(problem, params, torch.tanh)
        carry = initialize(initial)

        def block(current, data):
            values = []
            for index in range(factor):
                current, output = step(current, data[index])
                if output is not None:
                    values.append(output)
            return current, torch.stack(values) if values else data.new_empty(0)

        if reference:
            carry, outputs = loop(problem, step, carry, inputs, torch.stack)
        else:
            blocks = inputs[:bound].unflatten(0, (-1, factor))
            carry, groups = scan(block, carry, blocks)
            parts = [groups.flatten(0, 1)] if problem.readout == 'path' else []
            for index in range(bound, problem.steps):
                carry, output = step(carry, inputs[index])
                if output is not None:
                    parts.append(output.unsqueeze(0))
            outputs = torch.cat(parts) if parts else None
        loss = objective(problem, carry, outputs)
        grads = gradients(loss, params)
        if args.verify:
            saved = tuple(item.detach() for item in carry)
            return loss.detach(), grads, saved, None if outputs is None else outputs.detach()
        return loss.detach(), grads

    def trainer(reference):
        params = tuple(torch.tensor(value, device='cuda', requires_grad=True) for value in weights)
        optimizer = torch.optim.Adam(params, lr=args.lr, foreach=False)
        compiled = solve if reference else torch.compile(solve, fullgraph=True, backend='inductor')

        def iteration():
            loss, grads, *extras = compiled(params, reference)
            for param, grad in zip(params, grads):
                param.grad = grad
            optimizer.step()
            if args.verify:
                data = snapshot(loss, *extras, grads, params)
                return {key: value.detach().cpu().numpy() for key, value in data.items()}
            return loss

        return iteration, params, optimizer

    iteration, params, optimizer = trainer(False)
    if args.verify:
        return metadata, verify(args, iteration(), trainer(True)[0]())
    result = measure(args.num_iters, iteration, torch.cuda.synchronize)
    for param in params:
        for item in (param, *optimizer.state[param].values()):
            if not torch.isfinite(item).all().item():
                raise ValueError('Nonfinite training state')
    return metadata, result


def verify(args, actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError('Missing outputs')
    errors = {}
    for name, value in actual.items():
        np.testing.assert_allclose(value, expected[name], atol=1e-5, rtol=1e-4,
                                   equal_nan=False, err_msg=name)
        if not np.isfinite(value).all():
            raise ValueError(name)
        errors[name] = float(np.max(np.abs(value - expected[name])))
    np.savez(args.output.with_suffix('.npz'), **actual)
    return dict(max_abs_errors=errors, passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('framework', choices=('jax', 'torch'))
    parser.add_argument('pattern', choices=PATTERNS)
    parser.add_argument('--solver', choices=('euler', 'ralston'), default='euler')
    parser.add_argument('--readout', choices=('terminal', 'path'), default='path')
    for key in ('dim', 'width', 'depth', 'batch', 'steps', 'channels', 'seed'):
        parser.add_argument('--' + key, type=int, default=getattr(Problem, key))
    parser.add_argument('--unroll', type=int, default=1)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--num-iters', type=int, default=33)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    problem = Problem(**{key: vars(args)[key] for key in Problem.__dataclass_fields__})
    features = problem.features(args.unroll)
    if args.num_iters < 2 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Need at least two iterations and a finite positive learning rate')
    if args.output.suffix != '.json' or args.output.exists() or args.output.with_suffix('.npz').exists():
        parser.error('Use a new .json path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sources = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ('dynamics.py', 'benchmark.py')}
    run = run_jax if args.framework == 'jax' else run_torch
    metadata, result = run(problem, args)
    row = dict(schema='synthetic-v3', mode='verify' if args.verify else 'timing',
               framework=args.framework, problem=asdict(problem), features=features,
               source_sha256=sources, lr=args.lr, num_iters=1 if args.verify else args.num_iters,
               unroll=args.unroll, **metadata, **result)
    text = json.dumps(row, allow_nan=False, indent=2)
    args.output.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
