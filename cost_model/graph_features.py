"""Extract graph features from one batched JAX or PyTorch integration step.

The command-line tool traces synthetic and application workloads and writes
a graph file for cost_model.fit. By default it includes the backward pass
for comparison. Use --forward-only to reproduce the online feature set.

Autotuner calls step_features directly for a user-defined step, so it
does not need a saved graph file or timing measurements.
"""

import argparse
from collections import Counter
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from synthetic.dynamics import Problem, dynamics, objective


MODULES = {'node': ('neural-ode', 'neural_ode'), 'ncde': ('neural-cde', 'neural_cde'),
           'lode': ('latent-ode', 'latent_ode'), 'fbsde': ('high-dim-pde', 'fbsde')}


def describe(operations):
    """Summarize operations in dependency order for one batched step.
    Each record supplies the operator name, input and output identifiers,
    output bytes and multiply-accumulate count. Depth follows the longest
    dependency chain. Output volume sums intermediate and final tensors.
    """
    counts = Counter()
    depth = {}
    volume = macs = 0
    for name, inputs, outputs, size, products in operations:
        counts[name] += 1
        level = 1 + max((depth.get(item, 0) for item in inputs), default=0)
        depth.update({item: level for item in outputs})
        volume += size
        macs += products
    if not macs:
        raise ValueError(f'No matrix products: {counts}')
    return dict(ops=sum(counts.values()), depth=max(depth.values()), output_bytes=volume,
                macs=macs, contractions=sum(counts[key] for key in ('dot_general', 'mm', 'addmm', 'bmm', 'mv')),
                reductions=sum(counts[key] for key in ('sum', 'reduce_sum', 'mean', 'reduce_max', 'amax')),
                operators=dict(counts))


def jax_graph(body):
    """Translate JAXPR equations into the records consumed by describe().
    For dot_general, multiply the output size by the contracted dimensions.
    """
    import numpy as np

    def operations():
        for eq in body.eqns:
            name = eq.primitive.name
            size = sum(math.prod(var.aval.shape) * np.dtype(var.aval.dtype).itemsize for var in eq.outvars)
            products = 0
            if name == 'dot_general':
                axes = eq.params['dimension_numbers'][0][0]
                products = math.prod(eq.outvars[0].aval.shape) * math.prod(eq.invars[0].aval.shape[axis] for axis in axes)
            yield name, [id(var) for var in eq.invars], [id(var) for var in eq.outvars], size, products

    return describe(operations())


def build_jax_workload(task, config, length):
    """Prepare the differentiable solve used for offline forward and reverse traces."""
    import jax
    import jax.numpy as jnp

    if task is None:
        params, initial, inputs = jax.device_put(config.sample())

        def solve(weights):
            initialize, step = dynamics(config, weights, jnp.tanh)
            carry, outputs = jax.lax.scan(step, initialize(initial), inputs)
            return objective(config, carry, outputs)
    else:
        import equinox as eqx
        module, name, solver = task
        key = jax.random.PRNGKey(config.seed)
        sizes = dict(width_size=config.width_size, depth=config.depth, key=key)
        times = jnp.linspace(0., 1., length + 1)
        batch = config.batch_size
        grids = jnp.broadcast_to(times, (batch, length + 1))
        if name == 'fbsde':
            model = module.NeuralFBSDE(dim=config.dim, **sizes)
            initial = jnp.ones((batch, config.dim))
            noise = jnp.ones((batch, length, config.dim))

            def loss(current):
                return module.loss_fn(current, initial, times, noise)
        elif name == 'ncde':
            model = module.NeuralCDE(3, config.hidden_size, unroll=1, solver=solver, **sizes)
            coeffs = tuple(jnp.ones((batch, length, 3)) for _ in range(4))

            def loss(current):
                return jax.vmap(current.logits)(grids, coeffs).sum()
        else:
            if name == 'node':
                model = module.NeuralODE(module.STATE_DIM, solver=solver, **sizes)
                initial = jnp.ones((batch, module.STATE_DIM))
            else:
                model = module.LatentODE(data_size=2, hidden_size=config.hidden_size,
                                         latent_size=config.latent_size, solver=solver, **sizes)
                initial = jnp.ones((batch, config.latent_size))

            def loss(current):
                if name == 'node':
                    return jax.vmap(current, in_axes=(None, 0))(times, initial).sum()
                return jax.vmap(current._sample)(grids, initial).sum()

        params, static = eqx.partition(model, eqx.is_inexact_array)

        def solve(weights):
            return loss(eqx.combine(weights, static))

    return solve, params, length


def jax_features(solve, params, length, forward_only=False, marks=None):
    """Extract the scan body for a batched solve, excluding outer loop setup."""
    import jax

    # Select the integration loop by direction and length, excluding unrelated scans.
    def scan_body(fn, reverse):
        graph = jax.make_jaxpr(fn)(params).jaxpr
        matches = [eq.params for eq in graph.eqns if eq.primitive.name == 'scan'
                   and eq.params['reverse'] == reverse and eq.params['length'] == length]
        if len(matches) != 1:
            raise ValueError(f'Expected one scan of length {length}, found {len(matches)}')
        return matches[0]['jaxpr'].jaxpr, matches[0]['num_carry']

    if marks is not None:
        marks.append(time.perf_counter_ns())
    forward, count = scan_body(solve, False)
    if marks is not None:
        marks.append(time.perf_counter_ns())
    # Scan outputs list the next carry first, followed by per-step outputs.
    sizes = [math.prod(var.aval.shape) for var in forward.outvars]
    result = dict(forward=jax_graph(forward), carry=sum(sizes[:count]), output=sum(sizes[count:]))
    if not forward_only:
        backward, _ = scan_body(jax.grad(solve), True)
        result['backward'] = jax_graph(backward)
    return result


def torch_graph(graph):
    """Read tensor metadata from a traced FX graph.
    Count matrix products using the inner dimension of the left operand.
    For addmm, the first argument is the additive input.
    """
    import torch
    from torch.utils._pytree import tree_leaves

    def operations():
        for op in graph.graph.nodes:
            if op.op != 'call_function':
                continue
            name = str(op.target).split('.')[1] if str(op.target).startswith('aten.') else str(op.target)
            values = [item for item in tree_leaves(op.meta['val']) if isinstance(item, torch.Tensor)]
            size = sum(value.numel() * value.element_size() for value in values)
            products = 0
            if name in ('mm', 'addmm', 'bmm', 'mv'):
                left = op.args[int(name == 'addmm')].meta['val']
                products = values[0].numel() * left.shape[-1]
            yield name, op.all_input_nodes, [op], size, products

    return describe(operations())


def build_torch_workload(task, config, length):
    """Prepare a functional step with explicit weights for offline differentiation."""
    import torch
    torch.manual_seed(config.seed)
    if task is None:
        weights, initial, inputs = config.sample()
        params = tuple(torch.tensor(item) for item in weights)
        initialize, _ = dynamics(config, params, torch.tanh)
        carry = initialize(torch.tensor(initial))
        interval = torch.tensor(inputs[0])

        def step(weights, current):
            _, advance = dynamics(config, weights, torch.tanh)
            return advance(current, interval)
    else:
        module, name, solver = task
        batch = config.batch_size
        config.solver, config.unroll = solver, 1
        if name == 'fbsde':
            model = module.NeuralFBSDE(config.dim, config.width_size, config.depth, device='cpu')
            state = torch.ones(batch, config.dim)
            carry = (state, torch.ones(batch, 1), state.clone())
            interval = (torch.tensor(0.), torch.tensor(1 / length), state.clone())
        elif name == 'node':
            model = module.NeuralODE(module.STATE_DIM, config.width_size, config.depth, solver=solver)
            carry = (torch.ones(batch, module.STATE_DIM),)
            interval = torch.tensor(1 / length)
        else:
            model = (module.NeuralCDE if name == 'ncde' else module.LatentODE)(config, 'cpu')
            carry = (torch.ones(batch, config.hidden_size),)
            interval = torch.ones(batch, 10 if name == 'ncde' else 1) / length

        class Step(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = model

            def forward(self, current):
                if name == 'fbsde':
                    updated, predicted = self.model.euler_maruyama_step_fn(current, interval)
                    return updated, (*updated, predicted)
                if name == 'node':
                    state = self.model.step(self.model.func, current[0], interval)
                else:
                    state = getattr(self.model, solver + '_step_fn')(current[0], interval)
                return (state,), None if name == 'ncde' else state

        wrapper = Step()
        params = {key: value.detach() for key, value in wrapper.named_parameters()
                  if key.startswith(('model.func.', 'model.unet.')) or key == 'model.scale'}

        def step(weights, current):
            return torch.func.functional_call(wrapper, weights, (current,))

    return step, params, carry


def torch_features(step, params, carry, forward_only=False, marks=None):
    """Trace one batched step and count state and per-step output elements."""
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.utils._pytree import tree_leaves

    def flattened(weights, current):
        updated, output = step(weights, current)
        # Keep state leaves first so terminal-only steps have zero output elements.
        leaves = tree_leaves(updated)
        if output is not None:
            leaves.extend(tree_leaves(output))
        return tuple(leaves)

    if marks is not None:
        marks.append(time.perf_counter_ns())
    forward = make_fx(flattened)(params, carry)
    if marks is not None:
        marks.append(time.perf_counter_ns())
    if forward_only:
        values = flattened(params, carry)
    else:
        # Only the backward-feature ablation needs a reverse trace.
        values, backward = torch.func.vjp(flattened, params, carry)
    state = tree_leaves(carry)
    result = dict(forward=torch_graph(forward), carry=sum(value.numel() for value in state),
                  output=sum(value.numel() for value in values[len(state):]))
    if not forward_only:
        reverse = make_fx(lambda cotangents: backward(cotangents))(
            tuple(torch.ones_like(value) for value in values))
        result['backward'] = torch_graph(reverse)
    return result


def workload_features(framework, task, config, length, forward_only=False, marks=None):
    """Build a configured workload, then trace it with the shared backend."""
    if framework == 'jax':
        workload = build_jax_workload(task, config, length)
        return jax_features(*workload, forward_only=forward_only, marks=marks)
    if framework == 'torch':
        workload = build_torch_workload(task, config, length)
        return torch_features(*workload, forward_only=forward_only, marks=marks)
    raise ValueError('Unknown framework')


def step_features(framework, step, initial_state, step_input):
    """Adapt a user step to the same forward trace used for training."""
    if framework == 'jax':
        import jax
        import jax.numpy as jnp

        # A single slice preserves scan's distinction between carry and output.
        xs = jax.tree_util.tree_map(lambda x: jnp.expand_dims(x, 0), step_input)

        def solve(state):
            return jax.lax.scan(step, state, xs, length=1)

        return jax_features(solve, initial_state, 1, forward_only=True)
    if framework == 'torch':
        def advance(_, state):
            return step(state, step_input)

        return torch_features(advance, (), initial_state, forward_only=True)
    raise ValueError('Unknown framework')


def extract(framework, root, plan, forward_only=False):
    """Trace synthetic problems in plan order and configured application solvers.
    Synthetic keys match the p1, p2, ... identifiers in timing filenames.
    Application keys pair a workload with its solver for later evaluation.
    """
    records = {}

    def add(key, task, config, length, batch):
        start = time.perf_counter()
        record = workload_features(framework, task, config, length, forward_only)
        record.update(steps=length, batch=batch, trace_seconds=time.perf_counter() - start)
        records[key] = record
        print(key, record['forward']['macs'], record.get('backward', {}).get('macs'), flush=True)

    for index, args in enumerate(plan['problems'], 1):
        problem = Problem(**args)
        add(f'p{index}', None, problem, problem.steps, problem.batch)
    for name, (folder, stem) in MODULES.items():
        sys.path.insert(0, str(root / folder))
        module = importlib.import_module(f'{framework}_{stem}')
        config = json.loads((root / 'experiments/configs' / f'{name}.json').read_text())
        for solver in config.get('solvers', ['euler-maruyama']):
            args = SimpleNamespace(**config['args'])
            length = args.num_timesteps - int(name != 'fbsde')
            key = name + '/' + solver
            add(key, (module, name, solver), args, length, args.batch_size)
            records[key]['source_sha256'] = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('framework', choices=('jax', 'torch'))
    parser.add_argument('root', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--forward-only', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    rows = extract(args.framework, args.root.resolve(), plan, args.forward_only)
    args.output.write_text(json.dumps(dict(framework=args.framework, problems=plan['problems'], rows=rows), indent=2) + '\n')
