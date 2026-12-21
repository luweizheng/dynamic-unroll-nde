"""Define synthetic NDE workloads shared by JAX and PyTorch.

Problem describes a batch of trajectories and generates reproducible inputs.
For each of the six computational patterns, dynamics builds an initializer
and a differentiable step function. The objective uses the full trajectory,
the terminal state, or residuals and terminal constraints.

benchmark.py runs the integration loop, differentiates the loss and measures
training time. See README.md for the update equations and tensor shapes.
"""
from dataclasses import dataclass
import math

import numpy as np


PATTERNS = ('ode', 'additive', 'diagonal', 'dense', 'controlled', 'coupled')


@dataclass(frozen=True)
class Problem:
    pattern: str
    dim: int = 8
    width: int = 32
    depth: int = 2
    batch: int = 16
    steps: int = 19
    channels: int = 3
    solver: str = 'euler'
    readout: str = 'path'
    seed: int = 5678

    def __post_init__(self):
        if self.pattern not in PATTERNS or self.readout not in ('path', 'terminal'):
            raise ValueError('Unknown pattern or readout')
        if min(self.dim, self.width, self.depth, self.batch, self.steps, self.channels) < 1:
            raise ValueError('All sizes must be positive')
        if self.solver not in ('euler', 'ralston') or (self.solver == 'ralston' and self.pattern != 'ode'):
            raise ValueError('Ralston is only defined for deterministic ODEs')
        if self.pattern == 'coupled' and self.readout != 'path':
            raise ValueError('The coupled objective requires per-step residuals')

    @property
    def input_dim(self):
        if self.pattern in ('controlled', 'dense'):
            return self.channels
        return 1 if self.pattern == 'ode' else self.dim

    def networks(self):
        if self.pattern == 'coupled':
            return (1,)
        if self.pattern == 'controlled':
            return (self.dim * self.channels,)
        if self.pattern in ('diagonal', 'dense'):
            return (self.dim, self.dim * (self.channels if self.pattern == 'dense' else 1))
        return (self.dim,)

    def shapes(self, output):
        sizes = [self.dim] + [self.width] * self.depth + [output]
        return tuple(zip(sizes, sizes[1:]))

    def features(self, factor):
        """Describe the workload and loop structure for one unroll factor.

        Compute parameter counts, state and output sizes, estimated linear
        operations, full blocks and remaining steps without running the model.
        """
        if not 1 <= factor <= self.steps:
            raise ValueError('Expected 1 <= unroll <= steps')
        stages = 3 if self.solver == 'ralston' else 1
        spatial = self.pattern == 'coupled'
        matrix = self.pattern in ('dense', 'controlled')
        shapes = [shape for out in self.networks() for shape in self.shapes(out)]
        params = sum((inputs + 1) * outputs for inputs, outputs in shapes)
        products = sum(inputs * outputs for inputs, outputs in shapes)
        linear_macs = self.batch * (products * stages + int(spatial) * (products - self.width))
        carry = 2 * self.dim + 1 if spatial else self.dim
        output = (1 if spatial else self.dim) if self.readout == 'path' else 0
        return dict(dim=self.dim, width=self.width, depth=self.depth, batch=self.batch,
                    steps=self.steps, input_dim=self.input_dim, params=params,
                    networks=len(self.networks()), stages=stages, spatial_gradient=int(spatial),
                    matrix_vector=int(matrix), stochastic=int(self.pattern not in ('ode', 'controlled')),
                    carry_elements=self.batch * carry, output_elements=self.batch * output,
                    step_linear_macs=linear_macs, block_linear_macs=factor * linear_macs,
                    unroll=factor, blocks=self.steps // factor, remainder=self.steps % factor)

    def sample(self):
        """Return NumPy parameters, initial states and per-step inputs from the seed.

        Inputs have shape (steps, batch, input_dim). Each step receives a time
        interval for ODEs, a control increment for controlled equations, or a
        Brownian increment for stochastic equations.
        """
        rng = np.random.default_rng(self.seed)
        initial = rng.uniform(-0.5, 0.5, (self.batch, self.dim)).astype('float32')
        shape = (self.steps, self.batch, self.input_dim)
        if self.pattern == 'ode':
            inputs = np.full(shape, 1 / self.steps, dtype='float32')
        elif self.pattern == 'controlled':
            phase = rng.uniform(0, 2 * np.pi, (1, self.batch, self.channels))
            grid = np.linspace(0, 1, self.steps + 1)[:, None, None]
            inputs = np.diff(np.sin(phase + grid), axis=0).astype('float32')
        else:
            inputs = (rng.normal(size=shape) / math.sqrt(self.steps)).astype('float32')
        params = []
        for output in self.networks():
            for fan_in, fan_out in self.shapes(output):
                weights = rng.normal(size=(fan_in, fan_out)) / math.sqrt(fan_in)
                params.extend((weights.astype('float32'), np.zeros(fan_out, dtype='float32')))
        return tuple(params), initial, inputs


def dynamics(problem, params, tanh):
    """Build initialize(state) and step(carry, increment) for the supplied backend.

    The step returns (next_carry, output). Single-state workloads carry a
    one-element tuple and emit the updated state for path readout or None for
    terminal readout. The coupled pattern carries the forward state, scalar
    value and spatial gradient, and emits a residual for each batch element.
    """
    split = 2 * (problem.depth + 1)
    drift = params[:split]
    diffusion = params[split:]
    delta = 1 / problem.steps

    def network(weights, state):
        hidden = state
        for index in range(0, len(weights) - 2, 2):
            hidden = tanh(hidden @ weights[index] + weights[index + 1])
        return hidden @ weights[-2] + weights[-1]

    def spatial(state):
        hidden = state
        activations = []
        for index in range(0, len(drift) - 2, 2):
            hidden = tanh(hidden @ drift[index] + drift[index + 1])
            activations.append(hidden)
        value = hidden @ drift[-2] + drift[-1]
        gradient = drift[-2].T
        for index in reversed(range(problem.depth)):
            gradient = (gradient * (1 - activations[index] ** 2)) @ drift[2 * index].T
        return value, gradient

    def initialize(state):
        return (state, *spatial(state)) if problem.pattern == 'coupled' else (state,)

    def contract(field, increment):
        matrix = field.reshape(problem.batch, problem.dim, problem.channels)
        return (matrix @ increment[:, :, None])[:, :, 0]

    def step(carry, increment):
        state = carry[0]
        if problem.pattern == 'coupled':
            value, gradient = carry[1:]
            noise = 0.4 * state * increment
            next_state = state + noise
            predicted = value + 0.05 * delta * (value - (state * gradient).sum(-1, keepdims=True))
            predicted = predicted + (gradient * noise).sum(-1, keepdims=True)
            next_value, next_gradient = spatial(next_state)
            return (next_state, next_value, next_gradient), next_value - predicted
        field = network(drift, state)
        if problem.pattern == 'controlled':
            updated = state + contract(field, increment)
        elif problem.pattern == 'ode':
            if problem.solver == 'ralston':
                second = network(drift, state + 0.5 * increment * field)
                third = network(drift, state + 0.75 * increment * second)
                field = (2 / 9) * field + (1 / 3) * second + (4 / 9) * third
            updated = state + increment * field
        else:
            if problem.pattern == 'additive':
                noise = increment
            else:
                sigma = network(diffusion, state)
                noise = sigma * increment if problem.pattern == 'diagonal' else contract(sigma, increment)
            updated = state + delta * field + (0.2 / math.sqrt(problem.input_dim)) * noise
        return (updated,), updated if problem.readout == 'path' else None

    return initialize, step


def objective(problem, carry, outputs):
    """Return the scalar training loss from the final carry and stacked outputs.

    Average squared states over the trajectory or at the terminal step.
    For the coupled pattern, sum the mean squared step residuals and the
    terminal errors for the value and its spatial gradient.
    """
    if problem.pattern == 'coupled':
        state, value, gradient = carry
        target = (state ** 2).mean(-1, keepdims=True)
        return ((outputs ** 2).mean() + ((value - target) ** 2).mean()
                + ((gradient - 2 * state / problem.dim) ** 2).mean())
    values = carry[0] if problem.readout == 'terminal' else outputs
    return (values ** 2).mean()
