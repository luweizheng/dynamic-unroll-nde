"""Render the three Fig. 3 panels from summary.csv, using the revised markers and shared legend."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

FACTORS = [1, 2, 4, 5, 8, 10, 16, 20, 100]
STYLES = {'jax': ('JAX', '#1265A4', 'v', '-'), 'torch': ('PyTorch', '#C45212', 'o', '--')}
PANELS = [
    ('first_step', 'first_s', 'Compile Overhead (s)', [1, 3, 10, 30, 100, 300], (0.85, 680)),
    ('steady_step', 'steady_ms', 'Steady-State Run Time (ms)', [5, 10, 20, 40, 80], (4, 120)),
    ('total_time', 'normalized_total', 'Normalized Total Time', [0.4, 0.6, 1, 2, 4], (0.31, 6)),
]
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8.5,
        'axes.labelsize': 9,
        'axes.linewidth': 0.75,
        'pdf.fonttype': 42,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.axisbelow': True,
        'xtick.major.size': 2.8,
        'ytick.major.size': 2.8,
        'legend.frameon': False,
        'mathtext.fontset': 'dejavusans',
        'savefig.facecolor': 'white',
    }
)


def draw(axis, spec, series):
    name, field, ylabel, ticks, limits = spec
    axis.set_yscale('log')
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_yticks(ticks, [f'{tick:,}' for tick in ticks])
    axis.set_xticks(range(len(FACTORS)), FACTORS)
    axis.set(xlim=(-0.37, len(FACTORS) - 0.55), ylim=limits, xlabel=r'Unroll factor $k$', ylabel=ylabel)
    axis.grid(axis='y', color='#CBD1D6', linewidth=0.5, linestyle=':')
    if name == 'total_time':
        axis.axhline(1, color='#707780', lw=0.8, linestyle=(0, (3, 2)), zorder=1)
    for framework, (label, color, marker, style) in STYLES.items():
        rows = series[framework]
        values = [float(row[field]) for row in rows]
        axis.plot(
            range(len(rows)),
            values,
            color=color,
            label=label,
            marker=marker,
            markersize=4.9,
            markeredgewidth=0.5,
            markerfacecolor=color,
            linestyle=style,
            linewidth=1.35,
        )
        if name == 'total_time':
            index = values.index(min(values))
            axis.scatter(index, values[index], facecolors='none', edgecolors=color, s=87, lw=1, zorder=5)
            offset = (-24, 13) if framework == 'jax' else (-9, 12)
            axis.annotate(
                f'k = {FACTORS[index]}',
                (index, values[index]),
                xytext=offset,
                textcoords='offset points',
                color=color,
                weight='bold',
                fontsize=8,
            )


def render(root):
    output = root / 'figures'
    with (root / 'processed/kernel-profile/fig3.csv').open() as stream:
        records = list(csv.DictReader(stream))
    series = {key: [row for row in records if row['framework'] == key] for key in STYLES}
    for rows in series.values():
        if [int(row['k']) for row in rows] != FACTORS:
            raise ValueError('Incomplete or unordered factor grid')
    output.mkdir(parents=True, exist_ok=True)
    for index, spec in enumerate(PANELS):
        figure = plt.figure(figsize=(3.25, 2.24))
        axis = figure.add_axes([0.195, 0.215, 0.76, 0.635])
        draw(axis, spec, series)
        if index == 1:
            figure.legend(
                loc='upper center',
                ncol=2,
                bbox_to_anchor=(0.55, 1.03),
                fontsize=10,
                columnspacing=1.7,
                handletextpad=0.5,
            )
        figure.savefig(output / f'fig3_{spec[0]}.pdf')
        plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results'))
    render(parser.parse_args().root)
