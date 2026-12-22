"""Run with Python 3.11 and Matplotlib. LaTeX arranges the individual panels."""

import argparse
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


def render(root):
    exp = root / 'processed'
    out = root / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    review = exp / 'analysis'

    def rows(path):
        with path.open() as f:
            return list(csv.DictReader(f))

    gpus = ['v100', 'a800', 'rtx4090']
    tasks = [w + '/' + s for w in ['node', 'ncde', 'lode'] for s in ['euler', 'ralston']] + [
        'fbsde/euler-maruyama'
    ]
    index = {
        (r['gpu'], r['framework'], r['workload'] + '/' + r['solver'], int(r['k'])): float(
            r['total_mean_seconds']
        )
        for r in rows(exp / 'unroll-search/summary.csv')
        if r['status'] == 'current' and r['num_iters'] == '1000' and r['repeats'] in ('3', '5')
    }
    cases = {}
    for r in rows(review / 'cases.csv'):
        key = r['gpu'], r['framework'], r['task']
        if r['budget'] != '1000' or key + (1,) not in index:
            continue
        seconds = float(r['seconds'])
        assert abs(index[key + (int(r['k']),)] - seconds) < 1e-5, r
        cases.setdefault(key, {})[r['method']] = r
    assert len(cases) == 42
    for key, d in cases.items():
        times = [v for k, v in index.items() if k[:3] == key]
        assert abs(float(d['oracle']['seconds']) - min(times)) < 1e-5
        assert d['full']['k'] == d['paper']['k']

    def vals(method, field, fw=None):
        return [float(d[method][field]) for key, d in cases.items() if not fw or key[1] == fw]

    for m in [
        'full',
        'oracle',
        'static',
        'fixed2',
        'fixed4',
        'first',
        'steady',
        'direct',
        'loop',
        'drop_workload',
        'drop_step',
        'drop_loop',
        'drop_block',
    ]:
        v = vals(m, 'regret_pct')
        print(
            m,
            [round(st.geometric_mean(vals(m, 'speedup', f)), 4) for f in [None, 'jax', 'torch']],
            round(st.mean(v), 3),
            sum(i <= 5 for i in v),
            sum(i > 1 for i in vals(m, 'speedup')),
        )
    print(
        'savings',
        st.median(
            float(d['fixed1']['seconds']) - float(d['full']['seconds'])
            for d in cases.values()
            if float(d['full']['speedup']) > 1
        ),
    )
    mpl.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 7.5,
            'pdf.fonttype': 42,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.linewidth': 0.55,
            'xtick.major.size': 0,
            'ytick.major.size': 0,
            'axes.axisbelow': True,
            'hatch.linewidth': 0.4,
        }
    )
    blue, orange, teal, ink = '#1265A4', '#C45212', '#008479', '#000000'

    def save(fig, name):
        fig.savefig(out / (name + '.pdf'), metadata={'CreationDate': None})
        plt.close(fig)

    def draw_speedups():
        with mpl.rc_context(
            {
                'font.family': ['Times New Roman', 'STIXGeneral'],
                'figure.dpi': 72,
                'mathtext.fontset': 'stix',
                'mathtext.default': 'it',
            }
        ):
            ink, navy, sea, orange, rule = 'black', 'black', 'black', 'black', '#DAE0E4'
            # Fig. 6: a shared diverging scale, linear on each side of the reference.
            cmap = LinearSegmentedColormap.from_list(
                'relative',
                [
                    (0, '#DBCEBC'),
                    (0.45, '#F8F5F0'),
                    (0.5, '#FFFFFF'),
                    (0.55, '#EBF1F5'),
                    (0.70, '#C4D5E1'),
                    (1, '#94B0C6'),
                ],
                N=1025,
            )

            def shade(v):
                return cmap(0.5 * v if v <= 1 else 0.5 + (v - 1) / 3.2)

            def text(c, x, y, s, size=7.2, color=ink, b=False, ha='center'):
                c.text(
                    x / c.bbox.width,
                    1 - y / c.bbox.height,
                    s,
                    fontsize=size,
                    weight=600 if b else 400,
                    ha=ha,
                    va='center',
                    color=color,
                )

            def rule_at(c, x0, x1, y, lw, col):
                c.add_artist(
                    Line2D(
                        [x0 / c.bbox.width, x1 / c.bbox.width],
                        [1 - y / c.bbox.height] * 2,
                        lw=lw,
                        color=col,
                        solid_capstyle='butt',
                    )
                )

            def box(c, x, y, w, h, col):
                c.add_artist(
                    Rectangle(
                        (x / c.bbox.width, 1 - (y + h) / c.bbox.height),
                        w / c.bbox.width,
                        h / c.bbox.height,
                        transform=c.transFigure,
                        fc=col,
                        ec='none',
                    )
                )

            c = plt.figure(figsize=(482 / 72, 22 / 72))
            text(c, 81, 6, 'Slower', 8, orange, False, 'right')
            text(c, 401, 6, 'Faster', 8, sea, False, 'left')
            for i in range(300):
                box(c, 91 + i, 2, 1.45, 7, shade(i / 150 if i <= 150 else 1 + (i - 150) / 150 * 1.6))
            for x0, num in [(0, 0), (75, 0.5), (150, 1), (225, 1.8), (300, 2.6)]:
                text(c, 91 + x0, 16, f'{num:g}×', 7.5, ink, num == 1)
                box(c, 91 + x0 - 0.4, 1, 0.8, 9, ink)
            save(c, 'legend')
            for gpu in gpus:
                for fw in ['jax', 'torch']:
                    c = plt.figure(figsize=(166 / 72, 94 / 72))
                    left = 31
                    dx = 19.25
                    for j, (lab, n) in enumerate([('NODE', 2), ('NCDE', 2), ('LODE', 2), ('FBSDE', 1)]):
                        x0 = left + 2 * j * dx
                        text(c, x0 + n * dx / 2 - (3 if n == 1 else 0), 5.2, lab, 7.6, navy, False)
                        rule_at(c, x0 + 1, x0 + dx * n - 1, 11, 0.65, rule)
                    for i, label in enumerate(['E', 'R'] * 3 + ['EM']):
                        text(c, left + (i + 0.5) * dx, 17, label)
                    for j, (m, title) in enumerate(
                        [
                            ('static', 'Full'),
                            ('fixed2', r'$k=2$'),
                            ('fixed4', r'$k=4$'),
                            ('full', 'GADUS'),
                            ('oracle', 'Search'),
                        ]
                    ):
                        y0 = 23 + 14 * j
                        if m == 'full':
                            rule_at(c, 0, left - 1, y0, 0.4, navy)
                        text(
                            c,
                            14.9,
                            y0 + 6.6,
                            title,
                            8.3 if j in (1, 2) else 7.7,
                            navy if m == 'full' else ink,
                            m == 'full',
                        )
                        for i, task in enumerate(tasks):
                            d = cases[gpu, fw, task]
                            assert (
                                int(d['static']['k'])
                                == {'node': 199, 'ncde': 99, 'lode': 19, 'fbsde': 100}[task.split('/')[0]]
                            )
                            v = float(d[m]['speedup'])
                            assert (
                                0 < v <= 2.6
                                and abs(v - float(d['fixed1']['seconds']) / float(d[m]['seconds'])) < 1e-7
                            )
                            color = shade(v)
                            box(c, left + i * dx, y0, dx - (1.25 if i in (1, 3, 5) else 0.4), 13.3, color)
                            text(c, left + (i + 0.5) * dx - 0.4, y0 + 6.6, f'{v:.2f}', 7.8, ink, m == 'full')
                    save(c, gpu + '-' + fw)

    draw_speedups()
    fig = plt.figure(figsize=(3.40, 1.65))
    ax = fig.add_axes([0.17, 0.235, 0.804, 0.715])
    for m, c, ls, label in [
        ('fixed2', teal, '--', '$k=2$'),
        ('fixed4', orange, ':', '$k=4$'),
        ('full', blue, '-', 'GADUS'),
    ]:
        v = sorted(vals(m, 'regret_pct'))
        ax.step(
            [0] + v + [70],
            [0] + [100 * i / len(v) for i in range(1, len(v) + 1)] + [100],
            where='post',
            lw=1.55,
            color=c,
            ls=ls,
            label=label,
        )
    ax.axvline(5, color=ink, lw=0.6, ls='--')
    ax.set(
        xlim=(0, 66),
        ylim=(0, 104),
        xticks=[0, 5, 15, 25, 35, 45, 55, 65],
        yticks=[0, 25, 50, 75, 100],
        xlabel='Regret Threshold (%)',
        ylabel='Cases at or Below (%)',
    )
    ax.grid(axis='y', color='#CBD1D6', lw=0.5, linestyle=':')
    ax.legend(loc='lower right', frameon=False, fontsize=8)
    save(fig, 'regret')
    fig = plt.figure(figsize=(3.40, 1.65))
    ax = fig.add_axes([0.155, 0.235, 0.825, 0.715])
    budgets = rows(exp / 'budgets/rtx4090/budgets.csv')
    for j, b in enumerate(['100', '1000']):
        v = []
        for t in ['100', '1000']:
            a = [float(r['regret_pct']) for r in budgets if r['budget'] == t and r['score_budget'] == b]
            assert len(a) == 6
            v.append(st.mean(a))
        print('score', b, v)
        bars = ax.bar(
            [i + (j - 0.5) * 0.32 for i in range(2)],
            v,
            0.30,
            label='Select for ' + format(int(b), ','),
            color=[teal, '#235D96'][j],
            hatch=['///', ''][j],
            edgecolor='#202833',
            linewidth=0.3,
        )
        ax.bar_label(bars, fmt='%.2f', padding=1, bbox=dict(facecolor='white', edgecolor='none', pad=0.3))
    ax.set(
        ylim=(0, 34),
        yticks=[0, 5, 10, 15, 20, 25],
        xticks=[0, 1],
        xticklabels=['100', '1,000'],
        xlabel='Actual Training Iterations',
        ylabel='Mean Regret (%)',
    )
    ax.grid(axis='y', color='#CBD1D6', lw=0.5, linestyle=':')
    ax.legend(
        loc='upper center', ncol=2, frameon=True, framealpha=1, edgecolor='none', borderpad=0.15, fontsize=7.5
    )
    save(fig, 'budgets')
    for g in gpus:
        results = json.loads((exp / 'diffrax' / g / 'summary.json').read_text())['results']
        ratios = []
        for r in results:
            d = cases[g, 'jax', r['task']]
            assert abs(float(d['fixed1']['seconds']) - r['k1_seconds']) < 1e-5
            baseline = float(d['fixed1']['seconds'])
            selected = float(d['full']['seconds'])
            ratios.append([r['diffrax_seconds'] / baseline, r['diffrax_seconds'] / selected, baseline / selected])
        print(g, [round(st.geometric_mean(a), 3) for a in zip(*ratios)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results'))
    render(parser.parse_args().root)
