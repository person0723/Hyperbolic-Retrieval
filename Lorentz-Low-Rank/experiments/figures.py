from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})
blue, green, red = '#194770', '#008478', '#b6442b'


def main():
    Path('figures').mkdir(exist_ok=True)
    a = pd.read_csv('results/metrics.csv')
    d = pd.read_csv('results/dual.csv')
    s = a.query("method=='strain' and split=='train'").merge(d, on=['case', 'seed'])
    s['ratio'] = s.scaled / s.dual - 1
    assert s.ratio.min() > -1e-7
    print(s.groupby('case').ratio.agg(['mean', 'max']))
    h = pd.read_csv('results/holdout.csv')
    h = h[h.method == 'PCA-RAP'].pivot(index=['case', 'seed'], columns='rule', values='r5')
    h['gain'] = h.p2-h.direct
    g = h.groupby(level=0)
    summary = g.mean()
    summary['halfwidth'] = g.gain.sem()*t.ppf(.975, 29)
    summary.to_csv('results/paired.csv', float_format='%.9g')
    print(summary)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout='constrained')
    ax = axes[0]
    sub = a[a.case == 'varied'].groupby(['method', 'split']).r5.mean().unstack()
    names = ['RAP', 'PCA-RAP', 'strain', 'free', 'rank-free']
    y = np.arange(len(names))
    for label, dy, col in [('train', -.17, blue), ('query', .17, green)]:
        ax.barh(y+dy, sub.loc[names, label]*100, .32, color=col, label=label)
    ax.set(yticks=y, yticklabels=names, xlim=(0, 82), xlabel='Recall@5 (%)')
    ax.invert_yaxis()
    ax.legend(frameon=False, loc='upper right')
    ax.set_title('A   Varied radii, seeds 0–2', loc='left', fontweight='bold')
    ax = axes[1]
    ax.axvline(0, color='#aaaaaa', lw=1)
    for i, (name, row) in enumerate(summary.iterrows()):
        ax.errorbar(100*row.gain, i, xerr=100*row.halfwidth, fmt='o',
                    capsize=4, color=green if row.gain > 0 else red)
    ax.set(yticks=range(4), yticklabels=summary.index, ylim=(-.5,3.5),
           xlabel='Change in query Recall@5 (points)')
    ax.set_title('B   PCA-RAP + insertion, seeds 13–42', loc='left', fontweight='bold')
    fig.savefig('figures/retrieval.pdf')
    fig.savefig('figures/retrieval.png', dpi=160)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout='constrained')
    ax = axes[0]
    v = s.sort_values('ratio')
    for col, label, color in [('trace', 'trace bound', blue), ('dual', 'diagonal bound', green)]:
        ax.plot(np.arange(1,len(s)+1), 100*(v.scaled/v[col]-1), '.',
                label=label, color=color)
    ax.set(xlabel='Instance (sorted by diagonal gap)', ylabel='Upper / lower − 1 (%)')
    ax.legend(frameon=False)
    ax.set_title('A   Weighted strain, 42 instances', loc='left', fontweight='bold')
    ax = axes[1]
    z = pd.read_csv('results/scale.csv')
    ax.loglog(z.n, z.peak_MiB, 'o-', color=green, label='fit + insertion setup')
    ax.loglog(z.n, z.n**2*8/2**20, '--', color=blue, label='one dense matrix (formula)')
    ax.legend(frameon=False)
    ax.set(xlabel='Training size', ylabel='MiB')
    ax.set_title('B   Traced allocations', loc='left', fontweight='bold')
    fig.savefig('figures/certificates.pdf')
    fig.savefig('figures/certificates.png', dpi=160)


if __name__ == '__main__':
    main()
