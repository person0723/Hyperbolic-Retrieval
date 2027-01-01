"""Summaries and consistency checks for the population study."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .chords import CASES_NEW


def main():
    path=Path('results/isotropic')
    b=pd.read_csv(path/'brackets.csv')
    finest=b[b.n==8192]
    assert len(finest)==28 and (finest.relative_gap<1e-6).all()
    assert (b.lo<=b.hi).all() and (b.hi<b.scale).all() and (b.scale<b.fixed).all()
    for _,g in b.groupby(['d','k','law']):
        assert g.lo.is_monotonic_increasing and g.hi.is_monotonic_decreasing
    df=pd.read_csv(path/'transfer.csv')
    assert len(df)==1820
    shell=pd.read_csv(path/'shell.csv')
    pairs=pd.read_csv(path/'independent.csv')
    assert len(shell)==720 and len(pairs)==480
    print('Brackets at fixed radius 2')
    print(finest.query('law=="middle"')[['d','k','fixed','scale','lo','hi','boundary']].to_string(index=False,float_format='%.9f'))
    rows=[]
    for case in CASES_NEW:
        sub=df[df.case==case]
        for method in sub.method.unique():
            row=dict(case=case,method=method)
            for metric in ['strain','mre','r10','r5','worst','local10','radial','query_us']:
                table=sub.pivot(index='seed',columns='method',values=metric)
                assert table.shape==(20,7) and np.isfinite(table).all().all()
                row[metric]=table[method].mean()
                if metric in ['strain','mre','r10']:
                    for ref in ['Gaussian','Haar','PCA']:
                        diff=table[method]-table[ref]
                        row[metric+'_vs_'+ref]=diff.mean()
                        row[metric+'_half_'+ref]=t.ppf(.975,19)*diff.sem()
            rows.append(row)
    z=pd.DataFrame(rows)
    z.to_csv(path/'summary.csv',index=False,float_format='%.12g')
    for group in [CASES_NEW[:4],CASES_NEW[4:]]:
        print(z[z.case.isin(group)].groupby('method')[['strain','mre','r10','r5']].mean().round(6))
    fig,(left,right)=plt.subplots(1,2,figsize=(10.6,4.5),layout='constrained',
                                  gridspec_kw={'width_ratios':[1,1.2]})
    for ax in (left,right):
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e0e6e8',lw=.7)
    tab=shell[shell.r==2].groupby(['k','method']).scale.mean().unstack()
    ys=np.arange(len(tab))
    left.axvline(1,color='#446270',ls='--',lw=1)
    left.hlines(ys,tab.strain,tab.log,color='#97a4ae',lw=1.5)
    left.scatter(tab.strain,ys,c='#006e75',s=46,label='Gram strain',zorder=3)
    left.scatter(tab.log,ys,c='#c95124',s=46,label='Log half-chord',zorder=3)
    for i,(a,c) in enumerate(zip(tab.strain,tab.log)):
        left.text(a-.025,i,f'{a:.3f}',va='center',ha='right',fontsize=9)
        left.text(c+.025,i,f'{c:.3f}',va='center',fontsize=9)
    left.set(xlim=(.67,1.55),ylim=(3.95,-.6),yticks=ys,
             yticklabels=[f'k = {k}' for k in tab.index],xlabel='Multiplier of spatial length')
    left.legend(frameon=False,loc='lower right',ncol=2,fontsize=8)
    left.set_title('A   Opposite optimal scales',loc='left',fontweight='bold',fontsize=12,pad=10)
    a=z[z.method=='Haar'].set_index('case').loc[CASES_NEW]
    y=np.arange(len(a))
    right.axhspan(-.5,3.5,color='#e7f2f5')
    right.axvline(0,color='#446270',lw=1)
    right.errorbar(100*a.r10_vs_Gaussian,y,xerr=100*a.r10_half_Gaussian,fmt='o',
                   color='#006e75',ms=4,capsize=2,lw=1.2)
    right.set(yticks=y,yticklabels=CASES_NEW,ylim=(len(a)-.5,-.5),
              xlabel='Paired change in top-10 overlap (points)')
    right.set_title('B   Haar minus Gaussian',loc='left',fontweight='bold',fontsize=12,pad=10)
    for ext in ['png','pdf']:
        fig.savefig('figures/isotropic.'+ext,dpi=165)
    plt.close(fig)


if __name__=='__main__':
    main()
