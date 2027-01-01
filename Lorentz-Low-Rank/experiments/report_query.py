"""Audit primary results, compute paired summaries and regenerate figure."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .chords import CASES_NEW
from .real import HASHES

ROOT=Path('results/query')


def load():
    main=pd.concat([pd.read_csv(ROOT/(s+'.csv')) for s in CASES_NEW])
    arc=pd.read_csv(ROOT/'arc.csv').assign(method='arc')
    grid=pd.read_csv(ROOT/'grid.csv').assign(method='grid')
    df=pd.concat([main,arc,grid],ignore_index=True)
    table=df.pivot(index=['case','seed'],columns='method',values='r10')
    assert table.shape==(260,16) and table.notna().all().all()
    assert (df.cal10-df.replay).abs().max()<1e-9
    assert (main.events<=2*main.m*100).loc[main.events.notna()].all()
    fits=df.pivot(index=['case','seed'],columns='method',values='cal10')
    assert (fits['cal-exposure'] >= fits.grid-1e-9).all()
    print('Max sweep replay error', (df.cal10-df.replay).abs().max())
    print('Strictly better than grid on calibration',
          (fits['cal-exposure']>fits.grid+1e-9).sum())
    print('Isolated choices',main.isolated.sum())
    rows=[]
    for case, z in table.groupby(level=0):
        def diff(m):
            delta=z['cal-exposure']-z[m]
            return delta.mean(),t.ppf(.975,len(z)-1)*delta.sem()
        sample=df[(df.case==case)&(df.method=='cal-exposure')]
        row=dict(case=case,alpha_median=sample.alpha.median(),
                 fraction_median=arc[arc.case==case].fraction.median(),
                 **z.mean().to_dict())
        for name in ['PCA','AHP','sphere-p2','cal-power2','grid','arc','cal-ray']:
            row['delta_'+name],row['half_'+name]=diff(name)
        rows.append(row)
    summary=pd.DataFrame(rows).set_index('case').loc[CASES_NEW]
    summary.to_csv(ROOT/'comparison.csv',float_format='%.10g')
    print(summary.iloc[:,:18].round(5).to_string())
    print(summary.iloc[:,18:].round(6).to_string())
    for names in [list(HASHES),CASES_NEW[4:]]:
        print(names,summary.loc[names].iloc[:,:18].mean().round(5).to_dict())
    return summary


def plot(z):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42})
    fig, (a,b)=plt.subplots(1,2,figsize=(10,5.3),width_ratios=[1.35,1],
                            layout='constrained')
    yy=np.arange(len(z))
    for ax in [a,b]:
        ax.set_ylim(len(z)-.5,-.5)
        ax.axhspan(-.5,3.5,color='#eaf2f7',zorder=-4)
        ax.grid(axis='x',color='#ced9df',lw=.55,zorder=-1)
    colors=['#1a4668','#b15b31','#007c70']
    for dy, key, label, c, marker in zip([-.16,0,.16],['PCA','raw-exposure','cal-exposure'],
                 ['PCA-RAP','Regression','Calibrated'],colors,['s','x','o']):
        a.scatter(z[key]*100,yy+dy,s=30,color=c,marker=marker,label=label,zorder=3)
    a.set(yticks=yy,yticklabels=z.index,xlim=(25,100),xlabel='Held-out top-10 overlap (%)')
    a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.08),ncol=3,
             handletextpad=.3,columnspacing=.9)
    a.set_title('A   Same document index',loc='left',fontweight='bold')
    b.errorbar(z.delta_PCA*100,yy,xerr=z.half_PCA*100,color=colors[2],fmt='o',
               ms=4,capsize=2)
    b.axvline(0,color=colors[0],lw=.85)
    b.set(yticks=yy,yticklabels=[],xlabel='Change from PCA-RAP (percentage points)')
    b.set_title('B   Paired differences',loc='left',fontweight='bold')
    for ext in ['png','pdf']:
        fig.savefig('figures/query.'+ext,dpi=150)


if __name__=='__main__':
    plot(load())
