"""Validate the reports and plot the asymptotics."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    path=Path('results/geodesic')
    curves=pd.read_csv(path/'curves.csv')
    circ=pd.read_csv(path/'circle.csv')
    transfer=pd.read_csv(path/'transfer.csv')
    assert len(curves)==288 and len(circ)==180 and len(transfer)==1560
    assert curves['grad'].max()<1e-10
    assert (curves.profile<curves.scalar).all()
    assert (curves.scalar<=curves.hard+1e-13).all()
    assert (pd.read_csv(path/'paired.csv').hard_minus_explicit>0).all()
    f=curves.query('r==2 and d==4*k and n==32')
    g=circ.query('r==2 and d==8 and n==36 and eps<=.01').copy()
    x=np.log(1/g.eps)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    a,b,c=axes
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(length=0,pad=4,labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.65,color='#dce3e7')
    blue,red='#006675','#cb5627'
    a.plot(f.d,f.crossing,'o-',color=blue,label='Quadrature',ms=4)
    a.plot(f.d,f.critical_approx,'--',color=red,label='First correction')
    a.axhline(np.arcsinh(1),ls=':',color='#414a50',label='Limit')
    b.plot(f.d,f.gain,'o-',color=blue,ms=4,label='Quadrature')
    b.axhline(f.theory.iloc[0],ls='--',color=red,label='Theory')
    for ax in (a,b):
        ax.set_xscale('log',base=2)
        ax.set_xticks(f.d[::2],labels=f.d[::2])
        ax.set_xlabel('Source dimension  d',fontsize=9)
    a.set_ylabel('Radius at zero slope',fontsize=9)
    b.set_ylabel(r'$d^3$ times profile improvement',fontsize=9)
    c.plot(x,g.gain/g.eps**2,'o',ms=4,color=blue,label='Quadrature')
    c.plot(x,g.predicted*(x-x.iloc[-1])+(g.gain/g.eps**2).iloc[-1],
           '--',color=red,label='Predicted slope')
    c.set_xlabel(r'$\log(1/\varepsilon)$',fontsize=10)
    c.set_ylabel(r'Improvement divided by $\varepsilon^2$',fontsize=9)
    for ax,title in zip(axes,['A   Change of sign','B   Beyond a common scale','C   Circle instability']):
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11,pad=10)
        ax.legend(frameon=False,fontsize=8)
    for ext in ['png','pdf']:
        fig.savefig('figures/geodesic.'+ext,dpi=145)
    plt.close(fig)


if __name__=='__main__':
    main()
