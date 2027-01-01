from joint import *
from study import dataset, sources, NAMES, original, measure
from model import shortlists
from time import perf_counter as clock
import pandas as pd


def extra(Y,r,n,test,N):
    a=Y[test]
    b=Y[N]
    d=np.sinh(.5*(r[test,None]-r[N]))**2+.25*np.sinh(r[test,None])*np.sinh(r[N])*np.sum((a[:,None]-b)**2,axis=2)
    inv=(d[:,:10,None]>=d[:,None,10:]).mean()
    return inv


def case(name,seed,root,draws=3,bits=6,small=False):
    n,d,k=(128,32,8) if small else (1536,64,16)
    if name in sources:
        n,d,k=(0,10,5) if name=='mammal' else (0,50,12)
    U,r,A=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(U))
    start=clock()
    V,h0,values=fit(U[:n],r[:n],k,seed,bits)
    sec=clock()-start
    ids=np.arange(n,len(U))
    gold=original(U,r,n,ids)
    N=shortlists(gold[0],20)
    picks={'Gaussian':0,'Spectral':h0}
    for key in ('ind','joint','joint_inner','joint_outer'):
        picks[key]=int(np.argmin([x[key] for x in values]))
    common=dict(name=name,seed=seed,n=n,d=d,k=k,fit_s=sec)
    curves=[dict(**common,h=h,**v) for h,v in enumerate(values)]
    rows=[]
    for draw in range(draws):
        G=A if draw==0 else np.random.default_rng(seed+100000*draw).normal(size=(k,d))
        memo={}
        for method,h in picks.items():
            if h not in memo:
                Y=keep_head(U,gaussian_tail(V,h,G),h)
                stats=measure(Y,r,n,ids,gold)
                stats['outer']=extra(Y,r,n,ids,N)
                stats['loss']=.5*(stats['outer']+stats['inv10'])
                memo[h]=stats
            rows.append(dict(**common,draw=draw,method=method,h=h,**memo[h]))
    return curves,rows


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='../../data')
    p.add_argument('--start',type=int,default=110)
    p.add_argument('--stop',type=int,default=113)
    p.add_argument('--draws',type=int,default=3)
    p.add_argument('--bits',type=int,default=6)
    p.add_argument('--small',action='store_true')
    p.add_argument('--out',default='dev')
    a=p.parse_args()
    rows,curves=[],[]
    for name in NAMES[:2] if a.small else NAMES:
        for seed in range(a.start,a.stop):
            t=clock()
            c,z=case(name,seed,a.root,a.draws,a.bits,a.small)
            curves.extend(c);rows.extend(z)
            print(name,seed,round(clock()-t,3),[x['h'] for x in z[:6]],flush=True)
        pd.DataFrame(rows).to_csv(a.out+'.csv',index=False)
        pd.DataFrame(curves).to_csv(a.out+'_curves.csv',index=False)
