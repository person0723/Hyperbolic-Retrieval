"""Sensitivity check with the very same training triples and new projection draws."""
from joint import *
from study import NAMES,dataset,sources,original,measure,shortlists,pd
from time import perf_counter as clock


def check(name,seed,root):
    n,d,k=(1536,64,16)
    if name in sources:n,d,k=(0,10,5) if name=='mammal' else (0,50,12)
    U,r,_=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(U))
    X,s=U[:n],r[:n]
    start=clock()
    lam,V=spectrum(X,s)
    ids=np.random.default_rng(seed+5090).choice(n,min(n,96),replace=False)
    triple=triples(X,s,ids,seed+6200,count=8)
    E=X.copy()
    curve=[]
    for h in range(k-1):
        p=params(E,s,*triple)
        curve.append([threshold_prob(*p,k-h,8,seed=seed+543210,independent=b).mean() for b in (False,True)])
        E-=(E@V[:,h])[:,None]*V[:,h]
    pick,ind=np.argmin(curve,axis=0)
    sec=clock()-start
    out=dict(name=name,seed=seed,joint=pick,ind=ind,seconds=sec)
    test=np.arange(n,len(U))
    gold=original(U,r,n,test)
    N=shortlists(gold[0],20)
    for draw in range(12):
        diffs=dict(rec10=0.,inv10=0.,loss=0.,J=0.,mrd=0.)
        if pick!=ind:
            G=np.random.default_rng(seed+900000+draw*10000).normal(size=(k,d))
            for h,sign in [(pick,1.),(ind,-1.)]:
                Y=keep_head(U,gaussian_tail(V,h,G),h)
                z=measure(Y,r,n,test,gold)
                D=2*np.sinh(.5*(r[test,None]-r[N]))**2+.5*np.sinh(r[test,None])*np.sinh(r[N])*np.sum((Y[test,None]-Y[N])**2,axis=2)
                z['loss']=.5*(z['inv10']+(D[:,:10,None]>=D[:,None,10:]).mean())
                for key in diffs:
                    diffs[key]+=sign*z[key]
        yield dict(**out,draw=draw,**diffs)


if __name__=='__main__':
    rows=[]
    for name in NAMES:
        for seed in range(120,125):
            rows.extend(check(name,seed,sys.argv[1] if len(sys.argv)>1 else '../../data'))
            print(name,seed,rows[-1]['joint'],rows[-1]['ind'],flush=True)
        pd.DataFrame(rows).to_csv('sensitivity.csv',index=False)
