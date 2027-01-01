"""Exact-in-parameter ordering along a Poincare dilation. No parameter grid."""
from bench import *


def transform(r,b):
    if not 0<=b<1:raise ValueError('global contraction requires 0<=b<1')
    return 2*np.arctanh(np.sqrt((1-b)/(1+b))*np.tanh(.5*r))


def factor(r,b):
    return np.sqrt(1-b*b)/(1+b*np.cosh(r))


def trust(r,t=.95):
    # lambda >= t everywhere on the database.
    c=np.cosh(r.max())
    return (1-t*t)/(t*t*c+np.sqrt(t*t*c*c+1-t*t))


def loss(H,c,N,b):
    T=H/(1+b*c)
    M=shortlists(T,10)
    def miss(k):return 1-(N[:,:k,None]==M[:,None,:k]).any(2).mean()
    vals=np.take_along_axis(T,N,1)
    a,z=np.triu_indices(10,1)
    return .4*miss(5)+.4*miss(10)+.2*(vals[:,a]>=vals[:,z]).mean()


def sweep(H,c,N,cap=.95):
    """Sweep only true-positive vs potential positive comparisons.
    H is [queries,documents] with infinite diagonal where appropriate.
    """
    m,n=H.shape
    start=loss(H,c,N,0.)
    # Multiply scores by 1+b*c_min so that every one is nonincreasing.
    last=H*((1+cap*c.min())/(1+cap*c))
    candidate=last<=np.partition(H,9,axis=1)[:,9,None]*(1+1.e-12)
    prior=np.full((m,n),10,dtype=np.int8)
    prior[np.arange(m)[:,None],N]=np.arange(10)
    candidate|=(prior<10)
    all_times=[];all_steps=[]
    for a in range(10):
        p=N[:,a]
        x=H[np.arange(m),p]
        rank=1+((H<x[:,None])&candidate).sum(1)
        u,j=np.nonzero(candidate & (prior!=a))
        d=x[u]-H[u,j]
        slope=x[u]*c[j]-H[u,j]*c[p[u]]
        valid=(d*slope<0)&(abs(d)<cap*abs(slope))
        t=-d[valid]/slope[valid]
        inc=np.sign(slope[valid]).astype(int)
        u=u[valid];j=j[valid]
        if not len(t):continue
        perm=np.lexsort((t,u))
        t=t[perm];inc=inc[perm];u=u[perm];j=j[perm]
        first=np.searchsorted(u,u)
        cum=np.r_[0,np.cumsum(inc)]
        before=rank[u]+cum[:-1]-cum[first]
        after=before+inc
        change=np.zeros(len(u),int)
        # In integer units 1/(225*m), with double counting avoided for inversions.
        for k,w in [(5,18),(10,9)]:
            if a<k:change+=w*((after>k).astype(int)-(before>k))
        change+=inc*((prior[u,j]>a)&(prior[u,j]<10))
        nz=change!=0
        all_times.append(t[nz]);all_steps.append(change[nz])
    if not all_times or not sum(map(len,all_times)):
        return np.array([0.]),np.array([start])
    knots,idx=np.unique(np.concatenate(all_times),return_inverse=True)
    steps=np.bincount(idx,weights=np.concatenate(all_steps))
    sel=steps!=0
    return np.r_[0.,knots[sel]],start+np.r_[0.,np.cumsum(steps[sel])]/(225*m)


def choose(times,risk,cap):
    # identity if optimal, else midpoint of the earliest minimizing open interval
    upto=np.searchsorted(times,cap)
    idx=np.flatnonzero(risk[:upto]<=risk[:upto].min()+1.e-11)[0]
    if not idx:return 0.,risk[0]
    hi=min(times[idx+1],cap) if idx+1<len(times) else cap
    return (times[idx]+hi)/2,risk[idx]


def study(name,seed,root):
    n,d,k=1536,64,16
    if name in sources:n,d,k=(0,10,5) if name=='mammal' else (0,50,12)
    U,r,G=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(U))
    X,s=U[:n],r[:n]
    q=np.random.default_rng(seed+5090).choice(n,96,replace=False)
    idx=np.random.default_rng(seed+7070).choice(np.setdiff1d(np.arange(n),q),96,replace=False)
    task=Problem(X,s,q,k)
    gold=original(X,s,n,idx)
    N=gold[1][:,:10]
    test=np.arange(n,len(U))
    te=original(U,r,n,test)
    T=shortlists(te[0],20)
    diff=Differential(U,r,test,T,min(k-1,4))
    c=np.cosh(s)
    P,W,_=spectral(X,k)
    for nameA,A in [('Gaussian',G),('Trace',W),('RatioRank',task.optimize(W,*CONFIG['RatioRank'])[0])]:
        Y=project(A,U)
        defect=diff.compute(A,details=True)[0].mean()
        H=np.sinh(.5*distance(Y[idx],s[idx],Y[:n],s))**2
        H[np.arange(len(idx)),idx]=np.inf
        start=clock()
        edges,risk=sweep(H,c,N)
        sec=clock()-start
        for tag,limit in [('Identity',0.),('Guard',trust(s)),('Optimal',.95),('Stress',.5)]:
            if tag in ('Identity','Stress'):
                b=limit;val=loss(H,c,N,b)
            else:b,val=choose(edges,risk,limit)
            ref=loss(H,c,N,b)
            assert abs(ref-val)<1.e-9,(val,ref,b)
            r2=transform(r,b)
            a=measure(Y,r2,n,idx,gold)
            assert abs(a['J']-ref)<1.e-8,(a['J'],ref,b)
            z=measure(Y,r2,n,test,te)
            lam=factor(r,b)
            if tag=='Guard':assert lam[:n].min()>=.95-1.e-12
            yield dict(name=name,seed=seed,model=nameA,rule=tag,b=b,events=len(edges)-1,fit_ms=sec*1.e3,
                       calib_J=ref,min_factor=lam[:n].min(),defect=defect,**z)


def check():
    rng=np.random.default_rng(10)
    for _ in range(15):
        H=rng.uniform(.02,15,(20,80));c=rng.uniform(1,10,80)
        N=shortlists(rng.normal(size=H.shape),10)
        t,y=sweep(H,c,N)
        for b in rng.uniform(0,.95,60):
            assert abs(y[np.searchsorted(t,b)-1]-loss(H,c,N,b))<1.e-10
    U,r,G=dataset('cluster',128,32,8,101,None)
    Y=project(G,U)
    for b in [0.,.3,.95]:
        s=transform(r,b);w=factor(r,b)
        d=distance(Y[:128],r[:128],Y[128:],r[128:])
        e=distance(Y[:128],s[:128],Y[128:],s[128:])
        assert np.max(abs(np.sinh(.5*e)**2/(w[:128,None]*w[128:]*np.sinh(.5*d)**2)-1))<1.e-10
    print('900 sweep probes and 49152 half-distance identities passed',flush=True)


if __name__=='__main__':
    check()
    rows=[]
    for name in NAMES:
        for seed in range(150,155):
            rows.extend(study(name,seed,sys.argv[1] if len(sys.argv)>1 else '../../data'))
            print(name,seed,flush=True)
        pd.DataFrame(rows).to_csv('dilation.csv',index=False)
