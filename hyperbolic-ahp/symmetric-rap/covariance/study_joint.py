from development import *
from model import spectral,orth
from spectral import project,sketch


def basis(U,r,triple,shared=True):
    """Eigenvectors of sum of squared score-gradient matrices, with per-triple scaling."""
    q,i,j,gap=triple
    X=U[q]
    a=U[i]*np.sinh(r[i,None])
    b=U[j]*np.sinh(r[j,None])
    def mat(V):
        c=np.sum(X*V,axis=1)
        s=np.sum(V*V,axis=1)+c*c
        Y=V+c[:,None]*X
        return X.T@(X*((s-2*c*c)/s)[:,None])+Y.T@(Y/s[:,None])
    M=mat(a-b) if shared else mat(a)+mat(b)
    return np.linalg.eigh(M)[1][:,::-1]


def curve(U,r,V,k,triple,seed,bits):
    E=U.copy()
    rows=[]
    for h in range(k-1):
        p=params(E,r,*triple)
        row=dict(h=h)
        for independent,tag in [(True,'ind'),(False,'joint')]:
            v=threshold_prob(*p,k-h,bits,seed=seed+84500,independent=independent)
            row[tag]=v.mean()
        rows.append(row)
        E-=(E@V[:,h])[:,None]*V[:,h]
    return rows


def calibration(U,r,n,k,V,h,seed,name,draws=256):
    # A fresh holdout sample for probability diagnostics. Never used to fit a model.
    rng=np.random.default_rng(seed+38770)
    ids=rng.choice(np.arange(n,len(r)),size=48,replace=False)
    D=original(U,r,n,ids)[0]
    N=shortlists(D,20)
    x,y=np.triu_indices(10,1)
    a=rng.integers(45,size=(48,4))
    left=np.c_[x[a],rng.integers(10,size=(48,4))]
    right=np.c_[y[a],10+rng.integers(10,size=(48,4))]
    q=np.repeat(ids,8)
    i=np.take_along_axis(N,left,1).ravel()
    j=np.take_along_axis(N,right,1).ravel()
    row=np.repeat(np.arange(48),8)
    lo=D[row,i]; hi=D[row,j]
    gap=2*np.sinh(.5*(hi+lo))*np.sinh(.5*(hi-lo))
    E=U-(U@V[:,:h])@V[:,:h].T
    p=params(E,r,q,i,j,gap)
    probs=[threshold_prob(*p,k-h,10,seed=seed+84800,independent=b) for b in (False,True)]
    da,db,c,ca,cb,_=p
    # Full-matrix Monte Carlo on all unique vectors involved in these triples.
    unique,ix=np.unique(np.r_[q,i,j],return_inverse=True)
    Q,I,J=ix.reshape(3,-1)
    T=E[unique]
    hits=np.zeros(len(q))
    for start in range(0,draws,16):
        m=k-h
        G=rng.normal(size=(min(16,draws-start)*m,U.shape[1]))
        Y=(G@T.T).reshape(-1,m,len(T))
        Y/=np.linalg.norm(Y,axis=1,keepdims=True)
        d1=.5*np.sum((Y[:,:,Q]-Y[:,:,I])**2,axis=1)
        d2=.5*np.sum((Y[:,:,Q]-Y[:,:,J])**2,axis=1)
        hits+=(gap+ca*(da-d1)-cb*(db-d2)<=0).sum(axis=0)
    freq=hits/draws
    joint,ind=probs
    out=[]
    for label,sel in [('inner',np.arange(len(q))%8<4),('outer',np.arange(len(q))%8>=4)]:
        z=dict(name=name,seed=seed,h=h,k=k,group=label,draws=draws,observed=freq[sel].mean(),
               noise=(freq*(1-freq))[sel].mean()/(draws-1))
        for tag,v in [('joint',joint),('ind',ind)]:
            z[tag]=v[sel].mean()
            z[tag+'_mse']=((freq-v)[sel]**2).mean()
        out.append(z)
    return out


def study(name,seed,root,draws=4,bits=6,small=False):
    n,d,k=(128,32,8) if small else (1536,64,16)
    if name in sources:
        n,d,k=(0,10,5) if name=='mammal' else (0,50,12)
    U,r,A=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(U))
    X,s=U[:n],r[:n]
    start=clock()
    lam,V=spectrum(X,s)
    h0=allocation(lam,k,np.inf)[0]
    ids=np.random.default_rng(seed+5090).choice(n,min(n,96),replace=False)
    triple=triples(X,s,ids,seed+6200,count=8)
    bases={'K':V,'D':basis(X,s,triple),'E':basis(X,s,triple,False)}
    common=dict(name=name,seed=seed,n=n,d=d,k=k)
    curves=[]
    for label,B in bases.items():
        for v in curve(X,s,B,k,triple,seed,bits):
            curves.append(dict(**common,basis=label,**v))
    sec=clock()-start
    picks={'Gaussian':('K',0),'Spectral':('K',h0)}
    for tag in ('ind','joint'):
        for label in ('K','D','E','all'):
            opt=min([v for v in curves if label=='all' or v['basis']==label],key=lambda z:z[tag])
            picks[label+'_'+tag]=(opt['basis'],opt['h'])
    test=np.arange(n,len(U))
    gold=original(U,r,n,test)
    N=shortlists(gold[0],20)
    P,W,_=spectral(X,k)
    records=[]
    for draw in range(draws):
        G=A if draw==0 else np.random.default_rng(seed+100000*draw).normal(size=(k,d))
        def evaluate(Y):
            z=measure(Y,r,n,test,gold)
            z['outer']=extra(Y,r,n,test,N)
            z['loss']=.5*(z['outer']+z['inv10'])
            return z
        cache={}
        for method,(b,h) in picks.items():
            key=(b if h else 'K',h)
            if key not in cache:
                B=gaussian_tail(bases[b],h,G)
                cache[key]=evaluate(keep_head(U,B,h))
            records.append(dict(**common,draw=draw,method=method,basis=b,h=h,**cache[key]))
        control={'Orthogonal':orth(G),'Unbiased':sketch(lam,V,k,np.inf,np.random.default_rng(seed+60000+draw*1000))[0]}
        if draw==0:
            control.update(PCA=P,Trace=W)
        for method,B in control.items():
            records.append(dict(**common,draw=draw,method=method,basis='-',h=-1,**evaluate(project(U,B))))
    checks=[]
    for h in sorted(set([0,min(h0,k-2)])):
        checks.extend(calibration(U,r,n,k,V,h,seed,name))
    return records,curves,checks,dict(**common,seconds=sec)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='../../data')
    p.add_argument('--start',type=int,default=120)
    p.add_argument('--stop',type=int,default=125)
    p.add_argument('--small',action='store_true')
    p.add_argument('--out',default='main')
    a=p.parse_args()
    data=[[],[],[],[]]
    for name in NAMES[:2] if a.small else NAMES:
        for seed in range(a.start,a.stop):
            t=clock()
            runs=study(name,seed,a.root,small=a.small)
            for buf,part in zip(data,runs):
                buf.extend(part if isinstance(part,list) else [part])
            print(name,seed,round(clock()-t,2),[x['basis']+str(x['h']) for x in runs[0][:10]],flush=True)
        for buf,suffix in zip(data,['','_curves','_calibration','_time']):
            pd.DataFrame(buf).to_csv(a.out+suffix+'.csv',index=False,float_format='%.10g')
