"""Infinitesimal ranking risk from the random pullback metric."""
from joint import *
from scipy.special import betainc
from study import dataset,sources,NAMES,pd,measure,original
from model import shortlists
from time import perf_counter as clock


@lru_cache(None)
def beta_nodes(m,order):
    x,w=roots_jacobi(order,m/2-1,m-2)
    return (x+1)/2,w/w.sum()


def tangent_flip(A,B,C,H,m,order=24):
    """A = far minus near deterministic energy. B,C = near/far angular energies.
    H = inner product of the two remaining random tangent vectors.
    """
    A,B,C,H=np.broadcast_arrays(*map(np.asarray,(A,B,C,H)))
    diff=C-B
    span=np.sqrt(diff**2+4*np.maximum(0,B*C-H*H))
    neg=.5*(span-diff)
    x,w=beta_nodes(m,order)
    p=(m-1)/2
    cutoff=(neg[...,None]-A[...,None]*((1-x)/x))/np.maximum(span[...,None],1.e-100)
    prob=betainc(p,p,cutoff.clip(0.,1.))@w
    return np.where(span==0,(A<=0).astype(float),prob)


def log_components(u,r,v,s):
    delta=.5*np.sum((u-v)**2,axis=1)
    D=2*np.arcsinh(np.sqrt(np.sinh((r-s)/2)**2+.5*np.sinh(r)*np.sinh(s)*delta))
    fac=D/np.sinh(D)
    radial=fac*(np.sinh(s-r)-np.cosh(r)*np.sinh(s)*delta)
    angular=(fac*np.sinh(s))[:,None]*(v-(1-delta[:,None])*u)
    assert np.allclose(radial**2+np.sum(angular**2,axis=1),D**2,rtol=1.e-6,atol=1.e-10)
    return D,radial,angular


def fit_tangent(U,r,V,k,triple):
    q,i,j,_=triple
    T=U[q].copy()
    d1,s1,L=log_components(T,r[q],U[i],r[i])
    d2,s2,R=log_components(T,r[q],U[j],r[j])
    preds=[]
    for h in range(k-1):
        W=T/np.linalg.norm(T,axis=1,keepdims=True)
        left=L-(L*W).sum(1)[:,None]*W
        right=R-(R*W).sum(1)[:,None]*W
        B=np.sum(left**2,axis=1)
        C=np.sum(right**2,axis=1)
        H=np.sum(left*right,axis=1)
        A=d2*d2-d1*d1+B-C
        preds.append(float(tangent_flip(A,B,C,H,k-h).mean()))
        for Y in (T,L,R):
            Y-=(Y@V[:,h])[:,None]*V[:,h]
    return preds


def micro():
    rows=[]
    # Polar curves with different angular and radial speeds. Compare finite distances.
    r=1.5
    for m in (2,4,8,16):
        for name,s1,s2,B,C in [('angular',0.,0.,1.,1.5),
                                ('radial_far',0.,.9,1.,.6),
                                ('radial_near',.7,0.,.8,1.5)]:
            for c in (0.,.95,.995):
                A=s2*s2-s1*s1
                p=tangent_flip(A,B,C,np.sqrt(B*C)*c,m,256)
                for eps in [.3,.03,.003,.0003]:
                    ri,rj=r+eps*s1,r+eps*s2
                    ai,aj=eps*np.sqrt([B,C])/np.sinh(r)
                    f=lambda t: 2*np.sinh(.5*t)**2
                    da,db=2*np.sin(.5*np.array([ai,aj]))**2
                    ca,cb=np.sinh(r)*np.sinh([ri,rj])
                    gap=f(rj-r)-f(ri-r)+cb*db-ca*da
                    assert gap>0
                    value=threshold_prob(da,db,c,ca,cb,gap,m,15,seed=119)[0]
                    rows.append(dict(m=m,kind=name,c=c,eps=eps,limit=float(p),finite=value))
    z=pd.DataFrame(rows)
    z.to_csv('micro.csv',index=False)
    print(z[(z.eps==.0003)&(z.m==8)].to_string(index=False),flush=True)
    print('max error by scale',z.assign(err=abs(z.finite-z.limit)).groupby('eps').err.max(),flush=True)


def experiment(name,seed,root):
    n,d,k=(1536,64,16)
    if name in sources:n,d,k=(0,10,5) if name=='mammal' else (0,50,12)
    U,r,A=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(r))
    X,s=U[:n],r[:n]
    start=clock()
    lam,V=spectrum(X,s)
    ids=np.random.default_rng(seed+5090).choice(n,min(n,96),replace=False)
    triple=triples(X,s,ids,seed+6200,count=8)
    preds=fit_tangent(X,s,V,k,triple)
    h=int(np.argmin(preds))
    sec=clock()-start
    test=np.arange(n,len(U))
    gold=original(U,r,n,test)
    N=shortlists(gold[0],20)
    rows=[]
    for draw in range(4):
        G=A if draw==0 else np.random.default_rng(seed+100000*draw).normal(size=(k,d))
        Y=keep_head(U,gaussian_tail(V,h,G),h)
        stats=measure(Y,r,n,test,gold)
        D=2*np.sinh(.5*(r[test,None]-r[N]))**2+.5*np.sinh(r[test,None])*np.sinh(r[N])*np.sum((Y[test,None]-Y[N])**2,axis=2)
        stats['outer']=(D[:,:10,None]>=D[:,None,10:]).mean()
        stats['loss']=.5*(stats['outer']+stats['inv10'])
        rows.append(dict(name=name,seed=seed,draw=draw,h=h,method='TangentRisk',seconds=sec,**stats))
    return rows,[dict(name=name,seed=seed,h=t,risk=v) for t,v in enumerate(preds)]


if __name__=='__main__':
    micro()
    rows,curves=[],[]
    for name in NAMES:
        for seed in range(120,125):
            a,b=experiment(name,seed,sys.argv[1] if len(sys.argv)>1 else '../../data')
            rows.extend(a);curves.extend(b)
        print(name,flush=True)
    pd.DataFrame(rows).to_csv('tangent.csv',index=False)
    pd.DataFrame(curves).to_csv('tangent_curves.csv',index=False)
