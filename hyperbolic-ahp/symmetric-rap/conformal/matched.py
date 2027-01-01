"""Compare with original Full loss after matching its initialization, anchors and global pool."""
from bench import *
from fullpool import Full


def matched(name,seed,root):
    n,d,k=(1536,64,16)
    if name in sources:n,d,k=(0,10,5) if name=='mammal' else (0,50,12)
    U,r,_=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(U))
    X,s=U[:n],r[:n]
    q=np.random.default_rng(seed+5090).choice(n,96,replace=False)
    start=clock()
    P,W,_=spectral(X,k)
    loss=DistanceProblem(X,s,q)
    local=Full(X,s,q)
    def value(x):
        z,g=loss.loss(x)
        v,h=local.loss(x)
        return z+v,g+h
    res=minimize(value,W.ravel(),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=24,maxcor=8,ftol=1.e-12,gtol=1.e-9))
    A=res.x.reshape(W.shape)
    sec=clock()-start
    test=np.arange(n,len(U))
    gold=original(U,r,n,test)
    N=shortlists(gold[0],20)
    diff=Differential(U,r,test,N,min(k-1,4))
    task=Problem(X,s,q,k)
    train=evaluate(X,s,n,q,original(X,s,n,q),task.diff,task.N,A)
    z=evaluate(U,r,n,test,gold,diff,N,A)
    return dict(name=name,seed=seed,method='Matched',n=n,d=d,k=k,fit_ms=sec*1000,status=res.status,steps=res.nit,
               train_J=train['J'],train_rec10=train['rec10'],train_defect=train['defect'],train_shape=train['shape'],**z)


if __name__=='__main__':
    rows=[]
    for name in NAMES:
        for seed in range(150,155):
            rows.append(matched(name,seed,sys.argv[1] if len(sys.argv)>1 else '../../data'))
        print(name,flush=True)
        pd.DataFrame(rows).to_csv('matched.csv',index=False)
