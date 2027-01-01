from geometry import *
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'spectrum'))
from study import dataset,sources,original,measure,NAMES,pd,clock,orth
from deploy import fit_rap


def evaluate(U,r,n,ids,gold,diff,N,A):
    Y=project(A,U)
    row=measure(Y,r,n,ids,gold)
    e=log_dist(Y,r,ids,N)[0]-log_dist(U,r,ids,N)[0]
    mu=e.mean(1)
    defect,scale,G=diff.compute(A,details=True)
    ev=np.linalg.eigvalsh(G)
    return dict(**row,defect=defect.mean(),scale=np.sqrt(scale).mean(),mass=diff.mass.mean(),
                cond_med=np.median(np.sqrt(ev[:,-1]/np.maximum(ev[:,0],1.e-20))),
                shape=np.sqrt(e.var(1).mean()),bias=np.sqrt(np.mean(mu**2)),
                log_rms=np.sqrt((e**2).mean()),mean_ratio=np.exp(mu).mean())


def case(name,seed,root,pilot=False,methods=None,n=1536,d=64,k=16,steps=24):
    if pilot:n,d,k=128,32,8
    if name in sources:n,d,k=(0,10,5) if name=='mammal' else (0,50,12)
    U,r,G=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(r))
    X,s=U[:n],r[:n]
    q=np.random.default_rng(seed+5090).choice(n,min(96,n),replace=False)
    start=clock()
    P,W,_=spectral(X,k)
    spec=clock()-start
    task=Problem(X,s,q,k)
    common=clock()-start
    test=np.arange(n,len(U))
    gold=original(U,r,n,test)
    N=shortlists(gold[0],20)
    diff=Differential(U,r,test,N,min(4,k-1))
    tr=original(X,s,n,q)
    for method in (methods or ['Gaussian','Orthogonal','PCA','Trace',*CONFIG,'Full']):
        start=clock()
        base=0.;status=iters=-1
        if method=='Gaussian':A=G
        elif method=='Orthogonal':A=orth(G)
        elif method in ['Trace','PCA']:
            A=W if method=='Trace' else P
            base=spec
        elif method=='Full':
            A=fit_rap(X,s,k,method='Full',seed=seed,anchors=96,pool_size=min(n//2,384),steps=steps)
        else:
            A,res=task.optimize(W,*CONFIG[method],steps=steps)
            base=common;status=res.status;iters=res.nit
        sec=clock()-start+base
        train=evaluate(X,s,n,q,tr,task.diff,task.N,A)
        hold=evaluate(U,r,n,test,gold,diff,N,A)
        yield dict(name=name,seed=seed,method=method,n=n,d=d,k=k,fit_ms=sec*1000,status=status,steps=iters,
                   train_J=train['J'],train_rec10=train['rec10'],train_defect=train['defect'],train_shape=train['shape'],**hold)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='../../data')
    p.add_argument('--start',type=int,default=140)
    p.add_argument('--stop',type=int,default=142)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--development',action='store_true')
    p.add_argument('--out',default='dev.csv')
    args=p.parse_args()
    rows=[]
    for name in NAMES[:2] if args.pilot else NAMES:
        for seed in range(args.start,args.stop):
            t=clock()
            subset=None
            if args.development:
                subset=['Gaussian','Orthogonal','PCA','Trace',*[m for m in CONFIG if not m.startswith('Balanced')],'Full']
            rows.extend(case(name,seed,args.root,args.pilot,methods=subset))
            print(name,seed,round(clock()-t,2),flush=True)
        pd.DataFrame(rows).to_csv(args.out,index=False)
