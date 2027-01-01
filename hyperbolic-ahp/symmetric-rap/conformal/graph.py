"""Scale coherence on mutual-neighbor graphs of held-out points."""
from bench import *
from scipy.sparse import csr_matrix,diags
from scipy.sparse.csgraph import connected_components


def mutual(X,s):
    parts=[]
    for start in range(0,len(X),48):
        ids=np.arange(start,min(start+48,len(X)))
        parts.append(shortlists(original(X,s,len(X),ids)[0],20))
    N=np.vstack(parts)
    A=csr_matrix((np.ones(N.size),(np.repeat(np.arange(len(X)),20),N.ravel())),shape=(len(X),len(X)))
    G=A.multiply(A.T).tocsr()
    n,label=connected_components(G,directed=False)
    v=np.flatnonzero(label==np.bincount(label).argmax())
    M=G[v][:,v].tocsr()
    d=np.array(M.sum(axis=1)).ravel()
    L=diags(1/np.sqrt(d))
    w,V=np.linalg.eigh((L@M@L).toarray())
    gap=1-w[-2]
    i,j=M.nonzero()
    ix=i<j
    i,j=i[ix],j[ix]
    return n,v,d,i,j,gap,V[:,-2]


def moments(e,d,i,j):
    a=np.bincount(i,weights=e,minlength=len(d))+np.bincount(j,weights=e,minlength=len(d))
    mu=a/d
    scale=np.average((mu-e.mean())**2,weights=d)
    local=(((e-mu[i])**2+(e-mu[j])**2)*.5).mean()
    assert abs(local+scale-e.var())<1.e-9
    return local,scale


def graph_test(name,seed,root):
    n,d,k=(1536,64,16)
    if name in sources:n,d,k=(0,10,5) if name=='mammal' else (0,50,12)
    U,r,G=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(U))
    X,s=U[n:],r[n:]
    count,v,deg,i,j,gap,f=mutual(X,s)
    fac=2/gap-1
    e=f[i]/np.sqrt(deg[i])+f[j]/np.sqrt(deg[j])
    a,b=moments(e,deg,i,j)
    assert np.isclose(b,fac*a,rtol=1.e-6,atol=1.e-10)
    base=log_dist(X[v],s[v],i,j[:,None])[0].ravel()
    P,W,_=spectral(U[:n],k)
    A=fit(U[:n],r[:n],k,seed,'RatioRank')
    for tag,B in [('Gaussian',G),('Trace',W),('RatioRank',A)]:
        e=log_dist(project(B,X[v]),s[v],i,j[:,None])[0].ravel()-base
        a,b=moments(e,deg,i,j)
        assert b<=fac*a+1.e-10
        yield dict(name=name,seed=seed,method=tag,points=len(X),components=count,largest=len(v),
                   edges=len(i),gap=gap,upper=fac,local=a,scale=b,ratio=b/a,tightness=b/(fac*a))


if __name__=='__main__':
    rows=[]
    for name in NAMES:
        for seed in [150,151,152]:
            rows.extend(graph_test(name,seed,sys.argv[1] if len(sys.argv)>1 else '../../data'))
        print(name,flush=True)
    z=pd.DataFrame(rows)
    z.to_csv('graph.csv',index=False)
    print(z[z.method=='RatioRank'].groupby('name')[['points','largest','components','gap','upper','ratio','tightness']].mean().round(5).to_string())
