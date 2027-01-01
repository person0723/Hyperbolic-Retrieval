"""A matched-direction test of the radial ordering sufficient condition."""
from bench import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def run(seed,d,kind,n=384,K=20):
    r=np.random.default_rng(100000+seed).uniform(.5,3.5,n)
    if kind=='fixed':r.fill(r.mean())
    if kind=='gap':
        r=np.where(np.argsort(np.argsort(r))<K+1,.7,2.7)
    X=np.random.default_rng(seed).normal(size=(n,d))
    X/=np.linalg.norm(X,axis=1,keepdims=True)
    target=np.argsort(r)[:K+1]
    a,b=np.sort(r)[K:K+2]
    threshold=np.tanh(.5*(b-a))/np.tanh(r.max())
    mu=0.;parts=[]
    for start in range(0,n,48):
        I=np.arange(start,min(n,start+48))
        W=X[I]@X.T
        W[np.arange(len(I)),I]=0.
        mu=max(mu,np.max(abs(W)))
        parts.append(shortlists(original(X,r,n,I)[0],K))
    N=np.vstack(parts)
    A=csr_matrix((np.ones(N.size),(np.repeat(np.arange(n),K),N.ravel())),shape=(n,n))
    G=A.multiply(A.T).tocsr()
    nc,labels=connected_components(G,directed=False)
    core=np.flatnonzero(np.asarray(G.sum(axis=1)).ravel()>0)
    observed=len(core)==K+1 and set(core)==set(target) and G.nnz==K*(K+1)
    if mu<threshold:assert observed
    return dict(seed=seed,d=d,kind=kind,n=n,K=K,mu=mu,threshold=threshold,certified=int(mu<threshold),
                exact=int(observed),largest=np.bincount(labels).max(),isolates=n-len(core),
                edges=G.nnz//2,share=np.isin(N,target).mean())


if __name__=='__main__':
    z=pd.DataFrame([run(seed,d,kind) for d in (16,64,256,1024,4096)
                    for seed in (181,182,183) for kind in ['fixed','varied','gap']])
    z.to_csv('radial.csv',index=False)
    print(z.groupby(['kind','d'])[['mu','threshold','certified','exact','largest','isolates','edges','share']].mean().round(4).to_string())
