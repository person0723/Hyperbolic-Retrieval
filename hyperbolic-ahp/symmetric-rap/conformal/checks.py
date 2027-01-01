from bench import *


def gradients():
    U,r,G=dataset('cluster',128,32,8,101,None)
    X,s=U[:128],r[:128]
    problem=Problem(X,s,np.arange(48),8)
    rng=np.random.default_rng(302)
    for method,(mode,rank,reg) in CONFIG.items():
        def value(A):return problem.objective(A,mode,rank)
        v,g=value(G)
        assert abs(np.sum(G*g))<1.e-10
        err=[]
        for _ in range(6):
            H=rng.normal(size=G.shape)
            H/=np.linalg.norm(H)
            step=1.e-6
            z=(value(G+step*H)[0]-value(G-step*H)[0])/(2*step)
            err.append(abs(np.sum(g*H)-z))
        print(method,'max gradient error',max(err))
        assert max(err)<1.e-7


def bound():
    rng=np.random.default_rng(401)
    Z=rng.normal(size=(1000,120))
    x,y=np.triu_indices(10,1)
    inv=(Z[:,x]>=Z[:,y]).mean()
    Y=np.c_[Z[:,:10],np.sort(Z[:,10:])[:,:10]]
    def miss(k):
        idx=np.argsort(Z,axis=1)[:,:k]
        loss=(idx>=k).sum(1)
        a=np.sort(Z[:,:k])[:,::-1]
        b=np.sort(Z[:,k:])[:,:k]
        assert np.all(loss==(a>b).sum(1))
        return loss.mean()/k
    J=.4*(miss(5)+miss(10))+.2*inv
    V=violation(Y,.04)[0]
    assert V>=J and abs(violation(Z,.04)[0]-V)<1.e-12
    assert abs(violation(Y+rng.normal(size=(len(Y),1)),.04)[0]-V)<1.e-12
    print('1000 exact miss identities for each k; J and hinge',J,V)


def pullback():
    U,r,G=dataset('tree',128,32,8,103,None)
    u=U[0];x=U[1]-U[1]@u*u;x/=np.linalg.norm(x)
    z=G@u;t=np.linalg.norm(z);y=z/t
    w=(G@x-y*(y@(G@x)))/t
    a=.45;rr=1.3
    exact=np.sqrt(a*a+w@w)
    error=[]
    for step in [.1,.01,.001,.0001]:
        v=np.cos(step/np.sinh(rr))*u+np.sin(step/np.sinh(rr))*x
        b=project(G,v[None])[0]
        H=np.sinh(.5*a*step)**2+.25*np.sinh(rr)*np.sinh(rr+a*step)*np.sum((y-b)**2)
        error.append(abs(2*np.arcsinh(np.sqrt(H))/step-exact))
    print('speed error',error)
    assert error[-1]<1.e-4


if __name__=='__main__':
    gradients()
    bound()
    pullback()
