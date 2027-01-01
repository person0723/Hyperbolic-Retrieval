from joint import *
from study import pd
from crossing import inversion
from gaussian import moments
from scipy.special import betainc


def brute(a,b,c,m,ca,cb,gap,rng,num):
    vals=[]
    for start in range(0,num,4000):
        Q,X,Y=rng.normal(size=(3,min(num-start,4000),m))
        def R(U):
            return np.sum(Q*U,axis=1)/np.linalg.norm(Q,axis=1)/np.linalg.norm(U,axis=1)
        A=R(a*Q+np.sqrt(1-a*a)*X)
        B=R(b*Q+np.sqrt(1-b*b)*(c*X+np.sqrt(1-c*c)*Y))
        vals.append(np.column_stack([A*B,(gap+ca*(A-a)-cb*(B-b)<=0)]))
    V=np.vstack(vals)
    return V.mean(0),V.std(axis=0,ddof=1)/np.sqrt(len(V))


def verify():
    rng=np.random.default_rng(670)
    rows=[]
    for m in (2,4,8,16):
        for a,b,c in [(.6,.4,-.7),(.6,.4,.95),(.2,-.1,.4),(.8,.72,.7)]:
            g=a*b+np.sqrt((1-a*a)*(1-b*b))*c
            joint=mixed(a,b,g,m,80)
            mu,mu2=moments(a,m);mv,mv2=moments(b,m)
            cov=joint-mu*mv
            exact=inversion(a,b,c,m,512)
            num=threshold_prob(1-a,1-b,c,1.,1.,a-b,m,16,seed=631)[0]
            # Different positive radii, a genuine hyperbolic comparison.
            t,r,s=1.6,1.3,1.55
            ca,cb=np.sinh(t)*np.sinh([r,s])
            gap=np.cosh(t)*(np.cosh(s)-np.cosh(r))+ca*a-cb*b
            assert gap>0
            pred=threshold_prob(1-a,1-b,c,ca,cb,gap,m,16,seed=631)[0]
            indep=threshold_prob(1-a,1-b,c,ca,cb,gap,m,16,seed=631,independent=True)[0]
            (cross,flip),(se_cross,se_flip)=brute(a,b,c,m,ca,cb,gap,rng,100000)
            var=ca**2*(mu2-mu**2)+cb**2*(mv2-mv**2)-2*ca*cb*cov
            mean=gap+ca*(mu-a)-cb*(mv-b)
            bound=var/(var+mean**2) if mean>0 else 1.
            assert var>=0 and pred<bound+.001
            rows.append(dict(m=m,a=a,b=b,c=c,mixed=joint,cov=cov,mc_mixed=cross,
                z_mixed=(cross-joint)/se_cross,equal=exact,equal_qmc=num,equal_error=abs(exact-num),
                gap=gap,prob=pred,independent=indep,mc_prob=flip,z_prob=(flip-pred)/se_flip,bound=bound))
    z=pd.DataFrame(rows)
    print(z[['z_mixed','equal_error','z_prob']].abs().max())
    assert max(z.z_mixed.abs().max(),z.z_prob.abs().max())<5 and z.equal_error.max()<.002
    z.to_csv('checks.csv',index=False)


def limit():
    records=[]
    for m in (2,4,8,16):
        for c in (0.,.6,.95,.995):
            alpha,beta=1.,1.5
            p=(m-1)/2
            threshold=.5*(1-(beta-alpha)/np.sqrt((alpha+beta)**2-4*alpha*beta*c*c))
            theory=betainc(p,p,threshold)
            for eps in [1.e-2,1.e-5,1.e-9]:
                da,db=eps*alpha,eps*beta
                # Pass deficits directly to avoid cancellation at small eps.
                joint=threshold_prob(da,db,c,1.,1.,db-da,m,16,seed=621)[0]
                ind=threshold_prob(da,db,c,1.,1.,db-da,m,16,seed=621,independent=True)[0]
                records.append(dict(m=m,c=c,eps=eps,limit=theory,joint=joint,ind=ind))
    z=pd.DataFrame(records)
    v=z[z.eps==1.e-9]
    print(v[v.m==8].to_string(index=False))
    print('max error at 1e-9',abs(v.limit-v.joint).max())
    assert abs(v.limit-v.joint).max()<.002
    z.to_csv('limit.csv',index=False)


if __name__=='__main__':
    verify()
    limit()
