import unittest
import numpy as np
from numpy.testing import assert_allclose as close
from scipy.optimize import minimize
from src.isotropic import (mean_projection,direction_law,shell_scales,fit_law,
                           profile,loss)
from src.geometry import gram,polar,unit,norm


class Population(unittest.TestCase):
    def test_beta(self):
        for d,k in [(32,1),(32,8),(6,5)]:
            m,p=direction_law(d,k,30,'mean')
            r,_=direction_law(d,k,30,'rms')
            close(p@m,mean_projection(d,k))
            close(p@(r*r),k/d)
            self.assertTrue(np.all(r>=m-1e-13))

    def test_profile(self):
        s=np.sinh(np.linspace(.1,3,25))
        r=np.linspace(.01,1,25)
        a,b=.91,.02
        z=profile(a,b,s,r)
        close(a*np.hypot(1,s)/np.hypot(1,z)+b*s*r/z,1,atol=2e-12)
        close(profile(1,.02,s,np.zeros_like(s)),s)
        self.assertTrue(np.all(np.diff(z)>0))

    def test_numerical_minimum(self):
        d,k=12,3
        s=np.sinh([.8,1.3])
        r,p=direction_law(d,k,6,'mean')
        opt=fit_law(d,k,s,count=6,mode='mean')
        r,p,s=np.tile(r,2),np.tile(p,2)/2,np.repeat(s,6)
        def obj(w):
            return loss(s,r,p,np.sqrt(w),d,k)
        res=minimize(obj,s*s,bounds=[(1e-9,None)]*len(p),
                     method='L-BFGS-B',options={'ftol':1e-15,'gtol':1e-9})
        close(opt.cost,res.fun,atol=2e-9)
        close(opt.cost,opt.lower,atol=1e-12)
        w=np.arange(1,len(p)+1)*.07
        self.assertLessEqual(obj(.4*w+.6*w[::-1]),.4*obj(w)+.6*obj(w[::-1]))

    def test_nested_bounds(self):
        for k in [1,4,8]:
            bounds=[]
            for n in [8,32,128]:
                lo,hi=[fit_law(16,k,[1.,3.],count=n,mode=mode)
                       for mode in ('rms','mean')]
                self.assertLess(lo.lower,hi.cost)
                self.assertLess(hi.cost,hi.fixed)
                bounds.append([lo.lower,-hi.cost])
            self.assertTrue((np.diff(bounds,axis=0)>-1e-11).all())

    def test_isometry_and_feasibility(self):
        rng=np.random.default_rng(78)
        x=polar(rng.uniform(.1,3,100),rng.normal(size=(100,12)))
        p=np.linalg.qr(rng.normal(size=(12,4)))[0]
        f=fit_law(12,4,norm(x[:,1:]),count=8)
        y=f.transform(x,p)
        close(np.diag(gram(y,y)),1,atol=1e-12)
        u=np.linalg.qr(rng.normal(size=(4,4)))[0]
        yu=f.transform(x,p@u)
        close(y[:,1:]@u,yu[:,1:],atol=1e-11)
        self.assertTrue(np.all(y[:,0]>=1))

    def test_two_scales(self):
        for k in [2,4,8,12]:
            shrink,grow=shell_scales(16,k)
            self.assertLess(shrink,1)
            self.assertGreater(grow,1)
            h=mean_projection(16,k)
            def cost(x):
                return (1-x*x)**2+1/16+x**4/k-2*h*h*x*x/k
            close(cost(1)-cost(shrink),(1-h*h)**2/(k*(k+1)))
            self.assertLess(fit_law(16,k,1,count=128,mode='mean').cost,cost(shrink))

    def test_conditioning_inequality(self):
        # An exactly rotationally balanced finite conditional orbit.
        rng=np.random.default_rng(211)
        k=3
        u=np.vstack((np.eye(k),-np.eye(k)))
        u=np.column_stack([.6*u,.8*np.ones(6)])
        v=rng.normal(size=(6,k))
        z=np.sqrt(np.mean(norm(v)**2))
        M=rng.normal(size=(k,k))
        M=np.vstack([M/np.linalg.norm(M),np.zeros(k)])
        self.assertLessEqual((u@M*v).sum()/len(u),.6*z/np.sqrt(k))
        self.assertLessEqual(np.hypot(1,norm(v)).mean(),np.hypot(1,z))


if __name__=='__main__':
    unittest.main()
