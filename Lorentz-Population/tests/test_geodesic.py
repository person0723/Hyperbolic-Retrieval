import unittest
import numpy as np
from numpy.testing import assert_allclose as close
from src.geometry import norm,unit,gram,polar
from src.geodesic import (Shell,beta_nodes,coefficients,crossing,
                          crossing_expansion,rule,predict,leading_risk)
from experiments.circle import trial


class Geodesic(unittest.TestCase):
    def test_beta(self):
        for a,b in [(.5,.5),(3,5),(256,768)]:
            x,w=beta_nodes(a,b,16)
            close(w.sum(),1.)
            close(w@x,a/(a+b))
            close(w@(x*x),a*(a+1)/(a+b)/(a+b+1))

    def test_geometry(self):
        sh=Shell(24,6,11).radius(1.7)
        g=np.random.default_rng(11)
        p=g.normal(size=11)*.05
        D,_=sh.geometry(p)
        s=np.exp(p)*sh.s
        t=np.hypot(1,s)
        close(np.cosh(D),np.outer(t,t)[:,:,None]-np.outer(s,s)[:,:,None]*sh.T)
        v=g.normal(size=11)
        h=1e-5
        close((sh.risk(p+h*v)-sh.risk(p-h*v))/(2*h),
              (sh.w*sh.gradient(p))@v,atol=1e-9)
        close(sh.w@sh.gradient(0.),2*sh.slope(),atol=1e-12)

    def test_profile(self):
        sh=Shell(32,8,18).radius(2)
        z=sh.common()
        p=sh.fit()
        self.assertLess(sh.risk(z),sh.risk(0))
        self.assertLess(sh.risk(p),sh.risk(z))
        self.assertLess(np.max(abs(sh.gradient(p))),1e-10)
        self.assertTrue(np.all(np.diff(p)>0))

    def test_phase(self):
        self.assertLess(rule(.5,32,8),0)
        self.assertGreater(rule(2,32,8),0)
        self.assertAlmostEqual(rule(np.arcsinh(1),32,8),0)
        self.assertLess(abs(crossing(128,32)-crossing_expansion(128,32)),.0006)
        self.assertLess(abs(crossing(512,128)-crossing_expansion(512,128)),.00004)

    def test_limits(self):
        d,k=1024,256
        sh=Shell(d,k,12).radius(2)
        self.assertLess(abs(sh.risk(0)/leading_risk(2,d,k)-1),.02)
        _,c,H=coefficients(2)
        obs=(sh.risk(sh.common())-sh.risk(sh.fit()))*d**3
        self.assertLess(abs(obs/(H*c*c*3)-1),.025)

    def test_circle(self):
        df=list(trial(8,2,14,10))
        self.assertGreater(df[-1]['gain'],0)
        slope=(df[-1]['gain']/1e-14-df[-3]['gain']/1e-10)/np.log(100)
        close(slope,df[-1]['predicted'],rtol=1e-4)

    def test_implementation(self):
        rng=np.random.default_rng(1)
        x=polar(np.full(64,2.),rng.normal(size=(64,32)))
        P=np.linalg.qr(rng.normal(size=(32,8)))[0]
        y=predict(x,P)
        A=norm(unit(x[:,1:])@P)
        close(np.log(norm(y[:,1:])/np.sinh(2)),rule(2,32,8,A))
        close(np.diag(gram(y,y)),1,atol=1e-11)
