"""Independent exhaustive checks for the query calibration paper."""
import unittest
from fractions import Fraction
import numpy as np
from numpy.testing import assert_allclose as close
from src.chords import (fit_segment, events, clock, geodesic, geodesic_data,
                        scores, klein, hyperboloid, exposure, regression)
from src.geometry import angular_map, project, lift, norm, gram, polar
from experiments.data import CASES, sample


def exhaustive(a, b, target):
    """Enumerate every pair crossing and interval with rational arithmetic."""
    times = {Fraction(0), Fraction(1)}
    for x, y in zip(a.tolist(), b.tolist()):
        for j in range(len(x)):
            for i in range(j):
                f, g = x[j]-x[i], y[j]-y[i]
                if f != g:
                    r = Fraction(f, f-g)
                    if 0 < r < 1:
                        times.add(r)
    t = sorted(times)
    best=0
    for r in t+[(u+v)/2 for u,v in zip(t,t[1:])]:
        val=a*(r.denominator-r.numerator)+b*r.numerator
        ranks=np.argsort(val,axis=1,kind='stable')
        n=sum(len(set(i[:len(j)]) & set(j)) for i,j in zip(ranks,target))
        best=max(n,best)
    return best/target.size


class ChordTests(unittest.TestCase):
    def test_exact_enumeration(self):
        rng=np.random.default_rng(123)
        for _ in range(180):
            n=int(rng.integers(3,15))
            h=int(rng.integers(1,min(n,5)))
            a,b=rng.integers(-4,5,size=(2,3,n))
            target=np.stack([rng.permutation(n)[:h] for _ in range(3)])
            opt=fit_segment(a,b,target)
            self.assertAlmostEqual(opt.value,exhaustive(a,b,target))
            self.assertLessEqual(opt.events,2*len(a)*h*h)

    def test_singleton_tie(self):
        a=np.array([[0,-1,1]])
        b=-a
        opt=fit_segment(a,b,np.array([[0]]))
        self.assertEqual((opt.alpha,opt.value,opt.isolated),(.5,1.,True))

    def test_sharp_components(self):
        # Target line zero alternately loses to entrants and passes leavers.
        h=6
        a=np.r_[0.,np.arange(1,2*h-1,2),-np.arange(2,2*h,2)]
        b=a.copy()
        b[1:h]-=2*h
        b[h:]+=2*h
        # Keep remaining target lines out of the top h.
        a=np.r_[a,np.full(h-1,100.)]
        b=np.r_[b,np.full(h-1,100.)]
        hits,changes=events(a,b,np.r_[0,2*h-1:3*h-2])
        self.assertEqual(hits,1)
        self.assertEqual(len(changes),2*h-2)

    def test_lorentz_clock(self):
        rng=np.random.default_rng(42)
        x,y=lift(rng.normal(size=(20,8))),lift(rng.normal(size=(20,8)))
        u,v=klein(x),klein(y)
        t,s,d=geodesic_data(u,v)
        f=.345
        alpha=np.array([clock(f,*r) for r in zip(t,s,d)])
        close(geodesic(u,v,alpha), (1-f)*u+f*v, atol=1e-12)
        z=hyperboloid(geodesic(u,v,f))
        close(np.diag(gram(z,z)),1,atol=1e-12)
        close(np.arccosh(np.diag(gram(x,z))),f*d,atol=1e-12)
        close(geodesic(u,u,.5),u,atol=1e-12)

    def test_budget(self):
        from src.chords import budget_clock, budget_alpha, budget_path
        rng = np.random.default_rng(38)
        x,y = lift(rng.normal(size=(24,6))),lift(rng.normal(size=(24,6)))
        a,b = klein(x),klein(y)
        t,s,d = geodesic_data(a,b)
        for theta in [0.,.05,.6,.999,1.]:
            z = hyperboloid(budget_path(a,b,theta))
            r = -.5*np.log1p(-theta*(1-np.exp(-2*d)))
            close(np.diag(gram(x,z)),np.cosh(r),atol=1e-11)
            close(budget_clock(budget_alpha(theta,t,s,d),t,s,d),theta)
        self.assertTrue(np.all(budget_alpha(.5,t,s,d)<=.5+1e-12))
        docs = lift(rng.normal(size=(32,6)))
        left,right = scores(docs,a),scores(docs,b)
        target = np.argsort(scores(docs,.8*a+.2*b))[:,:5]
        opt = fit_segment(left,right,target,budget=(t,s,d))
        pred = np.argsort(scores(docs,budget_path(a,b,opt.alpha)))[:,:5]
        from src.chords import recall
        close(opt.value,recall(target,pred).mean())
        for f in np.linspace(0,1,51):
            pred = np.argsort(scores(docs,budget_path(a,b,f)))[:,:5]
            self.assertLessEqual(recall(target,pred).mean(),opt.value+1e-12)

    def test_regression(self):
        x,q,_=sample(CASES['varied'],5)
        y=project(x,angular_map(x,8))
        w=exposure(x,10)
        f=regression(x,y,w)
        self.assertTrue(np.all(norm(f(q))<=norm(klein(q))+1e-12))
        close(regression(x,x,w)(q),klein(q),atol=1e-12)
        close(regression(x,y,2*w)(q),f(q),atol=1e-12)
        close(np.argsort(gram(q,x)),np.argsort(scores(x,klein(q))))

    def test_incompatible_queries(self):
        x=polar(np.array([.5,1.5]),np.array([[1.,0.],[.6,.8]]))
        q=polar(np.array([1.6,1.6]),np.array([[.6,.8],[.6,-.8]]))
        y=project(x,np.array([[1.],[0.]]))
        close(gram(q,x).argmin(1),[1,0])
        close(scores(y,np.array([[np.tanh(1.6)],[0.]])).argmin(1),[1,0])


if __name__=='__main__':
    unittest.main()
