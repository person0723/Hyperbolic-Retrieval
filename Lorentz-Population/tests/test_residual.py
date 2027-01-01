import unittest
import numpy as np
from numpy.testing import assert_allclose as close
from src.geometry import lift,gram,norm
from src.residual import basis,residual,fit_residual,compress,scores


class Residual(unittest.TestCase):
    def setUp(self):
        self.x=lift(np.random.default_rng(1234).normal(size=(100,16)))

    def test_subspace(self):
        for balanced in (True,False):
            h,q,c=basis(self.x,6,40,balanced=balanced)
            self.assertEqual(h.shape[1],np.argmin(c))
            frame=np.column_stack([h,q])
            close(frame.T@frame,np.eye(6),atol=1e-12)
            y=compress(self.x,h,q)
            close(y[:,0],self.x[:,0])
            close(y[:,1:1+h.shape[1]],self.x[:,1:]@h)

    def test_conditioned_gram(self):
        x=self.x
        h,q,_=basis(x,6,124,p=3)
        head,e,b=residual(x,h)
        for balanced in (True,False):
            law=fit_residual(x,h,q,balanced=balanced)
            y=compress(x,h,q,law)
            xx=np.column_stack([x[:,0],e])/b[:,None]
            yy=np.column_stack([y[:,0],y[:,4:]])/b[:,None]
            close(y[:,1:4],head)
            close(np.diag(gram(yy,yy)),1,atol=1e-12)
            close(gram(x,x)-gram(y,y),
                  np.outer(b,b)*(gram(xx,xx)-gram(yy,yy)),atol=1e-11)

    def test_choice(self):
        self.assertEqual(scores(np.ones(32),8).argmin(),0)
        self.assertEqual(scores([1000,100]+[1]*30,8).argmin(),2)


if __name__=='__main__':
    unittest.main()
