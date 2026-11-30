import unittest,sys
from pathlib import Path
import numpy as np
try:import torch
except ImportError:torch=None
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from train_vote_moment_readout import horizontal_moment_loss

@unittest.skipIf(torch is None,'PyTorch required for offline training loss checks')
class VoteMomentTests(unittest.TestCase):
    def setup_data(self):
        x=np.linspace(-.8,.8,9);g=np.column_stack([x,np.sqrt(1-x*x)])
        target=torch.tensor(g);selected=torch.arange(9);groups=torch.zeros(9,dtype=torch.long);votes=torch.arange(1.,10.,dtype=torch.float64)
        return target,selected,groups,votes

    def test_correct_expansion_zero_uniform_positive(self):
        gt,selected,groups,votes=self.setup_data();good,_,_=horizontal_moment_loss(gt,gt,selected,groups,votes)
        uniform=torch.tensor(np.tile([0.,1.],(9,1)),requires_grad=True);bad,_,_=horizontal_moment_loss(uniform,gt,selected,groups,votes)
        self.assertLess(abs(float(good)),1e-14);self.assertGreater(float(bad.detach()),0.)
        bad.backward();self.assertTrue(torch.isfinite(uniform.grad).all());self.assertGreater(float(uniform.grad.abs().sum()),0.)

    def test_vote_scaling_invariance_and_unknown_rows_excluded(self):
        gt,selected,groups,votes=self.setup_data();pred=gt.clone();pred[:,0]*=.6
        a,*_=horizontal_moment_loss(pred,gt,selected,groups,votes);b,*_=horizontal_moment_loss(pred,gt,selected,groups,votes*3)
        torch.testing.assert_close(a,b)
        p=torch.cat([pred,torch.tensor([[99.,-44.]])]);g=torch.cat([gt,torch.tensor([[-100.,50.]])])
        c,*_=horizontal_moment_loss(p,g,selected,groups,votes);torch.testing.assert_close(a,c)

if __name__=='__main__':unittest.main()
