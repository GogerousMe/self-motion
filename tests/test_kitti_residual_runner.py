import inspect
import unittest
import numpy as np
from run_kitti_residual_heading import fields_from_v1,summarize
from mstd.learned_readout import eight_activity,UNITS


class KittiResidualRunnerTests(unittest.TestCase):
    def test_eight_channels_reconstruct_the_recorded_vector(self):
        v=np.random.default_rng(8).normal(size=(2,6,7,2))
        a=eight_activity(v)/2
        self.assertTrue((a>=0).all())
        np.testing.assert_allclose(a@UNITS,v,atol=2e-15)

    def test_formal_rejection_is_missing_and_common_gt_stays_external(self):
        branch=lambda valid,angle:dict(valid=valid,alpha_x_deg=angle,candidate_deg=5.,validity=dict(rejected_by=[]))
        rows=[dict(gt_heading_deg=0.,branches=dict(candidate=branch(False,None))),dict(gt_heading_deg=0.,branches=dict(candidate=branch(True,2.)))]
        stats=summarize(rows,'candidate',0)
        self.assertEqual(stats['coverage'],.5)
        self.assertEqual(stats['formal_mae_deg'],2.)
        self.assertEqual(stats['candidate_mae_deg'],5.)
        self.assertNotIn('truth',inspect.signature(fields_from_v1).parameters)


if __name__=='__main__':unittest.main()
