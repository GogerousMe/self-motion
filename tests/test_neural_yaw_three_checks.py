"""Scoring and motion-matching safeguards for the three-check experiment."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_three_checks_v01.py'
SPEC=importlib.util.spec_from_file_location('three_checks',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np


class ThreeChecksTests(unittest.TestCase):
    def test_gain_detects_scale_error_despite_perfect_correlation(self):
        rng=np.random.default_rng(21);true=rng.normal(size=(4,32,2))
        result=MODULE.field_scores(true*2,true)
        self.assertAlmostEqual(result['magnitude_gain'],2.)
        self.assertGreater(result['vector_mae_px_frame'],0)

    def test_matched_mean_preserves_different_spatial_patterns(self):
        rotation=MODULE.true_field(1.,0.,30)
        tx=-rotation[:,0].mean()*6/(MODULE.FX*MODULE.DT)
        translation=MODULE.true_field(0.,tx,30)
        np.testing.assert_allclose(rotation.mean(0),translation.mean(0),atol=1e-10)
        self.assertGreater(float(np.std(rotation[:,0])),.001)
        self.assertLess(float(np.std(translation[:,0])),1e-10)
        average=np.broadcast_to(rotation.mean(0),rotation.shape)
        self.assertAlmostEqual(MODULE.fit_field(average)[0][2],0.,places=10)

    def test_held_family_labels_cannot_change_its_predictions(self):
        rng=np.random.default_rng(13);x=rng.normal(size=(30,4));y=x[:,0];g=np.repeat(np.arange(3),10)
        seen=np.ones(30,dtype=bool)
        a,_,_=MODULE.grouped(x,y,g,seen,'linear')
        modified=y.copy();modified[g==0]+=500
        b,_,_=MODULE.grouped(x,modified,g,seen,'linear')
        np.testing.assert_allclose(a[g==0],b[g==0],atol=1e-10)


if __name__=='__main__':unittest.main()
