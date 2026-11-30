import unittest
import numpy as np
from mstd.direction_field_audit import partition,audit_field,neighbor_metrics,units,REGIONS
from mstd.selfmotion import Camera,Motion

class FieldAuditTests(unittest.TestCase):
    def test_partition_exhaustive_and_static_directions_undefined(self):
        d=partition(Camera(),Motion(speed_mps=3),26)
        self.assertEqual(sum((d['region']==j).sum() for j in range(len(REGIONS))),80*80)
        self.assertTrue((d['geometry_valid'][d['legacy_core']]).all())
        s=partition(Camera(),Motion(mode='static'),26)
        self.assertEqual(int(s['defined'].sum()),0)

    def test_uniform_field_does_not_pass_expansion_relation(self):
        y,x=np.indices((20,20));gt=units(np.stack([x-9.5,y+4],axis=-1));valid=np.ones((20,20),bool);region=np.ones((20,20),'u1')
        good=neighbor_metrics(gt,gt,valid,region)['horizontal']['all']
        uniform=np.zeros_like(gt);uniform[:,:,1]=1;bad=neighbor_metrics(uniform,gt,valid,region)['horizontal']['all']
        self.assertAlmostEqual(good['horizontal_difference_slope'],1.)
        self.assertAlmostEqual(good['vector_difference_mae'],0.)
        self.assertAlmostEqual(bad['horizontal_difference_slope'],0.)
        self.assertGreater(bad['vector_difference_mae'],0.)

    def test_region_votes_add_up_and_undefined_not_zero_angle(self):
        labels=partition(Camera(),Motion(speed_mps=3),26);rng=np.random.default_rng(17)
        field=rng.normal(size=(2,80,80));templates=rng.normal(size=(9,2,80,80))
        a=audit_field(field,labels,templates)
        for key in ['undefined_boundary','undefined_other']:
            self.assertIsNone(a['regions'][key]['direction']['mae'])
        self.assertAlmostEqual(sum(v['amplitude_fraction'] for v in a['regions'].values()),1.)
        np.testing.assert_allclose(np.sum([v['template_contribution'] for v in a['regions'].values()],axis=0),a['raw_template_scores'],atol=1e-12)

if __name__=='__main__':unittest.main()
