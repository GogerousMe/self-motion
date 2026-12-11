"""Physical feature isolation, causal history and new-split safeguards."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_physical_temporal_probe_v01.py'
SPEC=importlib.util.spec_from_file_location('physical_probe',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np


class PhysicalTemporalTests(unittest.TestCase):
    def test_texture_fingerprint_and_activity_channels_do_not_enter_compact_features(self):
        rng=np.random.default_rng(23);x=rng.normal(size=(76,1408));a=rng.normal(size=76)
        original=MODULE.compact(x,a);changed=x.copy();changed[:,:896]+=10000
        physical=changed[:,896:].reshape(76,32,16);physical[:,:,14:16]+=10000
        np.testing.assert_array_equal(original,MODULE.compact(changed,a))

    def test_missing_past_analytic_is_flagged_and_history_is_causal(self):
        x=np.zeros((76,1408));a=np.arange(76,dtype=float);a[0]=np.nan
        c=MODULE.compact(x,a);self.assertEqual(c[0,-1],0);self.assertEqual(c[0,-2],0)
        first=MODULE.inputs(x,a);altered=a.copy();altered[11:]+=1000;second=MODULE.inputs(x,altered)
        for key in first:np.testing.assert_array_equal(first[key][:7],second[key][:7])

    def test_fresh_test_instances_and_schedules_are_separate(self):
        from neural_yaw_temporal_information_probe_v01 import make_specs
        old=make_specs();new=MODULE.fresh_specs();self.assertEqual(len(new),12)
        self.assertFalse({s['seed'] for s in old}&{s['seed'] for s in new})
        self.assertFalse({tuple(s['rate_intervals']) for s in old}&{tuple(s['rate_intervals']) for s in new})
        self.assertTrue(all(max(abs(r) for r in s['rate_intervals'])<=2 for s in new))


if __name__=='__main__':unittest.main()
