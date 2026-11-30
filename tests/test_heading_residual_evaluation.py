import unittest
import numpy as np
from evaluate_heading_residual import summarize
from check_learned_heading import model as make_mstd
from mstd.v1 import ArrayOps
from mstd.reliability_replay import reduce_fields,replay
from mstd.readout import heading_readout


class HeadingEvaluationTests(unittest.TestCase):
    def test_rejected_heading_is_not_counted_as_zero_error(self):
        rows=[dict(valid=False,alpha_x_deg=None,candidate_deg=10.,validity=dict(rejected_by=['geometry_excess'],geometry_excess=.01)),dict(valid=True,alpha_x_deg=2.,candidate_deg=2.,validity=dict(rejected_by=[],geometry_excess=.2))]
        r=summarize(rows,0.)
        self.assertEqual(r['valid_frames'],1);self.assertEqual(r['valid_fraction'],.5)
        self.assertEqual(r['formal_mae'],2.);self.assertEqual(r['candidate_mae'],6.)
        self.assertIsNone(summarize(rows,None)['formal_mae'])

    def test_batched_replay_matches_native_mstd_state_and_readout(self):
        cfg=dict(intrinsics=dict(fx_px=16.,fy_px=16.,cx_px=15.5,cy_px=15.5),mstd_template_count=9,
            mstd_dynamics=dict(tau_s=.08,gain=2.,recurrent_gain=.5,inhibition=1.,min_evidence=.02,min_margin=.001),
            mstd_validity=dict(mode='geometry_support'),mstd_readout=dict(mode='local_quadratic'))
        net=make_mstd(ArrayOps(),cfg,32,32);rng=np.random.default_rng(6);fields=[];reduced=[]
        for frame in range(4):
            a=net.templates[4].astype(float)*.3+rng.normal(0,.01,(2,32,32));b=net.templates[5].astype(float)*.4
            fields.append([a,b]);reduced.append(reduce_fields(net,[a,b],[a,b]))
        batched=replay(net,reduced,.05)
        for j in range(2):
            native=make_mstd(ArrayOps(),cfg,32,32)
            for p in range(4):
                field=fields[p][j];state=native.step(dict(vectors=field,evidence=float(np.linalg.norm(field,axis=0).mean())),.05)
                actual=batched[p][j];self.assertEqual(state['valid'],actual['valid']);self.assertEqual(state['winner_index'],actual['winner_index'])
                np.testing.assert_allclose(state['activity'],actual['activity'],atol=1e-10)
                np.testing.assert_allclose(state['template_scores'],actual['template_scores'],atol=1e-12)
                candidate=heading_readout(state['activity'],native.centers,native.spec,state['winner_index'],True,native.readout_config)
                self.assertAlmostEqual(candidate['alpha_x_deg'],actual['candidate_deg'],places=8)


if __name__=='__main__':unittest.main()
