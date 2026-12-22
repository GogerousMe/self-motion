import unittest
import sys
from pathlib import Path
import tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'tests')]
from airsim_depth_common_v01 import np,load
from continuous_planar_v01 import ContinuousPlanar
from collect_continuous_v01 import plan,acquire,Session
from replay_continuous_v01 import replay,stats
import test_airsim_heading_collection as helper
from dual_planar_v01 import predict

K=dict(fx_px=92.,fy_px=92.,cx_px=79.5,cy_px=23.5)


class ContinuousTests(unittest.TestCase):
    def test_trajectory(self):
        cfg=plan()
        self.assertEqual((cfg['frames'],cfg['outputs']),(2685,2269))
        for case in cfg['cases']:
            poses=case['poses']
            np.testing.assert_array_equal(np.diff([p['time_ms'] for p in poses]),26)
            v=np.diff([p['distance_m'] for p in poses])*3.6/.026
            self.assertTrue(v.min()>=0 and v.max()<30.001)
            if case['name']=='start_stop':
                self.assertAlmostEqual(v[0],0)
                self.assertAlmostEqual(v[-1],0)
                self.assertAlmostEqual(v.max(),30)
            if case['name']=='switch':
                self.assertAlmostEqual(poses[-1]['heading_deg'],0)

    def test_reference_center_and_dropped_slot(self):
        # Replay the actual sampled AirSim windows without fabricating missing frames.
        files=list((ROOT/'experiments/validation').glob('20261219_233452_*/samples.npz'))
        if not files:
            self.skipTest('local AirSim archive unavailable')
        with np.load(files[0]) as f:
            gray,depth=f['gray'][17],f['depth'][17]
        cfg=load(files[0].parent/'plan.json')
        ts=[round(p['time_s']*1000) for p in cfg['cases'][17]['poses']]
        k=cfg['intrinsics']
        expected=predict('x',gray,ts,416,{('x',416,'airsim'):depth},k,['airsim'])[2]['airsim']
        self.assertTrue(expected['valid'])
        for drop in [None,104,390]:
            stream=ContinuousPlanar('x',k)
            for t in range(0,833,26):
                im=gray[ts.index(t)] if t in ts and t!=drop else None
                result=stream.push(t,im,{'airsim':depth} if t==416 else {})
                if t<832:
                    self.assertIsNone(result)
            joint=result[0]
            if drop is None:
                for key,value in expected.items():
                    self.assertEqual(joint[key],value)
            else:
                self.assertFalse(joint['valid'])
                self.assertEqual(joint['omega_valid'],drop!=104)
                self.assertEqual(joint['vz_valid'],drop!=390)
            with self.assertRaises(ValueError):
                stream.push(900,None,{})

    def test_capture_and_replay(self):
        h=helper.HeadingTests()
        for fail in (False,True):
            with tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
                out=Path(tmp)
                client,api,cv2=h.fake(fail=fail)
                session=Session(client,api,np,cv2,h.route(),h.anchor(),out)
                with patch('collect_airsim_heading.settle_render',side_effect=lambda c,t:c.simPause(True)):
                    if fail:
                        with self.assertRaises(RuntimeError):
                            acquire(session,out,plan(True))
                    else:
                        acquire(session,out,plan(True))
                        rows=replay(out/'smoke',K,out)
                        self.assertEqual(len(rows),9)
                        self.assertEqual(rows[0]['center_ms'],416)
                        self.assertEqual(rows[-1]['received_index'],40)
                        self.assertAlmostEqual(rows[0]['omega_gt'],1,places=4)
                        self.assertEqual(stats(rows)['n'],9)
                self.assertTrue(load(out/'restore.json')['ok'])
                self.assertFalse(client.simIsPause())
