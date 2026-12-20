"""Offline RPC plumbing, geometry and exact nine-frame replay."""
import sys,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'tests')]
import collect_airsim_cadence_v01 as m
import test_airsim_heading_collection as helper

class CadenceTests(unittest.TestCase):
    def test_grid(self):
        plan=m.plan()
        self.assertEqual(plan['frames'],3672)
        self.assertEqual(len({(c['center_m'],c['kmh'],c['yaw']) for c in plan['cases']}),216)
        for case in plan['cases']:
            for key,ids in plan['windows'].items():
                self.assertEqual(len(ids),9)
                self.assertEqual(ids[4],8)
                rows=[case['poses'][i] for i in ids]
                self.assertEqual(rows[4]['distance_m'],case['center_m'])
                self.assertEqual(rows[4]['heading_deg'],0.)
                dt=float(key)/1000
                for name,step in [('time_s',dt),('distance_m',case['kmh']/3.6*dt),('heading_deg',-case['yaw']*dt)]:
                    np.testing.assert_allclose(np.diff([r[name] for r in rows]),step,atol=1e-12)

    def test_restore(self):
        h=helper.HeadingTests()
        for failed in (False,True):
            with tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
                root=Path(tmp)
                client,api,cv2=h.fake(fail=failed)
                session=m.base.Session(client,api,np,cv2,dict(road_yaw_deg=90,settle_s=.001),h.anchor(),root)
                with patch.object(m.base,'settle_render',side_effect=lambda c,t:c.simPause(True)):
                    if failed:
                        with self.assertRaises(RuntimeError):
                            m.acquire(session,root,m.plan(True))
                    else:
                        m.acquire(session,root,m.plan(True))
                        self.assertEqual(len(m.base.load(root/'c000/rows.json')),17)
                self.assertTrue(m.base.load(root/'restore.json')['ok'])

    def test_history(self):
        from replay_airsim_vertical_v01 import PRE,REF,checked,MotionEnergyV1
        if not (PRE.exists() and REF.exists()):
            self.skipTest('Local road090 validation fixtures absent')
        x=np.load(checked(PRE/'reference_and_gray.npz'))
        y=np.load(checked(REF/'local_v1_rates.npz'))
        xy=y['positions']
        for frames,expected in zip(x['gray'],y['rates']):
            model=MotionEnergyV1(160,48,.104)
            for i,frame in enumerate(frames[12:21]):
                r=model.step(frame,i*.104)
            np.testing.assert_array_equal(r[0][:,xy[:,:,1],xy[:,:,0]].transpose(1,2,0),expected[0])
