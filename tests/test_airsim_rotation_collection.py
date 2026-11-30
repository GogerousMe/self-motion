"""Analytic geometry, same world path and fake RPC/restore regression."""
import io,json,sys,tempfile,unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'tests')]
import collect_airsim_rotation as m
from test_airsim_heading_collection import HeadingTests

class RotationTests(unittest.TestCase):
    def config(self):return dict(yaw_rates_deg_s=[-1.,1.],initial_translation_heading_deg=0.)
    def test_signed_heading_and_rotation_rate(self):
        route=dict(frame_ms=104,road_yaw_deg=90,frames=100,speed_mps=30/3.6)
        for spec in m.specs(self.config(),route):
            rows=[]
            for i in range(100):
                t,d,h=m.target_at(spec,i,route)
                rows.append(dict(scene_pose=m.base.camera_target([0,0,-1.4],90,d,h)))
            truth=m.measured_truth(rows,104,spec['speed_mps']==0)
            for i,r in enumerate(truth):
                if spec['speed_mps']==0:self.assertIsNone(r['alpha_x_deg']);self.assertAlmostEqual(r['displacement_m'],0)
                else:self.assertAlmostEqual(r['alpha_x_deg'],-spec['yaw_rate_deg_s']*i*.104,places=8)
                self.assertAlmostEqual(r['nominal_yaw_rate_deg_s'],spec['yaw_rate_deg_s'],places=8)
                self.assertAlmostEqual(r['nominal_speed_mps'],spec['speed_mps'],places=8)
    def test_fake_capture_and_failure_restore(self):
        helper=HeadingTests();route=helper.route()
        for fail in [False,True]:
            with self.subTest(fail=fail),tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
                out=Path(tmp);m.dump(out/'plan.json',dict(test=True));client,api,cv2=helper.fake(fail=fail)
                session=m.base.Session(client,api,np,cv2,route,helper.anchor(),out)
                with patch.object(m.base,'settle_render',side_effect=lambda c,t:c.simPause(True)),patch.object(m,'register') as reg:
                    try:
                        if fail:
                            with self.assertRaises(RuntimeError):m.capture_cases(session,out,self.config())
                            self.assertEqual(reg.call_args.args[1]['status'],'failed')
                        else:
                            result=m.capture_cases(session,out,self.config());self.assertEqual(result['total_frames'],18);self.assertEqual(reg.call_count,6)
                            for spec in result['cases']:
                                folder=out/spec['name'];self.assertTrue(m.load(folder/'completion.json')['complete'])
                                rows=[json.loads(s) for s in (folder/'frames.jsonl').read_text().splitlines()]
                                self.assertEqual(rows[2],m.load(folder/'frames/f000002/metadata.json'))
                                truth=m.load(folder/'heading_truth.json')['rows']
                                self.assertAlmostEqual(truth[1]['nominal_yaw_rate_deg_s'],spec['yaw_rate_deg_s'],places=8)
                    finally:self.assertTrue(session.restore())
                self.assertFalse(client.paused);self.assertEqual(client.v.position.z_val,0.)
    def test_plan_only_needs_no_airsim(self):
        with patch.dict(sys.modules,{'airsim':None}),redirect_stdout(io.StringIO()) as output:
            self.assertEqual(m.main(['--plan-only']),0)
        plan=json.loads(output.getvalue());self.assertEqual(plan['total_frames'],600)
        self.assertEqual(plan['end_heading_by_case']['translation_rotation_yp001'],-10.296)

if __name__=='__main__':unittest.main()
