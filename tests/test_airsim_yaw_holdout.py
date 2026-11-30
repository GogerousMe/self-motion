import io,json,sys,tempfile,copy,unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'tests')]
import collect_airsim_yaw_holdout as m
from test_airsim_heading_collection import HeadingTests

class YawHoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.cfg=m.load(ROOT/'configs/airsim/airsimnh_road090_yaw_holdout_v01.json');cls.route=m.load(ROOT/'configs/airsim/airsimnh_road090_s30kmh_heading_v01.json')
    def test_variable_rate_integral_and_view_bounds(self):
        for case in self.cfg['cases']:
            values=[m.target(self.cfg,case,i,self.route) for i in range(100)]
            self.assertLessEqual(max(abs(v[2]) for v in values),15)
            if case['profile']=='reversal':
                self.assertAlmostEqual(values[-1][2],case['initial_heading_deg'],places=8)
                self.assertLess(min(v[3] for v in values),0);self.assertGreater(max(v[3] for v in values),0)
                self.assertAlmostEqual(abs(m.interval_rate(self.cfg,case,20,self.route)),.1,places=8)
            if case['speed_mode']=='road':self.assertAlmostEqual(values[-1][1],85.8)
            else:self.assertTrue(all(v[1]==0 for v in values))
    def test_fake_variable_capture_and_error_restore(self):
        helper=HeadingTests();route=helper.route();route['frames']=8;config=copy.deepcopy(self.cfg);config['reversal_knots_frames']=[0,1,2,3,4,5,6,7];config['cases']=[copy.deepcopy(self.cfg['cases'][3]),copy.deepcopy(self.cfg['cases'][7])]
        for fail in [False,True]:
            with self.subTest(fail=fail),tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
                out=Path(tmp);m.dump(out/'plan.json',dict(test=True));client,api,cv2=helper.fake(fail=fail);session=m.previous.base.Session(client,api,np,cv2,route,helper.anchor(),out)
                with patch.object(m.previous.base,'settle_render',side_effect=lambda c,t:c.simPause(True)),patch.object(m.previous,'register') as register:
                    try:
                        if fail:
                            with self.assertRaises(RuntimeError):m.capture_cases(session,out,config)
                            self.assertEqual(register.call_args.args[1]['status'],'failed')
                        else:
                            result=m.capture_cases(session,out,config);self.assertEqual(result['total_frames'],16)
                            for case in result['cases']:
                                truth=m.load(out/case['name']/'heading_truth.json')['rows'];self.assertTrue(any(t['nominal_yaw_rate_deg_s']>0 for t in truth));self.assertTrue(any(t['nominal_yaw_rate_deg_s']<0 for t in truth))
                                if case['speed_mode']=='zero':self.assertTrue(all(t['alpha_x_deg'] is None for t in truth))
                    finally:self.assertTrue(session.restore())
    def test_actual_plan_without_airsim(self):
        with patch.dict(sys.modules,{'airsim':None}),redirect_stdout(io.StringIO()) as text:
            self.assertEqual(m.main(['--plan-only']),0)
        plan=json.loads(text.getvalue());self.assertEqual(plan['total_frames'],900);self.assertEqual(len(plan['condition_ranges']),9)

if __name__=='__main__':unittest.main()
