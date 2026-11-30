import sys,unittest,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from prototypes.time_aware_rotation_v02 import estimate_at,symmetric_rotation_pixels
from collect_airsim_time_acceptance import schedule
from time_interface_acceptance import longest_run,paired_case,validate_protocol
CFG=json.loads((ROOT/'configs/prototypes/time_aware_rotation_v02.json').read_text(encoding='utf-8-sig'))
class InterfaceTests(unittest.TestCase):
    def rows(self):return [dict(frame=i,valid=i>=4,yaw_rate_deg_s=.4+1.2*(i-2)*.104,method='essential',jackknife_span_deg=.04) for i in range(30)]
    def test_linear_window_midpoint(self):self.assertAlmostEqual(estimate_at(self.rows(),20,16,CFG)['yaw_rate_deg_s'],.4+1.2*16*.104,places=8)
    def test_causal_and_missing(self):
        rows=self.rows();a=estimate_at(rows,20,16,CFG);rows[20]['yaw_rate_deg_s']=999;self.assertEqual(a,estimate_at(rows,20,16,CFG))
        for i in range(15,20):rows[i]['valid']=False
        self.assertFalse(estimate_at(rows,20,16,CFG)['valid'])
    def test_steady_keeps_median(self):
        rows=self.rows()
        for r in rows:r['yaw_rate_deg_s']=.7
        a=estimate_at(rows,20,16,CFG);self.assertEqual(a['filter_mode'],'steady_median');self.assertAlmostEqual(a['yaw_rate_deg_s'],.7)
    def test_smoothstep_integral(self):
        spec=dict(profile='waveform',knots_frames=[0,10,20],rates_deg_s=[0,2,0],ramp_shape='smoothstep');r,a=schedule({},spec,10,104);self.assertAlmostEqual(r,2);self.assertAlmostEqual(a,1.04);self.assertAlmostEqual(schedule({},spec,20,104)[1],2.08)
    def test_projection_uses_both_target_half_intervals(self):
        import numpy as np
        from prototypes.rotation_constrained_mt_v02 import rotational_displacement
        k=dict(fx_px=45.,fy_px=45.,cx_px=39.5,cy_px=23.5);obs=dict(yaw_rate_deg_s=1.,estimated_rate_slope_deg_s2=2.)
        actual=symmetric_rotation_pixels(80,48,k,obs,104);expected=(rotational_displacement(80,48,k,1.104,104)-rotational_displacement(80,48,k,-.896,104))/2
        np.testing.assert_allclose(actual,expected,atol=1e-6)
    def test_spikes_cannot_hide_in_average(self):
        protocol=json.loads((ROOT/'configs/prototypes/time_interface_acceptance_v01.json').read_text(encoding='utf-8-sig'));rows=[dict(frame=i,candidate_alpha_x_deg=0.,alpha_x_deg=0.,bearing_valid=True) for i in range(100)];bad=[dict(r) for r in rows]
        for i in [40,41,42]:bad[i].update(candidate_alpha_x_deg=7.,alpha_x_deg=7.)
        truth=[dict(frame=i,expected_heading_deg=0.) for i in range(100)];result=paired_case(rows,bad,truth,dict(name='test',phase='translation',profile='constant'),protocol)
        self.assertLess(result['versions']['candidate']['whole']['current_candidate_mae_deg'],2);self.assertFalse(result['checks']['current_spikes']);self.assertFalse(result['passed']);self.assertEqual(longest_run([0,1,1,1,0,1]),3)
    def test_new_waveforms_and_complete_short_windows(self):
        config=json.loads((ROOT/'configs/airsim/airsimnh_road090_time_acceptance_v01.json').read_text(encoding='utf-8-sig'));validate_protocol(config,dict(frames=100,frame_ms=104));self.assertEqual(len(config['cases']),11)
        for c in config['cases']:
            if c['profile']=='waveform':
                self.assertNotEqual(c['knots_frames'],[0,20,30,50,60,80,90,99])
                for i in range(1,99):
                    before=schedule(config,c,i-.00001,104)[1];after=schedule(config,c,i+.00001,104)[1];rate=schedule(config,c,i,104)[0];self.assertAlmostEqual((after-before)/(.00002*.104),rate,places=5)
    def test_rejected_frames_cannot_fake_recovery(self):
        protocol=json.loads((ROOT/'configs/prototypes/time_interface_acceptance_v01.json').read_text(encoding='utf-8-sig'));rows=[dict(frame=i,candidate_alpha_x_deg=0.,alpha_x_deg=None,bearing_valid=False) for i in range(100)];truth=[dict(frame=i,expected_heading_deg=0.) for i in range(100)];case=dict(name='test',phase='translation_rotation',profile='waveform',acceptance_events=[dict(name='start',start_frame=24,end_frame=37)]);r=paired_case(rows,rows,truth,case,protocol);self.assertFalse(r['checks']['coverage']);self.assertFalse(r['checks']['current_recovery']);self.assertIsNone(r['versions']['candidate']['recovery'][0]['delay_frames'])
if __name__=='__main__':unittest.main()
