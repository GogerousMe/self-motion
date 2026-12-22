import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from airsim_depth_common_v01 import np
from dual_planar_v01 import windows,join,solve,predict

class DualTests(unittest.TestCase):
    def test_rolling(self):
        t=np.arange(40)*26+3000
        for i in range(16,24):
            w=windows('seq',t,t[i])
            self.assertEqual(w['short'].indices,tuple(range(i-4,i+5)))
            self.assertEqual(w['long'].indices,tuple(range(i-16,i+17,4)))
            self.assertEqual(w['long'].ready_ms,t[i]+416)
        for invalid in ([0,26,26],[26,0]):
            with self.assertRaises(ValueError):
                windows('seq',invalid,26)

    def test_missing(self):
        w=windows('a',np.arange(32)*26,416)
        self.assertNotIn(-1,w['short'].indices)
        self.assertIn(-1,w['long'].indices)
        z={('a',390,'a'):np.ones(32),('b',416,'a'):np.ones(32)}
        self.assertEqual(solve(w['short'],{},z,'a',{})['reason'],'missing_depth')
        z['a',416,'a']=np.full(32,np.nan)
        self.assertEqual(solve(w['short'],{},z,'a',{})['reason'],'invalid_depth')

    def test_zero_and_dropout(self):
        t=np.arange(33)*26
        gray=np.zeros((33,48,160),np.uint8)
        k=dict(fx_px=92,fy_px=92,cx_px=79.5,cy_px=23.5)
        _,b,j=predict('x',gray,t,416,{('x',416,'airsim'):np.ones((48,160))},k,['airsim'])
        self.assertFalse(j['airsim']['valid'])
        self.assertEqual(j['airsim']['vz_reason'],'no_support')
        a=b['short']['airsim']
        c=b['long']['airsim']
        a.update(valid=True,vz_m_s=3.,reason='ok')
        result=join(a,c)
        self.assertTrue(result['vz_valid'])
        self.assertIsNone(result['vz_m_s'])
        with self.assertRaises(ValueError):
            join(a,dict(c,sequence='else'))
        with self.assertRaises(ValueError):
            join(a,dict(c,center_ms=442))
        with self.assertRaises(ValueError):
            join(c,a)
        c.update(valid=True,omega_deg_s=-1.,reason='ok')
        result=join(a,c)
        self.assertEqual((result['vz_m_s'],result['omega_deg_s'],result['ready_ms']),(3.,-1.,832))
