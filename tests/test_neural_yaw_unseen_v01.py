"""New-scene geometry, paired controls and causal target interval checks."""
import importlib.util
from pathlib import Path
import unittest
P=Path(__file__).resolve().parents[1]/'tools/validate_neural_yaw_analytic_unseen_v01.py'
S=importlib.util.spec_from_file_location('unseen',P); M=importlib.util.module_from_spec(S); S.loader.exec_module(M)
np=M.np


class UnseenTests(unittest.TestCase):
    def test_manifest_controls_and_exact_loss_pairing(self):
        specs=M.specifications(); self.assertEqual(len(specs),20)
        for s in specs:
            self.assertLessEqual(max(abs(x) for x in s['rate_intervals']),2)
            np.testing.assert_allclose(np.diff(s['angles_deg'])/M.DT,s['rate_intervals'],atol=1e-12)
            if s['loss_frames']:
                other=next(t for t in specs if t['name']==s['name'].removesuffix('_loss'))
                self.assertEqual(s['seed'],other['seed']); self.assertEqual(s['angles_deg'],other['angles_deg'])
                self.assertEqual(s['tx'],other['tx'])
            if s['motion'] in ('static','translation'): self.assertEqual(max(abs(x) for x in s['rate_intervals']),0)

    def test_world_geometry_reprojects_to_original_rays(self):
        pixels=np.array([[0.,0.],[79.5,23.5],[159.,47.]])
        for layout in ('plane4p5','stripes4_10'):
            angle=.073; tx=.2; points=M.world_points(layout,np.rad2deg(angle),tx,pixels)
            x=points[:,0]-tx; z=points[:,2]
            xc=np.cos(angle)*x-np.sin(angle)*z; zc=np.sin(angle)*x+np.cos(angle)*z
            projected=np.stack([M.FX*xc/zc+79.5,M.FX*points[:,1]/zc+23.5],-1)
            np.testing.assert_allclose(projected,pixels,atol=1e-12)
            self.assertTrue(set(points[:,2]).issubset({4.5} if layout=='plane4p5' else {4.,10.}))


if __name__=='__main__': unittest.main()
