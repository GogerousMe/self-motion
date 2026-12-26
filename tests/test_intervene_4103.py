import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import numpy as np
from prototypes.intervene_4103 import attribution,replace,labels,estimate,prepared,PROBES
from prototypes.mstd_compete_4102 import run_clip

class Intervene(unittest.TestCase):
    def test_mask(self):
        f = np.zeros((2,4,2))
        valid = np.ones((2,4),bool)
        valid[1,1] = False
        out = replace(f,f+1,valid,np.arange(4),PROBES['ur_y'])
        self.assertEqual(out.sum(),1)
        self.assertEqual(out[0,1,1],1)
        self.assertEqual(f.sum(),0)

    def test_interactions(self):
        # Two equally necessary corrections share credit.
        loss = ((np.arange(256)&9)!=9).astype(float)[:,None]
        values = attribution(loss,[1<<i for i in range(8)])
        np.testing.assert_allclose(values[:,0],[.5,0,0,.5,0,0,0,0])

    def test_against_full_pipeline(self):
        p = np.array([[x,y] for x in range(10,160,20) for y in (10,19,28,37)])
        k = dict(fx_px=92.,fy_px=92.,cx_px=79.5,cy_px=23.5)
        f = np.sin(np.arange(192).reshape(3,32,2))
        ideal = 2*f+.1
        q = np.ones((3,32))
        valid = f[:,:,0]>0
        rows = [(0,i) for i in range(3)]
        bits = 137
        obs = replace(f,ideal,valid,labels(p,k),bits)
        _,models = run_clip(obs,q,p,k,rows)
        for multi,name in [(False,'fixed'),(True,'select')]:
            parts = prepared(f,ideal,q,p,k,valid,multi=multi)
            np.testing.assert_allclose(estimate(parts,bits,rows,multi),models[name]['yaw'],atol=1e-9)
