import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_depth_bridge_v01 import select,bins,sample,np


class BridgeTests(unittest.TestCase):
    def test_frames(self):
        seq = np.broadcast_to(np.arange(32,dtype='u1')[:,None,None],(32,48,160))
        for p in range(24,32):
            a = select(seq,p,'pi3mos')
            b = select(seq,p,'droid_metric')
            np.testing.assert_array_equal(a[:,0,0,0],np.arange(p-8,p-3))
            np.testing.assert_array_equal(a[-1:],b)
            self.assertEqual(a.shape,(5,48,160,3))
        with self.assertRaises(ValueError):
            select(seq,23,'pi3mos')

    def test_binary(self):
        x = np.array([[4.,10.,4.1,9.9],[1.,1.,1.,1.]])
        np.testing.assert_array_equal(bins(x),[[True,False,True,False],[True]*4])
        np.testing.assert_array_equal(bins(x),bins(x*5))

    def test_map_indices(self):
        maps = np.broadcast_to(np.arange(48*160).reshape(48,160),(864,48,160))
        xy = np.array([[12,10],[147,37]])
        np.testing.assert_array_equal(sample(maps,xy)[0],[1612,6067])
        with self.assertRaises(ValueError):
            sample(maps[:-1],xy)
