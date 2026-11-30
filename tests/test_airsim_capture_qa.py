"""Geometry and exception recovery tests; no live simulator required."""
import copy
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('airsim_capture_qa', ROOT/'tools/validate_airsim_capture.py')
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.pose = dict(position_ned_m=[0., 0., 0.], orientation_xyzw=[0., 0., 0., 1.])
        self.k = dict(fx_px=40., fy_px=40., cx_px=39.5, cy_px=39.5)

    def test_static_and_invalid_depth(self):
        z = np.full((80, 80), 5.)
        z[0, 0] = np.nan; z[0, 1] = 10000.
        flow, mask, _, _ = qa.reproject(z, self.pose, self.pose, self.k, z, .2, 50.)
        self.assertFalse(mask[0, 0]); self.assertFalse(mask[0, 1])
        np.testing.assert_allclose(flow[mask], 0, atol=1e-6)
        self.assertGreater(int(mask.sum()), 6000)

    def test_right_translation_and_occlusion(self):
        # FRD camera at identity: world Y is optical right. Scene flow must go left.
        end = copy.deepcopy(self.pose); end['position_ned_m'][1] = .1
        z = np.full((80, 80), 5.)
        flow, mask, _, _ = qa.reproject(z, self.pose, end, self.k, z, .2, 50.)
        np.testing.assert_allclose(flow[mask, 0], -.8, atol=1e-6)
        np.testing.assert_allclose(flow[mask, 1], 0, atol=1e-6)
        _, hidden, _, _ = qa.reproject(z, self.pose, end, self.k, z/2, .2, 50.)
        self.assertEqual(int(hidden.sum()), 0)

    def test_forward_expansion_with_rotated_camera(self):
        a = copy.deepcopy(self.pose)
        a['orientation_xyzw'] = [0., 0., np.sin(np.pi/4), np.cos(np.pi/4)]
        b = copy.deepcopy(a); b['position_ned_m'] = [0., .1, 0.]
        z = np.full((80, 80), 5.)
        flow, mask, _, _ = qa.reproject(z, a, b, self.k, z-.1, .2, 50.)
        self.assertTrue(mask[40, 50]); self.assertGreater(flow[40, 50, 0], 0)
        self.assertLess(flow[40, 30, 0], 0)

    def test_rotation_normalization(self):
        np.testing.assert_allclose(qa.rotation([0, 0, 0, 2]), np.eye(3))
        with self.assertRaises(ValueError):
            qa.rotation([0, 0, 0, 0])

    def test_complete_mock_capture_saves_loadable_frames(self):
        import cv2
        import json
        original = NS(position=NS(x_val=0.,y_val=0.,z_val=0.),
                      orientation=NS(x_val=0.,y_val=0.,z_val=0.,w_val=1.))
        image = np.full((80,80,3),128,dtype='u1')
        ok, png = cv2.imencode('.png',image)
        self.assertTrue(ok)
        class Client:
            paused = True
            current = copy.deepcopy(original)
            stamp = 0
            def ping(self): return True
            def getClientVersion(self): return 1
            def getServerVersion(self): return 1
            def getMinRequiredClientVersion(self): return 1
            def getMinRequiredServerVersion(self): return 1
            def simGetVehiclePose(self, vehicle): return copy.deepcopy(self.current)
            def simIsPause(self): return self.paused
            def simPause(self, value): self.paused = value
            def simGetCameraInfo(self, *a, **kw):
                return NS(pose=original,fov=89.9,proj_mat=NS(matrix=np.eye(4).tolist()))
            def simSetVehiclePose(self, value, *a, **kw): self.current=copy.deepcopy(value)
            def simContinueForFrames(self, count):
                raise AssertionError('Unsupported in ComputerVision; must not be called')
            def simContinueForTime(self, seconds):
                raise AssertionError('Unsupported in ComputerVision; must not be called')
            def simGetImages(self, *a, **kw):
                self.stamp += 1000
                def response():
                    return NS(message='',width=80,height=80,camera_position=self.current.position,
                              camera_orientation=self.current.orientation,time_stamp=self.stamp)
                scene,depth=response(),response()
                scene.image_data_uint8=png.tobytes();depth.image_data_float=np.full(6400,5.).tolist()
                return [scene,depth]
        client=Client()
        fake=NS(VehicleClient=lambda **kw:client,
                Vector3r=lambda x,y,z:NS(x_val=float(x),y_val=float(y),z_val=float(z)),
                ImageRequest=lambda *a:a,ImageType=NS(Scene=0,DepthPlanar=1))
        args=NS(ip='127.0.0.1',port=41451,vehicle='',camera='0',heading_deg=7.,steps=5,
                step_m=.02,width=80,height=80,frame_ms=50.,near_m=.2,far_m=50.,settle_s=.001)
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            result=qa.collect(args,{},self.k,out,fake,np,cv2)
            rows=[json.loads(v) for v in (out/'frames.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),9)
            self.assertEqual(len(result['moving_pairs']),5)
            self.assertAlmostEqual(result['moving_pairs'][0]['actual_heading_camera_deg'],7.)
            self.assertEqual(len(list((out/'frames').glob('*/scene.png'))),9)
            for path in (out/'frames').glob('*/depth_planar_m.npy'):
                self.assertEqual(np.load(path,allow_pickle=False).shape,(80,80))
            self.assertIsNotNone(cv2.imread(str(out/'contact_sheet.png')))
            self.assertTrue(json.loads((out/'restore.json').read_text())['pose_ok'])
        self.assertTrue(client.paused)

    def test_capture_failure_and_interrupt_restore_pose_and_pause(self):
        for error in [RuntimeError('capture failure'), KeyboardInterrupt()]:
            with self.subTest(error=type(error).__name__):
                p = NS(x_val=0., y_val=0., z_val=0.)
                q = NS(x_val=0., y_val=0., z_val=0., w_val=1.)
                original = NS(position=p, orientation=q)
                class Client:
                    paused = False
                    current = copy.deepcopy(original)
                    calls = 0
                    def ping(self): return True
                    def getClientVersion(self): return 1
                    def getServerVersion(self): return 1
                    def getMinRequiredClientVersion(self): return 1
                    def getMinRequiredServerVersion(self): return 1
                    def simGetVehiclePose(self, vehicle): return copy.deepcopy(self.current)
                    def simIsPause(self): return self.paused
                    def simGetCameraInfo(self, *a, **kw):
                        return NS(pose=original, fov=90., proj_mat=NS(matrix=np.eye(4).tolist()))
                    def simPause(self, value): self.paused = value
                    def simSetVehiclePose(self, value, *a, **kw):
                        self.current = copy.deepcopy(value); self.calls += 1
                    def simContinueForFrames(self, count):
                        raise AssertionError('Unsupported in ComputerVision; must not be called')
                    def simGetImages(self, *a, **kw): raise error
                client = Client()
                fake = NS(VehicleClient=lambda **kw:client,
                          Vector3r=lambda x,y,z:NS(x_val=x,y_val=y,z_val=z),
                          ImageRequest=lambda *a:a, ImageType=NS(Scene=0,DepthPlanar=1))
                args = NS(ip='127.0.0.1',port=41451,vehicle='',camera='0',heading_deg=7.,steps=5,
                          step_m=.02,width=80,height=80,frame_ms=50.,settle_s=.001)
                with tempfile.TemporaryDirectory() as folder:
                    with self.assertRaises(type(error)):
                        qa.collect(args, {}, self.k, Path(folder), fake, np, None)
                    self.assertTrue((Path(folder)/'restore.json').is_file())
                self.assertFalse(client.paused)
                self.assertGreaterEqual(client.calls, 2)
                self.assertEqual(client.current.position.x_val, 0.)

    def test_render_wait_is_independent_and_repauses_on_interrupt(self):
        for error in [None, KeyboardInterrupt()]:
            with self.subTest(interrupt=error is not None):
                calls=[]
                client=NS(simPause=lambda state:calls.append(state),simIsPause=lambda:True)
                with patch.object(qa.time,'sleep',side_effect=error) as sleep:
                    if error is None:
                        qa.settle_render(client,.15)
                    else:
                        with self.assertRaises(KeyboardInterrupt):
                            qa.settle_render(client,.15)
                    sleep.assert_called_once_with(.15)
                self.assertEqual(calls,[False,True])


if __name__ == '__main__':
    unittest.main()
