"""Controlled road geometry, complete fake collection and restore regression."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
spec=importlib.util.spec_from_file_location('heading_collect',ROOT/'tools/collect_airsim_heading.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class HeadingTests(unittest.TestCase):
    def test_same_road_path_different_fixed_gaze(self):
        for heading in [-15,-7,0,7,15]:
            a=m.camera_target([1,2,-1.4],180,0,heading)
            b=m.camera_target([1,2,-1.4],180,.312,heading)
            np.testing.assert_allclose(b['position_ned_m'],[.688,2,-1.4],atol=1e-12)
            self.assertEqual(a['orientation_xyzw'],b['orientation_xyzw'])
            rows=[dict(scene_pose=a),dict(scene_pose=b)]
            truth=m.angular_truth(rows,104,False)
            self.assertAlmostEqual(truth[0]['alpha_x_deg'],heading,places=10)
            self.assertAlmostEqual(truth[0]['nominal_speed_mps'],3.)
            down=m.camera_target([1,2,-1.4],180,0,heading,True)
            np.testing.assert_allclose(m.rotation(down['orientation_xyzw'])[:,0],[0,0,1],atol=1e-12)
        static=m.angular_truth([dict(scene_pose=a),dict(scene_pose=a)],104,True)
        self.assertIsNone(static[0]['alpha_x_deg'])

    def fake(self,slope=0,fail=False):
        import cv2
        def vec(x=0,y=0,z=0):return NS(x_val=float(x),y_val=float(y),z_val=float(z))
        def quat(x=0,y=0,z=0,w=1):return NS(x_val=float(x),y_val=float(y),z_val=float(z),w_val=float(w))
        class Client:
            def __init__(self):
                self.v=NS(position=vec(),orientation=quat());self.c=copy.deepcopy(self.v);self.paused=False
            def simGetVehiclePose(self,_):return copy.deepcopy(self.v)
            def simIsPause(self):return self.paused
            def simPause(self,value):self.paused=value
            def simSetVehiclePose(self,value,*a):self.v=copy.deepcopy(value)
            def simSetCameraPose(self,_,value):self.c=copy.deepcopy(value)
            def simGetCameraInfo(self,_):
                v=m.pose(self.v.position,self.v.orientation);c=m.pose(self.c.position,self.c.orientation)
                position=np.array(v['position_ned_m'])+m.rotation(v['orientation_xyzw'])@c['position_ned_m']
                q=m.qmul(v['orientation_xyzw'],c['orientation_xyzw'])
                return NS(pose=NS(position=vec(*position),orientation=quat(*q)))
            def simGetImages(self,_):
                if fail:raise RuntimeError('simulated image error')
                camera=self.simGetCameraInfo('0').pose;q=camera.orientation
                forward=m.rotation([q.x_val,q.y_val,q.z_val,q.w_val])[:,0]
                depth=.2+slope*abs(camera.position.x_val)-camera.position.z_val if forward[2]>.99 else 5.
                _,png=cv2.imencode('.png',np.full((192,640,3),128,dtype='u1'))
                def response():return NS(message='',width=640,height=192,camera_position=camera.position,
                                         camera_orientation=camera.orientation,time_stamp=123456)
                scene,d=response(),response();scene.image_data_uint8=png.tobytes()
                d.image_data_float=np.full(192*640,depth,dtype='f4').tolist()
                return [scene,d]
        api=NS(Vector3r=vec,Quaternionr=quat,Pose=lambda p,q:NS(position=p,orientation=q),
               ImageRequest=lambda *a:a,ImageType=NS(Scene=0,DepthPlanar=1))
        return Client(),api,cv2

    def route(self):
        return dict(road_yaw_deg=180,height_m=1.6,frames=3,frame_ms=104,speed_mps=3.,
                    probe_samples=3,surface_height_tolerance_m=.1,settle_s=.001,
                    heading_degrees=[-7,0,7],static_control_heading_degrees=[0],warmup_frames=1)

    def anchor(self):
        p=dict(position_ned_m=[0,0,-1.4],orientation_xyzw=[0,0,0,1])
        return dict(camera_pose=copy.deepcopy(p),vehicle_pose=copy.deepcopy(p),
                    camera_relative_pose=dict(position_ned_m=[0,0,0],orientation_xyzw=[0,0,0,1]))

    def test_probe_flatness_and_restore(self):
        for slope in [0,.5]:
            with self.subTest(slope=slope),tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
                out=Path(tmp);client,api,cv2=self.fake(slope=slope)
                session=m.Session(client,api,np,cv2,self.route(),self.anchor(),out)
                with patch.object(m,'settle_render',side_effect=lambda c,t:c.simPause(True)):
                    try:result=m.probe(session,out)
                    finally:self.assertTrue(session.restore())
                self.assertEqual(result['geometric_flatness_passed'],slope==0)
                self.assertIsNotNone(cv2.imread(str(out/'route_contact_sheet.png')))
                self.assertEqual(client.v.position.z_val,0.)
                self.assertFalse(client.paused)

    def test_complete_clips_and_failed_capture_restore(self):
        for fail in [False,True]:
            with self.subTest(fail=fail),tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
                out=Path(tmp);m.dump(out/'plan.json',dict(test=True))
                client,api,cv2=self.fake(fail=fail)
                session=m.Session(client,api,np,cv2,self.route(),self.anchor(),out)
                with patch.object(m,'settle_render',side_effect=lambda c,t:c.simPause(True)),patch.object(m,'register') as register:
                    try:
                        if fail:
                            with self.assertRaises(RuntimeError):m.capture_clips(session,out)
                            self.assertEqual(register.call_args.args[1]['status'],'failed')
                        else:
                            result=m.capture_clips(session,out)
                            self.assertEqual(result['total_frames'],12)
                            self.assertEqual(register.call_count,4)
                            for case in result['cases']:
                                folder=out/case['name']
                                self.assertTrue(m.load(folder/'completion.json')['complete'])
                                rows=[json.loads(x) for x in (folder/'frames.jsonl').read_text().splitlines()]
                                self.assertEqual(len(rows),3)
                                z=np.load(folder/rows[0]['depth_path'],allow_pickle=False)
                                self.assertEqual(z.shape,(192,640))
                                self.assertEqual(rows[0]['expected_camera_pose']['orientation_xyzw'],rows[-1]['expected_camera_pose']['orientation_xyzw'])
                    finally:self.assertTrue(session.restore())
                self.assertEqual(client.v.position.z_val,0.)
                self.assertFalse(client.paused)


if __name__=='__main__':unittest.main()
