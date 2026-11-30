"""Road survey transforms and full fake-API recovery; no live simulator."""
import importlib.util
import copy
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
spec=importlib.util.spec_from_file_location('survey',ROOT/'tools/survey_airsim_road.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)


class SurveyTests(unittest.TestCase):
    def test_mount_pose_with_rotated_carrier(self):
        q=[0,0,math.sin(.4),math.cos(.4)]
        vehicle=dict(position_ned_m=[2,3,4],orientation_xyzw=q)
        local=np.array([.2,.3,.4])
        camera=dict(position_ned_m=(np.array(vehicle['position_ned_m'])+s.rotation(q)@local).tolist(),orientation_xyzw=q)
        result=s.relative_pose(vehicle,camera)
        np.testing.assert_allclose(result['position_ned_m'],local)
        np.testing.assert_allclose(result['orientation_xyzw'],[0,0,0,1],atol=1e-12)

    def test_surface_range_and_inconsistent_patch(self):
        z=np.full((192,640),.3)
        self.assertAlmostEqual(s.surface_depth(z)['center_planar_depth_m'],.3)
        z[94:98,318:322]=65504
        with self.assertRaises(RuntimeError):s.surface_depth(z)
        z[94:98,318:322]=.3;z[95,319]=1.
        with self.assertRaises(RuntimeError):s.surface_depth(z)

    def test_height_comparison_layout_and_failure_state(self):
        import cv2
        import json
        heights=[1.6,1.8,2.,2.2,2.5]
        baseline=dict(position_ned_m=[0.,0.,0.],orientation_xyzw=[0.,0.,0.,1.])
        for fail in [False,True]:
            called=[]
            def fake_run(args,folder,*modules):
                called.append(args.height_m)
                s.dump(folder/'restore.json',dict(ok=True))
                if fail and len(called)==2:raise RuntimeError('simulated height failure')
                s.dump(folder/'original_state.json',dict(camera=baseline,vehicle=baseline))
                for angle in [0,90,180,270]:
                    view=folder/('direction_{:03d}'.format(angle));view.mkdir()
                    cv2.imwrite(str(view/'scene.png'),np.full((192,640,3),int(args.height_m*50),dtype='u1'))
                return dict(requested_height_m=args.height_m,
                            verified_height_at_start=dict(center_planar_depth_m=args.height_m),
                            surface_world_z_ned_m=.2,projection_check=dict(raw_scene_matrix=np.eye(4).tolist()))
            with self.subTest(fail=fail),tempfile.TemporaryDirectory() as directory:
                out=Path(directory)
                with patch.object(s,'run_survey',side_effect=fake_run):
                    if fail:
                        with self.assertRaises(RuntimeError):s.collect_heights(NS(),out,heights,None,np,cv2)
                        self.assertEqual(len(called),2)
                    else:
                        result=s.collect_heights(NS(),out,heights,None,np,cv2)
                        self.assertEqual(result['requested_heights_m'],heights)
                        self.assertEqual(len(result['results']),5)
                        grid=cv2.imread(str(out/'height_comparison.png'))
                        forward=cv2.imread(str(out/'height_forward_comparison.png'))
                        self.assertEqual(grid.shape,(720,1280,3))
                        self.assertEqual(forward.shape,(1160,640,3))
                        self.assertEqual(int(grid[48,0,0]),80)
                        self.assertEqual(int(grid[4*144+48,0,0]),125)
                restore=json.loads((out/'restore.json').read_text())
                self.assertEqual(restore['ok'],not fail)
                self.assertTrue(restore['last_scene_restore_ok'])

    def test_duplicate_heights_rejected_before_connection(self):
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:
            s.main(['--heights-m','1.6','1.6'])
        self.assertEqual(error.exception.code,2)

    def test_full_survey_and_recovery(self):
        import cv2
        import json
        def vec(x=0,y=0,z=0):return NS(x_val=float(x),y_val=float(y),z_val=float(z))
        def quat(x=0,y=0,z=0,w=1):return NS(x_val=float(x),y_val=float(y),z_val=float(z),w_val=float(w))
        def yawpitch(p,r,y):
            q=s.qmul([0,0,math.sin(y/2),math.cos(y/2)],[0,math.sin(p/2),0,math.cos(p/2)])
            return quat(*q)
        class Client:
            def __init__(self,fail):
                self.v=NS(position=vec(),orientation=quat())
                self.c=copy.deepcopy(self.v);self.paused=False;self.fail=fail
            def ping(self):return True
            def simGetVehiclePose(self,_):return copy.deepcopy(self.v)
            def simIsPause(self):return self.paused
            def simPause(self,value):self.paused=value
            def simSetVehiclePose(self,value,*a):self.v=copy.deepcopy(value)
            def simSetCameraPose(self,_,value):self.c=copy.deepcopy(value)
            def simGetCameraInfo(self,_):
                world=NS(position=vec(self.v.position.x_val+self.c.position.x_val,
                                     self.v.position.y_val+self.c.position.y_val,
                                     self.v.position.z_val+self.c.position.z_val),orientation=self.c.orientation)
                return NS(pose=world,fov=89.9,proj_mat=NS(matrix=[[0,1.15,0,0],[0,0,-3.833333,0],[0,0,0,10],[-1,0,0,0]]))
            def simGetImages(self,_):
                if self.fail:raise RuntimeError('simulated image failure')
                camera=self.simGetCameraInfo('0').pose
                q=camera.orientation
                axis=s.rotation([q.x_val,q.y_val,q.z_val,q.w_val])[:,0]
                depth=.3-camera.position.z_val if axis[2]>.99 else 5.
                image=np.full((192,640,3),100,dtype='u1')
                ok,png=cv2.imencode('.png',image);assert ok
                def response():return NS(message='',width=640,height=192,camera_position=camera.position,
                                         camera_orientation=camera.orientation,time_stamp=1234)
                scene,d=response(),response();scene.image_data_uint8=png.tobytes()
                d.image_data_float=np.full(192*640,depth,dtype='f4').tolist()
                return [scene,d]
        for fail in [False,True]:
            with self.subTest(fail=fail):
                client=Client(fail)
                api=NS(VehicleClient=lambda **kw:client,Vector3r=vec,Quaternionr=quat,
                       Pose=lambda p,q:NS(position=p,orientation=q),to_quaternion=yawpitch,
                       ImageRequest=lambda *a:a,ImageType=NS(Scene=0,DepthPlanar=1))
                with tempfile.TemporaryDirectory() as folder:
                    with patch.object(s,'settle_render',side_effect=lambda c,t:c.simPause(True)):
                        if fail:
                            with self.assertRaises(RuntimeError):
                                s.run_survey(NS(ip='127.0.0.1',height_m=1.6),Path(folder),api,np,cv2)
                        else:
                            result=s.run_survey(NS(ip='127.0.0.1',height_m=1.6),Path(folder),api,np,cv2)
                            self.assertEqual(len(result['views']),7)
                            self.assertEqual(len(result['candidate_views']),4)
                            self.assertAlmostEqual(result['vertical_shift_ned_m'],-1.3,places=5)
                            self.assertAlmostEqual(result['verified_height_at_start']['center_planar_depth_m'],1.6,places=5)
                            self.assertIsNotNone(cv2.imread(str(Path(folder)/'contact_sheet.png')))
                    self.assertTrue(json.loads((Path(folder)/'restore.json').read_text())['ok'])
                self.assertFalse(client.paused)
                self.assertEqual(client.v.position.z_val,0.)


if __name__=='__main__':unittest.main()
