"""Probe a surveyed road, then collect fixed-viewpoint translation heading clips.

No model inference or DAT export. Raw PNG/depth/poses are saved; MP4 export is
automatic after acquisition. All movement and camera orientation are restored.
"""
import argparse
import copy
import csv
from datetime import datetime, timedelta, timezone
import json
import math
import re
from pathlib import Path
import subprocess
import sys
import time

from validate_airsim_capture import ROOT, dump, sha, rotation, pose, pose_errors, settle_render, register
from survey_airsim_road import qmul, relative_pose, surface_depth


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))

def route_id(route):
    value=route.get('route_id','airsimnh_road180')
    if not isinstance(value,str) or not re.fullmatch(r'[a-z0-9_]+',value):
        raise ValueError('route_id must be lowercase ASCII letters/digits/underscores')
    return value


def camera_target(start, road_yaw_deg, distance_m, heading_deg, down=False):
    """FRD camera orientation in world NED; translation follows the road."""
    import numpy as np
    yaw=math.radians(road_yaw_deg)
    p=np.array(start,dtype=float)+distance_m*np.array([math.cos(yaw),math.sin(yaw),0.])
    a=yaw if down else yaw-math.radians(heading_deg)
    q=np.array([0.,0.,math.sin(a/2),math.cos(a/2)])
    if down:q=qmul(q,[0.,-math.sin(math.pi/4),0.,math.cos(math.pi/4)])
    return dict(position_ned_m=p.tolist(),orientation_xyzw=q.tolist())


def angular_truth(rows, frame_ms, static):
    """Adjacent sampled pose truth; sequence cadence is assigned, not RPC time."""
    import numpy as np
    result=[]
    dt=frame_ms/1000
    for i,row in enumerate(rows):
        lo,hi=(i,i+1) if i+1<len(rows) else (i-1,i)
        a,b=rows[lo]['scene_pose'],rows[hi]['scene_pose']
        d=rotation(row['scene_pose']['orientation_xyzw']).T@(np.array(b['position_ned_m'])-a['position_ned_m'])
        length=float(np.linalg.norm(d))
        result.append(dict(frame=i,source_lo=lo,source_hi=hi,
                           alpha_x_deg=math.degrees(math.atan2(d[1],d[0])) if not static and length>1e-8 else None,
                           alpha_y_deg=math.degrees(math.atan2(d[2],math.hypot(d[0],d[1]))) if not static and length>1e-8 else None,
                           displacement_m=length,nominal_speed_mps=length/dt,
                           rotation_step_deg=pose_errors(a,b)['rotation_deg']))
    return result


class Session:
    def __init__(self,client,api,np,cv2,route,anchor,out):
        self.client,self.api,self.np,self.cv2=client,api,np,cv2
        self.route,self.anchor,self.out=route,anchor,out
        self.original=copy.deepcopy(client.simGetVehiclePose(''))
        self.vp=pose(self.original.position,self.original.orientation)
        info=client.simGetCameraInfo('0');self.cp=pose(info.pose.position,info.pose.orientation)
        self.rel=relative_pose(self.vp,self.cp);self.paused=client.simIsPause()
        self.mount=anchor['camera_relative_pose']['position_ned_m']
        self.carrier=anchor['vehicle_pose']
        dump(out/'original_state.json',dict(vehicle=self.vp,camera=self.cp,camera_relative=self.rel,paused=self.paused))
        if hasattr(info,'proj_mat'):
            dump(out/'camera_info.json',dict(scene_projection_matrix=info.proj_mat.matrix,
                 returned_main_camera_fov_deg=float(info.fov),
                 note='Capture projection and main camera FOV are distinct; retain for later intrinsics/GT validation'))

    def api_pose(self,p):
        return self.api.Pose(self.api.Vector3r(*p['position_ned_m']),self.api.Quaternionr(*p['orientation_xyzw']))

    def place(self,distance,heading,down=False):
        target=camera_target(self.anchor['camera_pose']['position_ned_m'],self.route['road_yaw_deg'],distance,heading,down)
        carrier=copy.deepcopy(self.carrier)
        carrier['position_ned_m']=(self.np.array(target['position_ned_m'])-rotation(carrier['orientation_xyzw'])@self.mount).tolist()
        relative=relative_pose(carrier,target)
        self.client.simSetVehiclePose(self.api_pose(carrier),True)
        self.client.simSetCameraPose('0',self.api_pose(relative))
        self.expected=target

    def capture(self,folder,index,phase,distance,heading,sequence_time_s):
        np,cv2=self.np,self.cv2
        settle_render(self.client,self.route['settle_s'])
        requests=[self.api.ImageRequest('0',self.api.ImageType.Scene,False,True),
                  self.api.ImageRequest('0',self.api.ImageType.DepthPlanar,True,False)]
        for _ in range(2):self.client.simGetImages(requests)
        responses=self.client.simGetImages(requests)
        if len(responses)!=2:raise RuntimeError('Expected two image responses')
        scene,depth=responses
        for r in responses:
            if r.message or (r.width,r.height)!=(640,192):raise RuntimeError('Image response error/size mismatch: '+r.message)
        image=cv2.imdecode(np.frombuffer(scene.image_data_uint8,dtype='u1'),cv2.IMREAD_COLOR)
        if image is None or image.shape!=(192,640,3):raise RuntimeError('Invalid Scene PNG')
        z=np.asarray(depth.image_data_float,dtype='f4').reshape(192,640)
        sp=pose(scene.camera_position,scene.camera_orientation);dp=pose(depth.camera_position,depth.camera_orientation)
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'scene.png').write_bytes(bytes(scene.image_data_uint8));np.save(folder/'depth_planar_m.npy',z,allow_pickle=False)
        row=dict(index=index,phase=phase,offset_m=distance,heading_deg=None if phase=='static' else heading,
                 sequence_time_s=sequence_time_s,scene_pose=sp,depth_pose=dp,expected_camera_pose=self.expected,
                 scene_timestamp_raw=int(scene.time_stamp),depth_timestamp_raw=int(depth.time_stamp),
                 scene_path='frames/f{:06d}/scene.png'.format(index),depth_path='frames/f{:06d}/depth_planar_m.npy'.format(index),
                 scene_target_error=pose_errors(sp,self.expected),depth_target_error=pose_errors(dp,self.expected))
        dump(folder/'metadata.json',row)
        for key in ['scene_target_error','depth_target_error']:
            if row[key]['position_m']>.001 or row[key]['rotation_deg']>.05:
                raise RuntimeError('Returned pose differs from fixed-orientation target; evidence retained')
        return row,image,z

    def restore(self):
        result={}
        try:self.client.simSetCameraPose('0',self.api_pose(self.rel))
        except Exception as e:result['camera_command_error']=str(e)
        try:
            self.client.simSetVehiclePose(self.original,True);settle_render(self.client,.2)
            info=self.client.simGetCameraInfo('0');v=self.client.simGetVehiclePose('')
            result['camera_error']=pose_errors(pose(info.pose.position,info.pose.orientation),self.cp)
            result['vehicle_error']=pose_errors(pose(v.position,v.orientation),self.vp)
        except Exception as e:result['pose_error']=str(e)
        try:self.client.simPause(self.paused);result['pause_ok']=self.client.simIsPause()==self.paused
        except Exception as e:result['pause_error']=str(e)
        result['ok']=not any(k.endswith('error') and isinstance(v,str) for k,v in result.items()) and result.get('pause_ok',False) and all(
            result.get(key,{}).get('position_m',float('inf'))<=.001 and result.get(key,{}).get('rotation_deg',float('inf'))<=.05
            for key in ['camera_error','vehicle_error'])
        dump(self.out/'restore.json',result)
        return result['ok']


def checksums(folder):
    dump(folder/'checksums.json',{p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*') if p.is_file() and p.name not in ['artifact.json','checksums.json']})


def probe(session,out):
    np,cv2=session.np,session.cv2;r=session.route
    length=(r['frames']-1)*r['speed_mps']*r['frame_ms']/1000
    tiles=[];samples=[]
    for i,distance in enumerate(np.linspace(0,length,r['probe_samples'])):
        session.place(float(distance),0,down=True)
        down,_,z=session.capture(out/'samples'/('p{:03d}'.format(i))/'down',i,'probe_down',float(distance),0,None)
        surface=surface_depth(z)
        session.place(float(distance),0)
        row,image,_=session.capture(out/'samples'/('p{:03d}'.format(i))/'forward',i,'probe_forward',float(distance),0,None)
        height=surface['center_planar_depth_m']
        samples.append(dict(distance_m=float(distance),measured_surface_distance_m=height,
                            surface_world_z_ned_m=down['depth_pose']['position_ned_m'][2]+height,
                            height_error_m=height-r['height_m'],camera_pose=row['scene_pose']))
        tile=np.zeros((232,640,3),dtype='u1');tile[40:]=image
        cv2.putText(tile,'Road {:g} deg | d={:.2f}m | height={:.3f}m'.format(r['road_yaw_deg'],distance,height),
                    (8,26),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),1,cv2.LINE_AA)
        tiles.append(tile)
        dump(out/'probe_samples.json',samples)
        print('[probe] {}/{} distance={:.2f}m height={:.3f}m'.format(i+1,r['probe_samples'],distance,height),flush=True)
    if len(tiles)%2:tiles.append(np.zeros_like(tiles[0]))
    if not cv2.imwrite(str(out/'route_contact_sheet.png'),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)])):
        raise RuntimeError('Could not write route contact sheet')
    maximum=max(abs(s['height_error_m']) for s in samples)
    return dict(mode='probe',samples=samples,route_length_m=length,max_surface_height_error_m=maximum,
                geometric_flatness_passed=maximum<=r['surface_height_tolerance_m'],semantic_road_verified=None,
                notes=['Sampled downward surface depths only; thin obstacles or curves between samples are not certified.',
                       'Review route_contact_sheet.png before collecting long clips; road identity is not inferred from depth.'])


def capture_clips(session,out):
    r=session.route;cases=[]
    specs=[('static',h) for h in r['static_control_heading_degrees']]+[('translation',h) for h in r['heading_degrees']]
    for phase,heading in specs:
        name=('static' if phase=='static' else 'heading')+('_m' if heading<0 else '_p')+'{:03d}'.format(abs(int(heading)))
        folder=out/name;folder.mkdir()
        artifact=dict(schema='mstd-artifact-v1',id=out.name+'__'+name,kind='validation',status='running',
                      parent_run_ids=[out.name],stimulus_ids=[],input_paths=[out.relative_to(ROOT).as_posix()],
                      input_sha256=sha(out/'plan.json'),notes='Raw controlled road image sequence; assigned cadence, no model inference; local flow GT not yet certified.')
        dump(folder/'artifact.json',artifact);dump(folder/'completion.json',dict(complete=False))
        dump(folder/'plan.json',dict(parameters=dict(frame_ms=r['frame_ms'],heading_deg=heading,height=192,width=640),
                                    sequence_frames=r['frames'],warmup_frames=r['warmup_frames'],phase=phase,
                                    speed_mps=0 if phase=='static' else r['speed_mps'],road_yaw_deg=r['road_yaw_deg'],
                                    camera_yaw_deg=r['road_yaw_deg']-heading,
                                    timing='Assigned offline trajectory cadence, not wall-clock exposures'))
        rows=[];started=time.monotonic()
        try:
            for i in range(r['frames']):
                t=i*r['frame_ms']/1000;distance=0 if phase=='static' else r['speed_mps']*t
                session.place(distance,heading)
                row,_,_=session.capture(folder/'frames'/('f{:06d}'.format(i)),i,phase,distance,heading,t)
                rows.append(row)
                with (folder/'frames.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                if i==0 or (i+1)%10==0:
                    print('[capture] {} {}/{} elapsed={:.1f}s'.format(name,i+1,r['frames'],time.monotonic()-started),flush=True)
            truth=angular_truth(rows,r['frame_ms'],phase=='static')
            if phase!='static' and max(abs(t['alpha_x_deg']-heading) for t in truth)>.05:
                raise RuntimeError('Measured camera-relative translation heading differs from target')
            dump(folder/'heading_truth.json',dict(reference='adjacent actual Scene poses; first frame forward interval, last backward interval',
                 coordinate='FRD camera: forward/right/down; alpha_x=atan2(right,forward)',
                 assigned_cadence_ms=r['frame_ms'],rows=truth,depth_only_for_offline_analysis=True))
            dump(folder/'completion.json',dict(complete=True,accuracy_acceptance_passed=None))
            artifact['status']='completed';cases.append(dict(name=name,artifact_id=artifact['id'],phase=phase,heading_deg=heading,frames=len(rows)))
            dump(out/'cases.json',cases)
        finally:
            if artifact['status']=='running':artifact['status']='failed'
            checksums(folder);register(folder,artifact)
    return dict(mode='capture',cases=cases,total_frames=sum(c['frames'] for c in cases),model_run=False,local_flow_gt_certified=False,
                timing='104ms assigned cadence; exact exposure/render timestamps retained individually',
                notes=['Only one 0deg static view control in this protocol.',
                       'No terrain following, camera turns or ground-truth-selected model outputs.'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--route',type=Path,default=ROOT/'configs/airsim/airsimnh_road180_heading_v01.json')
    p.add_argument('--mode',choices=['probe','capture'],default='probe')
    p.add_argument('--probe-run',type=Path)
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--no-preview',action='store_true',help='skip MP4 export; raw collection is unchanged')
    args=p.parse_args(argv)
    try:
        import numpy as np
        r=load(args.route);identity=route_id(r);source=ROOT/r['source_survey']
        if sha(source/'summary.json')!=r['source_summary_sha256'] or sha(ROOT/r['settings'])!=r['settings_sha256']:
            raise ValueError('Survey/settings hash mismatch')
        if not load(source/'completion.json')['complete'] or not load(source/'restore.json')['ok']:
            raise ValueError('Source height survey incomplete or restoration failed')
        child=load(source/r['source_child']/'summary.json')
        anchor=next(c for c in child['candidate_views'] if c['label']==r['candidate_label'])
        if abs(child['requested_height_m']-r['height_m'])>.001:raise ValueError('Height differs from surveyed anchor')
        if abs(anchor['road_yaw_candidate_deg']-r['road_yaw_deg'])>.05:raise ValueError('Road yaw differs from surveyed direction')
        for key in ['speed_mps','frame_ms','settle_s','surface_height_tolerance_m','height_m']:
            if not math.isfinite(r[key]) or r[key]<=0:raise ValueError('Invalid '+key)
        if not 21<=r['frames']<=1000 or not 3<=r['probe_samples']<=100 or not 0<=r['warmup_frames']<r['frames']:
            raise ValueError('Invalid frame/probe counts')
        angles=r['heading_degrees']+r['static_control_heading_degrees']
        if not angles or any(len(set(r[key]))!=len(r[key]) for key in ['heading_degrees','static_control_heading_degrees']) or any(not isinstance(a,int) or abs(a)>20 for a in angles):
            raise ValueError('Unique integer headings within +/-20deg required')
        parents=[source.name];input_paths=[r['source_survey'],r['settings']]
        if args.mode=='capture':
            if args.probe_run is None:raise ValueError('--probe-run is required for capture')
            probe_run=args.probe_run.resolve();probe_run.relative_to((ROOT/'experiments/validation').resolve())
            if not load(probe_run/'completion.json')['complete'] or not load(probe_run/'restore.json')['ok']:
                raise ValueError('Probe incomplete or restoration failed')
            if not load(probe_run/'summary.json')['geometric_flatness_passed'] or sha(args.route)!=load(probe_run/'plan.json')['route_sha256']:
                raise ValueError('Probe flatness failed or route parameters changed; do not collect this route yet')
            parents.append(probe_run.name);input_paths.append(probe_run.relative_to(ROOT).as_posix())
        plan=dict(mode=args.mode,route=r,route_sha256=sha(args.route),anchor=anchor,model_backend=None,
                  width=640,height=192,source_run_ids=parents,
                  route_length_m=(r['frames']-1)*r['speed_mps']*r['frame_ms']/1000,
                  input_paths=input_paths,sequence_cadence_is_assigned=True,
                  camera_yaws_deg=[r['road_yaw_deg']-a for a in r['heading_degrees']])
        for registry in ['input/registry.csv','experiments/registry.csv']:(ROOT/registry).read_text(encoding='utf-8-sig')
        if args.plan_only:print(json.dumps(plan,indent=2));return 0
        import airsim
        import cv2
    except Exception as e:print('[ERROR] preflight:',e,file=sys.stderr);return 2
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    out=ROOT/'experiments/validation'/(stamp+'__'+identity+'_'+args.mode+'__airsim_rpc__r01')
    out.mkdir(parents=True,exist_ok=False);dump(out/'plan.json',plan)
    dump(out/'completion.json',dict(complete=False));dump(out/'route_snapshot.json',r)
    dump(out/'settings_snapshot.json',load(ROOT/r['settings']))
    for name in ['collect_airsim_heading.py','survey_airsim_road.py','validate_airsim_capture.py']:
        (out/(Path(name).stem+'_snapshot.py')).write_bytes(Path(__file__).with_name(name).read_bytes())
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',stimulus_ids=[],
                  parent_run_ids=parents,input_paths=input_paths,input_sha256=sha(args.route),
                  notes='Controlled road '+args.mode+'; raw image/depth/poses only; no model or real-world generalization acceptance.')
    dump(out/'artifact.json',artifact);print('[output]',out,flush=True)
    session=None;code=0
    try:
        client=airsim.VehicleClient(ip='127.0.0.1',port=41451,timeout_value=20)
        if not client.ping():raise RuntimeError('AirSim not running')
        session=Session(client,airsim,np,cv2,r,anchor,out)
        try:
            client.simPause(True)
            result=probe(session,out) if args.mode=='probe' else capture_clips(session,out)
            dump(out/'summary.json',result)
        finally:
            if not session.restore():print('[ERROR] restoration failed; inspect restore.json',file=sys.stderr)
        if not load(out/'restore.json')['ok']:raise RuntimeError('Scene restoration failed')
        if args.mode=='capture' and not args.no_preview:
            for case in result['cases']:
                subprocess.run([sys.executable,str(Path(__file__).with_name('render_airsim_preview.py')),
                                '--run',str(out/case['name']),'--scale','1','--slow-hold','2','--repeats','1'],check=True)
        artifact['status']='completed';dump(out/'completion.json',dict(complete=True,model_accuracy_passed=None))
        print('[completed]',out)
        if args.mode=='probe':print('[flatness]',result['geometric_flatness_passed'],'send route_contact_sheet.png, summary.json, restore.json')
    except (Exception,KeyboardInterrupt) as e:
        code=1;artifact['status']='failed';dump(out/'error.json',dict(type=type(e).__name__,message=str(e)))
        print('[ERROR]',type(e).__name__,e,'; raw evidence retained:',out,file=sys.stderr)
    finally:
        checksums(out);register(out,artifact)
    return code


if __name__=='__main__':sys.exit(main())
