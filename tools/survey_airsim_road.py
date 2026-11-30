"""Survey the surface below the camera and candidate car-height road views.

No forward travel or model inference. Restores original vehicle/camera pose and
pause state. Uses validate_airsim_capture.py helpers already deployed with QA.
"""
import argparse
import copy
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys

from validate_airsim_capture import ROOT, dump, sha, rotation, pose, pose_errors, settle_render, register


def qmul(a, b):
    import numpy as np
    x,y,z,w = a; X,Y,Z,W = b
    q = np.array([w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
                  w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z], dtype=float)
    return q / np.linalg.norm(q)


def relative_pose(vehicle, camera):
    import numpy as np
    q = np.array(vehicle['orientation_xyzw'],dtype=float)
    q /= np.linalg.norm(q)
    inverse = q*np.array([-1,-1,-1,1])
    position = rotation(q).T @ (np.array(camera['position_ned_m'])-vehicle['position_ned_m'])
    return dict(position_ned_m=position.tolist(),orientation_xyzw=qmul(inverse,camera['orientation_xyzw']).tolist())


def surface_depth(depth):
    import numpy as np
    h,w = depth.shape
    patch = depth[h//2-2:h//2+2,w//2-2:w//2+2]
    valid = np.isfinite(patch) & (patch > .1) & (patch < 10.)
    if valid.mean() < .9:
        raise RuntimeError('Downward center depth is invalid/too near/too far; surface survey needs review')
    distance = float(np.median(patch[valid]))
    spread = float(np.ptp(patch[valid]))
    if spread > max(.05,.1*distance):
        raise RuntimeError('Surface below camera is not locally consistent; do not assume road height')
    return dict(center_planar_depth_m=distance,center_patch_spread_m=spread,
                note='Surface below optical center; road identity and broader slope need visual review')


def height_comparison(out, results, np, cv2):
    """Rows vary height only; columns have the same four yaw directions."""
    rows=[];forward=[]
    for item in results:
        requested=item['requested_height_m']
        actual=item['verified_height_at_start']['center_planar_depth_m']
        folder=out/item['relative_directory']
        tiles=[]
        for angle in [0,90,180,270]:
            image=cv2.imread(str(folder/('direction_{:03d}'.format(angle))/'scene.png'))
            if image is None or image.shape!=(192,640,3):raise RuntimeError('Invalid height comparison source PNG')
            tile=np.zeros((144,320,3),dtype='u1')
            tile[48:]=cv2.resize(image,(320,96),interpolation=cv2.INTER_AREA)
            cv2.putText(tile,'Height {:.2f}m (depth {:.3f}m)'.format(requested,actual),(5,18),
                        cv2.FONT_HERSHEY_SIMPLEX,.41,(0,255,0),1,cv2.LINE_AA)
            cv2.putText(tile,'Yaw offset {:03d} deg | STATIC'.format(angle),(5,37),
                        cv2.FONT_HERSHEY_SIMPLEX,.4,(220,220,220),1,cv2.LINE_AA)
            tiles.append(tile)
            if angle==0:
                full=np.zeros((232,640,3),dtype='u1');full[40:]=image
                cv2.putText(full,'Height {:.2f}m | depth {:.3f}m | same position/yaw/FOV'.format(requested,actual),
                            (8,26),cv2.FONT_HERSHEY_SIMPLEX,.53,(0,255,0),1,cv2.LINE_AA)
                forward.append(full)
        rows.append(np.hstack(tiles))
    for name,image in [('height_comparison.png',np.vstack(rows)),('height_forward_comparison.png',np.vstack(forward))]:
        if not cv2.imwrite(str(out/name),image):raise RuntimeError('Cannot save '+name)


def collect_heights(args, out, heights, airsim, np, cv2):
    """Keep raw child surveys and restoration evidence, including failed children."""
    results=[];restores=[];baseline=None;ground=None;matrix=None
    try:
        for index,height in enumerate(heights):
            folder=out/('h{:02d}_{:.2f}m'.format(index,height).replace('.','p'))
            folder.mkdir()
            one=copy.copy(args);one.height_m=height
            try:
                result=run_survey(one,folder,airsim,np,cv2)
            finally:
                if (folder/'restore.json').is_file():
                    restores.append(dict(relative_directory=folder.name,**json.loads((folder/'restore.json').read_text())))
            if not restores or not restores[-1]['ok']:
                raise RuntimeError('Height survey restore incomplete; stop before next height')
            state=json.loads((folder/'original_state.json').read_text())
            current_ground=result['surface_world_z_ned_m']
            current_matrix=result['projection_check']['raw_scene_matrix']
            if baseline is None:
                baseline=state;ground=current_ground;matrix=current_matrix
            else:
                for key in ['camera','vehicle']:
                    error=pose_errors(state[key],baseline[key])
                    if error['position_m']>.001 or error['rotation_deg']>.05:
                        raise RuntimeError('Base position/orientation changed between heights')
                if abs(current_ground-ground)>.02 or not np.allclose(current_matrix,matrix,atol=1e-6,rtol=0):
                    raise RuntimeError('Surface reference or projection changed between heights')
            result['relative_directory']=folder.name
            dump(folder/'summary.json',result);results.append(result)
            dump(out/'height_results.json',results)
            print('[height] requested={:.2f}m verified={:.3f}m'.format(height,result['verified_height_at_start']['center_planar_depth_m']),flush=True)
        height_comparison(out,results,np,cv2)
        return dict(mode='height_comparison',requested_heights_m=heights,results=results,
                    fixed_parameters=['base camera XY','yaw offsets 0/90/180/270','pitch 0','roll 0','capture projection'],
                    no_forward_travel=True,route_acceptance_passed=None,
                    notes=['Height options are experimental settings, not claims about KITTI camera mounting.',
                           'All four columns are static view directions, not translation headings.',
                           'Original low camera pose is restored after each height; compare saved PNGs.'])
    finally:
        dump(out/'restore.json',dict(ok=len(restores)==len(heights) and all(r['ok'] for r in restores),
                                    completed_height_restorations=len(restores),expected_heights=len(heights),
                                    last_scene_restore_ok=restores[-1]['ok'] if restores else None,per_height=restores))


def run_survey(args, out, airsim, np, cv2):
    client = airsim.VehicleClient(ip=args.ip,port=41451,timeout_value=20)
    if not client.ping():
        raise RuntimeError('AirSim not connected')
    original = copy.deepcopy(client.simGetVehiclePose(''))
    vp = pose(original.position,original.orientation)
    info = client.simGetCameraInfo('0')
    cp = pose(info.pose.position,info.pose.orientation)
    rel = relative_pose(vp,cp)
    was_paused = client.simIsPause()
    yaw = math.atan2(rotation(cp['orientation_xyzw'])[1,0],rotation(cp['orientation_xyzw'])[0,0])
    views=[]; images=[]

    def api_pose(value):
        return airsim.Pose(airsim.Vector3r(*value['position_ned_m']),airsim.Quaternionr(*value['orientation_xyzw']))

    def set_world_orientation(q):
        value = copy.deepcopy(cp); value['orientation_xyzw'] = [q.x_val,q.y_val,q.z_val,q.w_val]
        # Only orientation is used; camera translation remains the original mount offset.
        local = relative_pose(vp,value); local['position_ned_m'] = rel['position_ned_m']
        client.simSetCameraPose('0',api_pose(local))

    def capture(label):
        settle_render(client,.2)
        requests=[airsim.ImageRequest('0',airsim.ImageType.Scene,False,True),
                  airsim.ImageRequest('0',airsim.ImageType.DepthPlanar,True,False)]
        for _ in range(2): client.simGetImages(requests)
        responses=client.simGetImages(requests)
        if len(responses)!=2: raise RuntimeError('Expected two image responses')
        scene,depth=responses
        for r in responses:
            if r.message or (r.width,r.height)!=(640,192):
                raise RuntimeError('Expected 640x192 Scene and DepthPlanar: '+r.message)
        image=cv2.imdecode(np.frombuffer(scene.image_data_uint8,dtype='u1'),cv2.IMREAD_COLOR)
        if image is None or image.shape!=(192,640,3): raise RuntimeError('Invalid PNG')
        z=np.asarray(depth.image_data_float,dtype='f4').reshape(192,640)
        folder=out/label;folder.mkdir()
        (folder/'scene.png').write_bytes(bytes(scene.image_data_uint8))
        np.save(folder/'depth_planar_m.npy',z,allow_pickle=False)
        sp=pose(scene.camera_position,scene.camera_orientation);dp=pose(depth.camera_position,depth.camera_orientation)
        row=dict(label=label,scene_pose=sp,depth_pose=dp,
                 scene_timestamp_raw=int(scene.time_stamp),depth_timestamp_raw=int(depth.time_stamp),
                 scene_depth_pose_error=pose_errors(sp,dp))
        dump(folder/'metadata.json',row);views.append(row);images.append(image)
        if row['scene_depth_pose_error']['position_m']>.001 or row['scene_depth_pose_error']['rotation_deg']>.05:
            raise RuntimeError('Scene/depth pose disagreement')
        print('[survey]',label,flush=True)
        return z,row

    dump(out/'original_state.json',dict(vehicle=vp,camera=cp,camera_relative=rel,paused=was_paused,
         camera_fov_returned_deg=float(info.fov),scene_projection_matrix=info.proj_mat.matrix))
    restored={}
    try:
        client.simPause(True)
        capture('initial_view')
        set_world_orientation(airsim.to_quaternion(-math.pi/2,0,yaw))
        z,down=capture('down_before_raise')
        down_axis=rotation(down['depth_pose']['orientation_xyzw'])[:,0]
        if np.dot(down_axis,[0,0,1])<.9999:
            raise RuntimeError('Camera did not point vertically down')
        below=surface_depth(z)
        ground_z=down['depth_pose']['position_ned_m'][2]+below['center_planar_depth_m']
        delta_z=ground_z-args.height_m-cp['position_ned_m'][2]
        if abs(delta_z)>3:
            raise RuntimeError('Required vertical movement exceeds 3m; inspect initial surface')
        raised=copy.deepcopy(vp); raised['position_ned_m'][2]+=delta_z
        client.simSetVehiclePose(api_pose(raised),True)
        z,check=capture('down_at_candidate_height')
        measured=surface_depth(z)
        if abs(measured['center_planar_depth_m']-args.height_m)>.05:
            raise RuntimeError('Candidate height verification differs by more than 5cm')
        candidates=[]
        expected_position=np.array(cp['position_ned_m'])+[0,0,delta_z]
        for offset in [0,90,180,270]:
            angle=yaw+math.radians(offset)
            q=airsim.to_quaternion(0,0,angle)
            set_world_orientation(q)
            z,row=capture('direction_{:03d}'.format(offset))
            expected=dict(position_ned_m=expected_position.tolist(),orientation_xyzw=[q.x_val,q.y_val,q.z_val,q.w_val])
            error=pose_errors(row['scene_pose'],expected)
            if error['position_m']>.001 or error['rotation_deg']>.05:
                raise RuntimeError('Candidate camera pose differs from target')
            candidates.append(dict(label=row['label'],camera_pose=row['scene_pose'],
                                   vehicle_pose=raised,road_yaw_candidate_deg=math.degrees(angle),
                                   camera_relative_pose=relative_pose(raised,row['scene_pose']),
                                   height_above_sampled_surface_m=measured['center_planar_depth_m'],
                                   route_verified=False))
        matrix=np.asarray(info.proj_mat.matrix,dtype=float)
        projection_check=dict(returned_main_camera_fov_deg=float(info.fov),raw_scene_matrix=matrix.tolist())
        if matrix.shape==(4,4) and abs(matrix[3,0])>1e-9:
            sx=abs(matrix[0,1]/matrix[3,0]);sy=abs(matrix[1,2]/matrix[3,0])
            if sx>0 and sy>0:
                projection_check.update(scene_horizontal_fov_from_scale_deg=math.degrees(2*math.atan(1/sx)),
                                        fx_from_scale_px=640*sx/2,fy_from_scale_px=192*sy/2,
                                        notes='Scale diagnostic for v1.8.1 FRD projection; principal point, signs and depth calibration still need verification')
        result=dict(surface_before=below,surface_world_z_ned_m=ground_z,
                    requested_height_m=args.height_m,verified_height_at_start=measured,
                    vertical_shift_ned_m=delta_z,candidate_views=candidates,projection_check=projection_check,
                    views=views,no_forward_travel=True,route_acceptance_passed=None,
                    notes=['Downward center depth samples a surface, not a semantic road label.',
                           'Views are different camera yaw directions, NOT different translation headings or model sequences.',
                           'Candidate height applies only at this XY; road slope and path clearance are not verified.'])
        tiles=[]
        for row,image in zip(views,images):
            tile=np.zeros((232,640,3),dtype='u1');tile[40:]=image
            cv2.putText(tile,row['label'],(8,26),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),1)
            tiles.append(tile)
        while len(tiles)%2:tiles.append(np.zeros_like(tiles[0]))
        sheet=np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)])
        if not cv2.imwrite(str(out/'contact_sheet.png'),sheet):raise RuntimeError('Cannot save preview')
        return result
    finally:
        # Restore both mount pose and carrier pose, even after capture/measurement failures.
        try:
            client.simSetCameraPose('0',api_pose(rel))
            restored['camera_restore_command_ok']=True
        except Exception as exc:restored['camera_restore_error']=str(exc)
        try:
            client.simSetVehiclePose(original,True)
            settle_render(client,.2)
            final=client.simGetCameraInfo('0')
            restored['camera_error']=pose_errors(pose(final.pose.position,final.pose.orientation),cp)
            finalv=client.simGetVehiclePose('')
            restored['vehicle_error']=pose_errors(pose(finalv.position,finalv.orientation),vp)
        except Exception as exc:restored['pose_restore_error']=str(exc)
        try:
            client.simPause(was_paused);restored['pause_ok']=client.simIsPause()==was_paused
        except Exception as exc:restored['pause_restore_error']=str(exc)
        restored['ok']=(restored.get('camera_restore_command_ok',False) and restored.get('pause_ok',False)
                        and all(restored.get(key,{}).get('position_m',float('inf'))<=.001
                                and restored.get(key,{}).get('rotation_deg',float('inf'))<=.05
                                for key in ['camera_error','vehicle_error']))
        dump(out/'restore.json',restored)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings',type=Path,default=ROOT/'configs/airsim/airsimnh_road_capture_v01.json')
    parser.add_argument('--ip',default='127.0.0.1')
    height_group=parser.add_mutually_exclusive_group()
    height_group.add_argument('--height-m',type=float,default=1.6)
    height_group.add_argument('--heights-m',type=float,nargs='+',help='compare several heights at the same location and yaw directions')
    args=parser.parse_args(argv)
    heights=args.heights_m if args.heights_m is not None else [args.height_m]
    if not 1<=len(heights)<=8 or any(not math.isfinite(h) or not 1<=h<=2.5 for h in heights):
        parser.error('Provide 1..8 heights, each finite and within 1..2.5m')
    if len(set(heights))!=len(heights):parser.error('Heights must be unique')
    heights=sorted(heights)
    try:
        import airsim
        import numpy as np
        import cv2
        settings=json.loads(args.settings.read_text(encoding='utf-8-sig'))
        if settings['SimMode']!='ComputerVision' or settings.get('Vehicles') or settings.get('ExternalCameras'):
            raise ValueError('Requires simple ComputerVision CameraDefaults settings')
        if settings.get('ApiServerPort',41451)!=41451:raise ValueError('This survey expects port 41451')
        for path in ['input/registry.csv','experiments/registry.csv']:
            (ROOT/path).read_text(encoding='utf-8-sig')
    except Exception as exc:print('[ERROR] preflight:',exc,file=sys.stderr);return 2
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    comparison=args.heights_m is not None
    task='airsimnh_height_compare' if comparison else 'airsimnh_road_survey'
    out=ROOT/'experiments/validation'/(stamp+'__'+task+'__airsim_rpc__r01')
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'plan.json',dict(backend='airsim_rpc',model_backend=None,height_m=None if comparison else args.height_m,
         heights_m=heights,height_comparison=comparison,
         settings_path=str(args.settings.resolve()),settings_sha256=sha(args.settings),
         expected_size=[640,192],static_views=7*len(heights),forward_travel_m=0,
         yaw_offsets_deg=[0,90,180,270],parent_run_ids=[],stimulus_ids=[],
         helper_sha256=sha(Path(__file__).with_name('validate_airsim_capture.py')),
         height_reference='center downward planar depth; surface identity requires manual review'))
    dump(out/'settings_snapshot.json',settings)
    (out/'survey_snapshot.py').write_bytes(Path(__file__).read_bytes())
    dump(out/'completion.json',dict(complete=False))
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',
                  stimulus_ids=[],input_paths=[str(args.settings.resolve())],input_sha256=sha(args.settings),
                  parent_run_ids=[],notes='Stationary road survey/height comparison; surface height estimate and four view directions, not translation sequences or certified road routes.')
    dump(out/'artifact.json',artifact)
    print('[output]',out,flush=True)
    code=0
    try:
        result=(collect_heights(args,out,heights,airsim,np,cv2) if comparison else run_survey(args,out,airsim,np,cv2))
        dump(out/'summary.json',result)
        if not json.loads((out/'restore.json').read_text())['ok']:raise RuntimeError('Scene restore incomplete; inspect restore.json')
        artifact['status']='completed';dump(out/'completion.json',dict(complete=True,route_acceptance_passed=None))
        preview='height_comparison.png and height_forward_comparison.png' if comparison else 'contact_sheet.png'
        print('[completed] Send summary.json, restore.json and '+preview+'.')
    except (Exception,KeyboardInterrupt) as exc:
        code=1;artifact['status']='failed';dump(out/'error.json',dict(type=type(exc).__name__,message=str(exc)))
        print('[ERROR]',type(exc).__name__,exc,file=sys.stderr)
    finally:
        dump(out/'checksums.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ['artifact.json','checksums.json']})
        register(out,artifact)
    return code


if __name__=='__main__':
    sys.exit(main())
