"""Collect a small static/translation fixture; restore vehicle pose and pause state.

Requires a running ComputerVision scene. This is acquisition QA, not model input
or certified ground truth. Runtime outputs use a new project validation folder.
"""
import argparse
import copy
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
COLLECTOR_REVISION = 'cv_pause_settle_v02'


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settle_render(client, seconds):
    """CV mode has no continueForFrames/continueForTime implementation.

    This wall-clock wait only permits rendering to refresh at the fixed pose;
    it is never used as the sequence sampling interval or a sync guarantee.
    """
    try:
        client.simPause(False)
        time.sleep(seconds)
    finally:
        client.simPause(True)
    if not client.simIsPause():
        raise RuntimeError('Scene did not pause after render settling')


def rotation(q):
    import numpy as np
    x, y, z, w = np.asarray(q, dtype=float)
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError('Invalid quaternion')
    x, y, z, w = np.array([x, y, z, w]) / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def pose(p, q):
    return dict(position_ned_m=[p.x_val, p.y_val, p.z_val],
                orientation_xyzw=[q.x_val, q.y_val, q.z_val, q.w_val])


def pose_errors(a, b):
    import numpy as np
    distance = float(np.linalg.norm(np.array(a['position_ned_m']) - b['position_ned_m']))
    ra, rb = rotation(a['orientation_xyzw']), rotation(b['orientation_xyzw'])
    angle = float(np.degrees(np.arccos(np.clip((np.trace(ra.T @ rb)-1)/2, -1, 1))))
    return dict(position_m=distance, rotation_deg=angle)


def reproject(depth, a, b, k, depth_b, near, far):
    """Static surfaces, optical x-right/y-down/z-forward; NED poses are FRD."""
    import numpy as np
    h, w = depth.shape
    y, x = np.indices((h, w))
    optical_to_frd = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    ra = rotation(a['orientation_xyzw']) @ optical_to_frd
    rb = rotation(b['orientation_xyzw']) @ optical_to_frd
    rays = np.stack([(x-k['cx_px'])/k['fx_px'], (y-k['cy_px'])/k['fy_px'], np.ones_like(x)], -1)
    good = np.isfinite(depth) & (depth >= near) & (depth <= far)
    world = (rays * np.where(good, depth, 0)[..., None]) @ ra.T + a['position_ned_m']
    target = (world - b['position_ned_m']) @ rb
    z = target[..., 2]
    u = k['fx_px']*target[..., 0]/np.maximum(z, 1e-9) + k['cx_px']
    v = k['fy_px']*target[..., 1]/np.maximum(z, 1e-9) + k['cy_px']
    good &= (z >= near) & (z <= far) & (u >= 0) & (u <= w-1) & (v >= 0) & (v <= h-1)
    ix = np.rint(np.clip(u, 0, w-1)).astype(int)
    iy = np.rint(np.clip(v, 0, h-1)).astype(int)
    observed = depth_b[iy, ix]
    # Conservative approximate visibility check, not a definitive edge GT mask.
    good &= np.isfinite(observed) & (observed >= near) & (observed <= far)
    good &= abs(observed-z) <= np.maximum(.03, .02*z)
    flow = np.stack([u-x, v-y], -1)
    flow[~good] = 0
    return flow.astype('f4'), good, u.astype('f4'), v.astype('f4')


def diagnostics(frames, images, depths, k, out, args):
    import numpy as np
    import cv2
    static = []
    for i in range(1, 3):
        static.append(dict(pair=[0, i], image_mae_255=float(np.mean(abs(images[i].astype(float)-images[0]))),
                           pose_error=pose_errors(frames[0]['scene_pose'], frames[i]['scene_pose'])))
    pairs = []
    for i in range(3, len(frames)-1):
        j = i+1
        flow, mask, u, v = reproject(depths[i], frames[i]['depth_pose'], frames[j]['depth_pose'],
                                   k, depths[j], args.near_m, args.far_m)
        # Restrict photometry to image regions with consistent pose and away from depth edges.
        edges = cv2.dilate(depths[i], np.ones((3, 3), 'u1')) - cv2.erode(depths[i], np.ones((3, 3), 'u1'))
        photo_mask = mask & (edges < np.maximum(.03, .02*depths[i]))
        warped = cv2.remap(images[j], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        residual = np.mean(abs(warped.astype(float)-images[i]), axis=2)
        raw = np.mean(abs(images[j].astype(float)-images[i]), axis=2)
        np.savez_compressed(out/f'reprojection_{i:03d}_{j:03d}.npz', flow_px=flow,
                            visibility_candidate=mask, photometric_mask=photo_mask)
        pc = frames[i]['scene_pose']; pn = frames[j]['scene_pose']
        d = rotation(pc['orientation_xyzw']).T @ (np.array(pn['position_ned_m'])-pc['position_ned_m'])
        heading = math.degrees(math.atan2(d[1], d[0])) if np.linalg.norm(d) > 1e-8 else None
        pairs.append(dict(pair=[i, j], actual_heading_camera_deg=heading,
                          visible_candidate_pixels=int(mask.sum()), photometric_pixels=int(photo_mask.sum()),
                          flow_median_px=float(np.median(np.linalg.norm(flow[mask], axis=-1))) if mask.any() else None,
                          raw_mae_255=float(np.mean(raw[photo_mask])) if photo_mask.any() else None,
                          warped_mae_255=float(np.mean(residual[photo_mask])) if photo_mask.any() else None))
    thumbs = []
    for f, image in zip(frames, images):
        tile = cv2.resize(image, (240, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f"{f['index']:02d} {f['phase']} {f['offset_m']:.2f}m", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
        thumbs.append(tile)
    while len(thumbs) % 3:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[i:i+3]) for i in range(0, len(thumbs), 3)])
    if not cv2.imwrite(str(out/'contact_sheet.png'), sheet):
        raise RuntimeError('Could not write contact sheet')
    return dict(static_repeats=static, moving_pairs=pairs,
                max_scene_depth_timestamp_skew_ms=max(abs(f['scene_timestamp_raw']-f['depth_timestamp_raw'])/1e6 for f in frames),
                max_scene_depth_position_difference_m=max(f['scene_depth_pose_error']['position_m'] for f in frames),
                max_scene_depth_rotation_difference_deg=max(f['scene_depth_pose_error']['rotation_deg'] for f in frames),
                notes=['No photometric pass threshold: lighting, occlusion, AA and provisional intrinsics affect residuals.',
                       'Reprojection is diagnostic, not certified flow GT. Depth is range-filtered; masks are not runtime model inputs.'])


def register(out, artifact):
    dump(out/'artifact.json', artifact)
    index = ROOT/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig', newline='') as f:
        fields = csv.DictReader(f).fieldnames
    row = dict(id=out.name, kind='validation', path=out.relative_to(ROOT).as_posix(),
               legacy_path='', status=artifact['status'], parent_run_ids='', stimulus_ids='', notes=artifact['notes'])
    with index.open('a', encoding='utf-8', newline='') as f:
        csv.DictWriter(f, fieldnames=fields).writerow(row)


def collect(args, settings, k, out, airsim, np, cv2):
    client = airsim.VehicleClient(ip=args.ip, port=args.port, timeout_value=15)
    if not client.ping():
        raise RuntimeError('AirSim ping failed')
    if (client.getClientVersion() < client.getMinRequiredClientVersion()
            or client.getServerVersion() < client.getMinRequiredServerVersion()):
        raise RuntimeError('Incompatible AirSim API versions')
    start = copy.deepcopy(client.simGetVehiclePose(args.vehicle))
    was_paused = client.simIsPause()
    info = client.simGetCameraInfo(args.camera, vehicle_name=args.vehicle)
    base = pose(info.pose.position, info.pose.orientation)
    rotation(base['orientation_xyzw'])
    direction = rotation(base['orientation_xyzw']) @ np.array([
        math.cos(math.radians(args.heading_deg)), math.sin(math.radians(args.heading_deg)), 0.])
    dump(out/'camera_info.json', dict(initial_camera_pose=base, initial_vehicle_pose=pose(start.position, start.orientation),
         fov_returned_deg=float(info.fov), projection_matrix=info.proj_mat.matrix,
         versions=dict(client=client.getClientVersion(), server=client.getServerVersion()),
         original_paused=was_paused, intrinsics=k,
         intrinsics_status='provisional centered pinhole from explicit capture settings, pending projection validation'))
    frames, images, depths = [], [], []
    restore = {'attempted': False}
    try:
        client.simPause(True)
        for index, offset in enumerate([0.]*3 + [args.step_m*i for i in range(args.steps+1)]):
            phase = 'static' if index < 3 else 'translation'
            target = copy.deepcopy(start)
            delta = direction*offset
            target.position = airsim.Vector3r(*(np.array([start.position.x_val, start.position.y_val, start.position.z_val])+delta))
            client.simSetVehiclePose(target, True, vehicle_name=args.vehicle)
            settle_render(client, args.settle_s)
            requests = [airsim.ImageRequest(args.camera, airsim.ImageType.Scene, False, True),
                        airsim.ImageRequest(args.camera, airsim.ImageType.DepthPlanar, True, False)]
            # Warm up both capture components at this fixed pose before retaining a pair.
            for _ in range(2):
                client.simGetImages(requests, vehicle_name=args.vehicle)
            responses = client.simGetImages(requests, vehicle_name=args.vehicle)
            if len(responses) != 2:
                raise RuntimeError('Expected Scene and DepthPlanar responses')
            scene, depth = responses
            for r in responses:
                if r.message or (r.width, r.height) != (args.width, args.height):
                    raise RuntimeError(f'Invalid image response: {r.message}, size={r.width}x{r.height}')
            image = cv2.imdecode(np.frombuffer(scene.image_data_uint8, 'u1'), cv2.IMREAD_COLOR)
            if image is None or image.shape != (args.height, args.width, 3):
                raise RuntimeError('PNG decode/shape failure')
            z = np.asarray(depth.image_data_float, dtype='f4').reshape(args.height, args.width)
            if not (np.isfinite(z) & (z > 0)).any():
                raise RuntimeError('No finite positive depth')
            folder = out/'frames'/f'f{index:06d}'; folder.mkdir(parents=True)
            (folder/'scene.png').write_bytes(bytes(scene.image_data_uint8))
            np.save(folder/'depth_planar_m.npy', z, allow_pickle=False)
            expected = copy.deepcopy(base); expected['position_ned_m'] = (np.array(base['position_ned_m'])+delta).tolist()
            sp, dp = pose(scene.camera_position, scene.camera_orientation), pose(depth.camera_position, depth.camera_orientation)
            row = dict(index=index, phase=phase, offset_m=offset,
                       sequence_time_s=None if phase=='static' else (index-3)*args.frame_ms/1000,
                       scene_timestamp_raw=int(scene.time_stamp), depth_timestamp_raw=int(depth.time_stamp),
                       scene_pose=sp, depth_pose=dp, expected_camera_pose=expected,
                       scene_target_error=pose_errors(sp, expected), depth_target_error=pose_errors(dp, expected),
                       scene_depth_pose_error=pose_errors(sp, dp),
                       scene_path=(folder/'scene.png').relative_to(out).as_posix(),
                       depth_path=(folder/'depth_planar_m.npy').relative_to(out).as_posix())
            dump(folder/'metadata.json', row)
            with (out/'frames.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, allow_nan=False)+'\n')
            frames.append(row); images.append(image); depths.append(z)
            print(f"[capture] {index+1}/{args.steps+4} {phase} offset={offset:.3f}m", flush=True)
            if max(row[n]['position_m'] for n in ['scene_target_error', 'depth_target_error']) > .001 or max(row[n]['rotation_deg'] for n in ['scene_target_error', 'depth_target_error']) > .05:
                raise RuntimeError('Returned camera pose does not match commanded pure translation; raw evidence retained')
    finally:
        restore['attempted'] = True
        try:
            client.simSetVehiclePose(start, True, vehicle_name=args.vehicle)
            restored = client.simGetVehiclePose(args.vehicle)
            error = pose_errors(pose(restored.position, restored.orientation), pose(start.position, start.orientation))
            restore.update(vehicle_pose_error=error, pose_ok=error['position_m'] <= .001 and error['rotation_deg'] <= .05)
        except Exception as e:
            restore.update(pose_ok=False, error=str(e))
        try:
            client.simPause(was_paused)
            restore['pause_ok'] = client.simIsPause() == was_paused
        except Exception as e:
            restore.update(pause_ok=False, pause_error=str(e))
        dump(out/'restore.json', restore)
    if not restore['pose_ok'] or not restore['pause_ok']:
        raise RuntimeError('Restore incomplete; inspect restore.json and running scene')
    return diagnostics(frames, images, depths, k, out, args)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings', type=Path, required=True, help='exact JSON used to launch ComputerVision')
    p.add_argument('--ip', default='127.0.0.1'); p.add_argument('--port', type=int, default=41451)
    p.add_argument('--camera', default='0'); p.add_argument('--vehicle', default='')
    p.add_argument('--width', type=int, default=80); p.add_argument('--height', type=int, default=80)
    p.add_argument('--heading-deg', type=float, default=7.)
    p.add_argument('--step-m', type=float, default=.02); p.add_argument('--steps', type=int, default=5)
    p.add_argument('--frame-ms', type=float, default=50.)
    p.add_argument('--settle-s', type=float, default=.15,
                   help='wall-clock render refresh wait; NOT the sequence interval')
    p.add_argument('--near-m', type=float, default=.2); p.add_argument('--far-m', type=float, default=50.)
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args(argv)
    if not all(math.isfinite(v) for v in [args.heading_deg, args.step_m, args.frame_ms, args.near_m, args.far_m, args.settle_s]):
        p.error('All numeric parameters must be finite')
    if not (1 <= args.steps <= 10 and 0 < args.step_m*args.steps <= .25 and args.frame_ms > 0
            and 0 < args.near_m < args.far_m and min(args.width,args.height) >= 19
            and 1 <= args.port <= 65535 and abs(args.heading_deg) <= 20 and 0 < args.settle_s <= 5):
        p.error('Invalid geometry/range; total motion must be <=0.25m, 1..10 steps, heading within +/-20deg')
    try:
        settings = json.loads(args.settings.read_text(encoding='utf-8-sig'))
        if settings['SimMode'] != 'ComputerVision':
            raise ValueError('Only ComputerVision mode is supported')
        # Restrict QA to the known single-camera settings layout rather than silently resolving overrides.
        if settings.get('Vehicles') or settings.get('ExternalCameras'):
            raise ValueError('This pilot requires CameraDefaults without vehicle/external camera overrides')
        capture = {s['ImageType']:s for s in settings['CameraDefaults']['CaptureSettings']}
        for n in [0,1]:
            if (capture[n]['Width'], capture[n]['Height']) != (args.width,args.height):
                raise ValueError('Configured capture size differs from expected size')
        fov = float(capture[0]['FOV_Degrees'])
        if fov != float(capture[1]['FOV_Degrees']) or not 1 < fov < 179:
            raise ValueError('Scene/Depth capture FOV must match')
        focal = max(args.width,args.height)/(2*math.tan(math.radians(fov)/2))
        k = dict(fx_px=focal,fy_px=focal,cx_px=(args.width-1)/2,cy_px=(args.height-1)/2)
        for registry in ['input/registry.csv','experiments/registry.csv']:
            with (ROOT/registry).open(encoding='utf-8-sig',newline='') as f:
                list(csv.DictReader(f))
        plan = dict(collector_revision=COLLECTOR_REVISION,
                    render_refresh='unpause, wall-clock settle, pause, two discarded captures, retained capture',
                    parameters={n:str(v) if isinstance(v,Path) else v for n,v in vars(args).items()},
                    settings_sha256=sha(args.settings), intrinsics_provisional=k, capture_fov_deg=fov,
                    static_frames=3, moving_frames=args.steps+1, total_translation_m=args.step_m*args.steps,
                    nominal_speed_mps=args.step_m/(args.frame_ms/1000),
                    timing='sequence_time is assigned trajectory cadence; simulator/render and wall-clock time are separate',
                    backend='airsim_rpc', model_backend=None, stimulus_ids=[], parent_run_ids=[],
                    not_model_input=True, not_certified_ground_truth=True,
                    restoration='original vehicle pose and pause state restored in finally; Ctrl+C supported, hard termination cannot restore')
        if args.plan_only:
            print(json.dumps(plan,indent=2)); return 0
        import airsim
        import numpy as np
        import cv2
    except Exception as e:
        print(f'[ERROR] preflight: {type(e).__name__}: {e}',file=sys.stderr); return 2
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    out = ROOT/'experiments/validation'/f'{stamp}__airsim_capture_qa_{args.width}x{args.height}_f{args.steps+4:06d}__airsim_rpc__r01'
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'plan.json',plan); dump(out/'settings_snapshot.json',settings)
    (out/'collector_snapshot.py').write_bytes(Path(__file__).read_bytes())
    artifact = dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',
                    stimulus_ids=[],input_paths=[str(args.settings.resolve())],input_sha256=sha(args.settings),
                    parent_run_ids=[],notes='AirSim static/short translation acquisition fixture; no model run or DAT; not certified GT.')
    dump(out/'artifact.json',artifact); dump(out/'completion.json',dict(complete=False))
    print('[output]',out,flush=True)
    code = 0
    try:
        result = collect(args,settings,k,out,airsim,np,cv2)
        dump(out/'summary.json',result)
        artifact['status']='completed'
        dump(out/'completion.json',dict(complete=True,acceptance_passed=None,notes='Acquisition completed; diagnostics require review'))
        print('[completed] Send summary.json, restore.json and contact_sheet.png for review.')
    except (Exception,KeyboardInterrupt) as e:
        artifact['status']='failed'; code=1
        dump(out/'error.json',dict(type=type(e).__name__,message=str(e)))
        print(f'[ERROR] {type(e).__name__}: {e}; partial files retained at {out}',file=sys.stderr)
    finally:
        paths = sorted(f for f in out.rglob('*') if f.is_file() and f.name not in ['artifact.json','checksums.json'])
        dump(out/'checksums.json',{f.relative_to(out).as_posix():sha(f) for f in paths})
        register(out,artifact)
    return code


if __name__=='__main__':
    sys.exit(main())
