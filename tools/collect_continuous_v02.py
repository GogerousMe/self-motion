"""Same road090 protocol with bounded RPC retries and preserved failure evidence."""
import argparse
import shutil
import traceback
from continuous_air_common_v01 import ROOT,CODE,ROAD,load,dump,stamp,artifact,sha,code_inputs
from collect_continuous_v01 import plan
from collect_airsim_heading import Session
from validate_airsim_capture import pose_errors
from airsim_rpc_retry_v01 import ImageRetryClient


def acquire(session, out, cfg):
    primary = None
    context = {}
    try:
        session.client.simPause(True)
        for case in cfg['cases']:
            folder = out/case['name']
            rows = []
            for p in case['poses']:
                i = p['index']
                context = dict(case=case['name'], frame=i)
                session.client.context(case['name'], i)
                session.place(p['distance_m'], p['heading_deg'])
                row,_,z = session.capture(folder/'frames'/f'f{i:06d}',i,case['name'],
                    p['distance_m'],p['heading_deg'],p['time_ms']/1000)
                err = pose_errors(row['scene_pose'], row['depth_pose'])
                if err['position_m']>1e-5 or err['rotation_deg']>.001:
                    raise ValueError('Scene and DepthPlanar poses differ')
                if not session.np.any(session.np.isfinite(z)&(z>0)):
                    raise ValueError('unusable depth')
                rows.append(row)
                if (i+1)%10 == 0:
                    print(case['name'], i+1, '/', len(case['poses']), flush=True)
            dump(folder/'rows.json',rows)
            print(case['name'],len(rows),'captured',flush=True)
    except BaseException as error:
        primary = error
        dump(out/'primary_error.json',dict(**context, error=repr(error),
                                        traceback=traceback.format_exc()))
        raise
    finally:
        try:
            restored = session.restore()
        except BaseException as error:
            if primary is None:
                raise
            print('Restoration also raised:', repr(error), flush=True)
            dump(out/'restore_exception.json',dict(error=repr(error),traceback=traceback.format_exc()))
        else:
            if not restored:
                if primary is None:
                    raise RuntimeError('AirSim restore failed; inspect restore.json')
                print('Restoration also failed; primary error preserved; inspect restore.json',flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full','plan'])
    args = parser.parse_args()
    cfg = plan(args.mode=='smoke')
    road = load(ROAD)
    if sha(CODE/road['route']['settings']) != road['route']['settings_sha256']:
        raise ValueError('camera settings mismatch')
    print(len(cfg['cases']),'cases',cfg['frames'],'images',cfg['outputs'],'outputs',flush=True)
    if args.mode == 'plan':
        return
    import airsim, cv2, numpy as np
    from msgpackrpc.error import TimeoutError as RpcTimeoutError
    if shutil.disk_usage(ROOT).free < cfg['frames']*2000000:
        raise OSError('insufficient estimated space for raw data and zip')
    kind = 'scratch' if cfg['smoke'] else 'validation'
    out = ROOT/'experiments'/kind/(stamp()+f"__road090_continuous_640x192_f{cfg['frames']:06d}__airsim_rpc__r01")
    print('Capture:',out,flush=True)
    inputs = code_inputs()
    for name in ['collect_continuous_v02.py','airsim_rpc_retry_v01.py']:
        path = CODE/'tools'/name
        inputs[path.relative_to(ROOT).as_posix()] = sha(path)
    archive = ROOT/'exports/stage47_v02.zip'
    if archive.is_file():
        inputs[archive.relative_to(ROOT).as_posix()] = sha(archive)
    with artifact(out,kind,road['parents'],inputs,'road090 assigned 26 ms; capture v02; '+args.mode):
        dump(out/'plan.json',cfg)
        dump(out/'rpc_policy.json',dict(timeout_s=60,image_attempts=3,backoff_s=2,
            retry='image timeouts only; reconnect and require paused; no frame skipping',
            refresh_requests=2,resume=False))
        shutil.copyfile(CODE/road['route']['settings'],out/'settings_snapshot.json')
        shutil.copyfile(ROAD,out/'road.json')
        factory = lambda: airsim.VehicleClient(ip='127.0.0.1',port=41451,timeout_value=60)
        client = ImageRetryClient(factory,(RpcTimeoutError,),out/'rpc_events.jsonl')
        if not client.ping():
            raise RuntimeError('AirSimNH unavailable')
        session = Session(client,airsim,np,cv2,road['route'],road['anchor'],out)
        try:
            np.testing.assert_allclose(load(out/'camera_info.json')['scene_projection_matrix'],
                                       road['projection'],atol=1e-5,rtol=0)
        except BaseException:
            session.restore()
            raise
        acquire(session,out,cfg)
    print('CAPTURE_OK',out.relative_to(ROOT),flush=True)
    return out


if __name__ == '__main__':
    main()
