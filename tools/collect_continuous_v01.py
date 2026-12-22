"""Known road090, 26 ms assigned trajectory, no motion estimation during RPC."""
import argparse
import shutil
from continuous_air_common_v01 import ROOT,CODE,ROAD,load,dump,stamp,artifact,sha,code_inputs
from collect_airsim_heading import Session
from validate_airsim_capture import pose_errors


def plan(smoke=False):
    specs=[('static',0,0),*[(f'straight_{v}',v,0) for v in (5,10,20,30)]]
    specs.extend((f'turn_{v}_{side}',v,w) for v in (0,10,30) for side,w in [('left',-1),('right',1)])
    specs+= [('start_stop',0,0),('switch',20,0)]
    if smoke:
        specs=[('smoke',30,1)]
    cases=[]
    for name,speed,yaw in specs:
        n=41 if smoke else {'start_stop':321,'switch':241}.get(name,193)
        distance=14.0 if not smoke else 30.0
        heading=0.
        poses=[]
        for i in range(n):
            poses.append(dict(index=i,time_ms=i*26,distance_m=distance,heading_deg=heading))
            if not 0<=distance<=85.8 or abs(heading)>10.3:
                raise ValueError('outside previously sampled road geometry')
            middle=i+.5
            v=speed
            w=yaw
            if name=='start_stop':
                v=30*max(0,min(1,(middle-40)/100,(280-middle)/100))
            if name=='switch':
                w=-1 if 40<=middle<100 else 1 if 140<=middle<200 else 0
            distance+=v/3.6*.026
            heading-=w*.026
        cases.append(dict(name=name,poses=poses))
    total=sum(len(c['poses']) for c in cases)
    return dict(smoke=smoke,cases=cases,frames=total,outputs=total-32*len(cases),
                dt_ms=26,timing='assigned camera poses along road, not RPC or real exposure intervals')


def acquire(session,out,cfg):
    try:
        session.client.simPause(True)
        for case in cfg['cases']:
            folder=out/case['name']
            rows=[]
            for p in case['poses']:
                i=p['index']
                session.place(p['distance_m'],p['heading_deg'])
                row,_,z=session.capture(folder/'frames'/f'f{i:06d}',i,case['name'],
                    p['distance_m'],p['heading_deg'],p['time_ms']/1000)
                err=pose_errors(row['scene_pose'],row['depth_pose'])
                if err['position_m']>1e-5 or err['rotation_deg']>.001:
                    raise ValueError('Scene and DepthPlanar poses differ')
                if not session.np.any(session.np.isfinite(z)&(z>0)):
                    raise ValueError('unusable depth')
                rows.append(row)
                if (i+1)%50==0:
                    print(case['name'],i+1,flush=True)
            dump(folder/'rows.json',rows)
            print(case['name'],len(rows),'captured',flush=True)
    finally:
        if not session.restore():
            raise RuntimeError('AirSim restore failed; inspect restore.json')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full','plan'])
    args=parser.parse_args()
    cfg=plan(args.mode=='smoke')
    road=load(ROAD)
    if sha(CODE/road['route']['settings'])!=road['route']['settings_sha256']:
        raise ValueError('camera settings mismatch')
    print(len(cfg['cases']),'cases',cfg['frames'],'images',cfg['outputs'],'outputs',flush=True)
    if args.mode=='plan':
        return
    import airsim,cv2,numpy as np
    if shutil.disk_usage(ROOT).free < cfg['frames']*2000000:
        raise OSError('insufficient estimated space for raw data and zip')
    client=airsim.VehicleClient(ip='127.0.0.1',port=41451,timeout_value=20)
    if not client.ping():
        raise RuntimeError('AirSimNH unavailable')
    kind='scratch' if cfg['smoke'] else 'validation'
    out=ROOT/'experiments'/kind/(stamp()+f"__road090_continuous_640x192_f{cfg['frames']:06d}__airsim_rpc__r01")
    print('Capture:',out,flush=True)
    with artifact(out,kind,road['parents'],code_inputs(),'road090 assigned 26 ms, Scene + DepthPlanar, '+args.mode):
        dump(out/'plan.json',cfg)
        shutil.copyfile(CODE/road['route']['settings'],out/'settings_snapshot.json')
        shutil.copyfile(ROAD,out/'road.json')
        session=Session(client,airsim,np,cv2,road['route'],road['anchor'],out)
        np.testing.assert_allclose(load(out/'camera_info.json')['scene_projection_matrix'],
                                   road['projection'],atol=1e-5,rtol=0)
        acquire(session,out,cfg)
    print('CAPTURE_OK',out.relative_to(ROOT),flush=True)
    return out


if __name__=='__main__':
    main()
