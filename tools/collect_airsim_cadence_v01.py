"""AirSimNH matched center windows. Run from the server code root."""
import argparse
import csv
import shutil
import zipfile
from datetime import datetime,timezone,timedelta
from pathlib import Path
import collect_airsim_heading as base
from validate_airsim_capture import pose_errors

HERE=Path(__file__).resolve().parent
TICKS=sorted({i*s for s in (1,2,4) for i in range(-4,5)})


def plan(smoke=False):
    centers=[40] if smoke else list(range(8,80,6))
    speeds=[30] if smoke else [0,1,5,10,20,30]
    rates=[1] if smoke else [0,-1,1]
    windows={str(s*26):[TICKS.index(i*s) for i in range(-4,5)] for s in (1,2,4)}
    cases=[]
    for x in centers:
        for speed in speeds:
            for yaw in rates:
                poses=[dict(tick=t,time_s=(t+16)*.026,distance_m=x+speed/3.6*t*.026,
                            heading_deg=-yaw*t*.026) for t in TICKS]
                if not all(0<=p['distance_m']<=85.8 for p in poses):
                    raise ValueError('outside surveyed segment')
                cases.append(dict(name='c%03d'%len(cases),center_m=x,kmh=speed,yaw=yaw,poses=poses))
    return dict(smoke=smoke,cases=cases,windows=windows,frames=len(cases)*len(TICKS),
                timing='Assigned pose spacing. Not RPC timing. Each window starts with empty history.')


def capture(session,out,config):
    for case in config['cases']:
        folder=out/case['name']
        rows=[]
        for i,p in enumerate(case['poses']):
            session.place(p['distance_m'],p['heading_deg'])
            row,_,depth=session.capture(folder/'frames'/f'f{i:06d}',i,'cadence',p['distance_m'],p['heading_deg'],p['time_s'])
            delta=pose_errors(row['scene_pose'],row['depth_pose'])
            if delta['position_m']>1e-5 or delta['rotation_deg']>.001:
                raise ValueError('Scene and depth poses disagree')
            if not session.np.any(session.np.isfinite(depth)&(depth>0)):
                raise ValueError('No positive depth')
            rows.append(row)
        base.dump(folder/'rows.json',rows)
        print(case['name'],case['center_m'],case['kmh'],case['yaw'],flush=True)


def acquire(session,out,config):
    try:
        session.client.simPause(True)
        capture(session,out,config)
    finally:
        if not session.restore():
            raise RuntimeError('Check restore.json before another capture')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    config=plan(args.smoke)
    meta=base.load(HERE/'road.json')
    for name,h in meta['hashes'].items():
        if base.sha(HERE/name)!=h:
            raise ValueError(name)
    print(len(config['cases']),'cases,',config['frames'],'poses, windows',config['windows'])
    if args.plan_only:
        return
    import airsim,cv2,numpy as np
    root=Path.cwd()
    index=root/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig',newline='') as f:
        keys=csv.DictReader(f).fieldnames
    if shutil.disk_usage(root).free<config['frames']*1600000:
        raise OSError('Insufficient free space estimate for raw capture and archive')
    client=airsim.VehicleClient(ip='127.0.0.1',port=41451,timeout_value=20)
    if not client.ping():
        raise RuntimeError('Start AirSimNH first')
    tag=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    rid=tag+'__airsim_cadence_640x192_f%06d__airsim_rpc__r01'%config['frames']
    out=root/'experiments/validation'/rid
    out.mkdir(parents=True)
    print(out,flush=True)
    note='Assigned 26/52/104 ms AirSimNH matched pose windows, raw images and depth. No prediction.'
    parents=meta['parents']
    artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='failed',parent_run_ids=parents,
        stimulus_ids=[],input_paths=['road.json'],input_sha256=base.sha(HERE/'road.json'),notes=note)
    try:
        base.dump(out/'plan.json',config)
        for name in ['road.json',*meta['hashes']]:
            shutil.copyfile(HERE/name,out/name)
        session=base.Session(client,airsim,np,cv2,meta['route'],meta['anchor'],out)
        projection=base.load(out/'camera_info.json')['scene_projection_matrix']
        np.testing.assert_allclose(projection,meta['projection'],atol=1e-5,rtol=0)
        acquire(session,out,config)
        artifact['status']='completed'
    finally:
        base.dump(out/'artifact.json',artifact)
        base.checksums(out)
        row=dict(id=rid,kind='validation',path=out.relative_to(root).as_posix(),status=artifact['status'],
                 parent_run_ids=';'.join(parents),notes=note)
        with index.open('a',encoding='utf-8',newline='') as f:
            csv.DictWriter(f,keys).writerow({k:row.get(k,'') for k in keys})
    folder=root/'exports'/rid
    folder.mkdir(parents=True)
    archive=folder/('cadence_smoke.zip' if args.smoke else 'cadence_results.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in out.rglob('*'):
            if p.is_file():
                z.write(p,p.relative_to(out).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('archive verification failed')
    import hashlib
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    base.dump(folder/'checksums.json',{archive.name:h.hexdigest()})
    base.dump(folder/'artifact.json',dict(artifact,id=rid+'_zip',kind='export',parent_run_ids=[rid],
        input_paths=[row['path']],input_sha256=base.sha(out/'checksums.json')))
    row.update(id=rid+'_zip',kind='export',path=folder.relative_to(root).as_posix(),parent_run_ids=rid)
    with index.open('a',encoding='utf-8',newline='') as f:
        csv.DictWriter(f,keys).writerow({k:row.get(k,'') for k in keys})
    print('RETURN',archive,h.hexdigest(),flush=True)

if __name__=='__main__':
    main()
