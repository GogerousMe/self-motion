"""Reference-depth continuous replay. Camera pose is used only after inference."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import sys
import zipfile
from time import perf_counter
from itertools import groupby
from continuous_air_common_v01 import ROOT,CODE,ROAD,Path,sha,load,dump,stamp,artifact,code_inputs
from airsim_depth_common_v01 import np
import cv2
from PIL import Image
from continuous_planar_v01 import ContinuousPlanar
from dual_planar_v01 import predict
from collect_continuous_v01 import plan
from prepare_airsim_heading_stimuli import intrinsics_from_projection,resize_intrinsics
from validate_airsim_capture import rotation


def truth(rows,i):
    a,b,c=[r['scene_pose'] for r in rows[i-1:i+2]]
    ra,rb,rc=[rotation(v['orientation_xyzw']) for v in (a,b,c)]
    relative=ra.T@rc
    yaw=float(np.rad2deg(np.arctan2(relative[1,0],relative[0,0]))/.052)
    vz=float(((np.array(c['position_ned_m'])-a['position_ned_m'])@rb)[0]/.052)
    return yaw,vz


def stats(rows):
    ok=[r for r in rows if r['valid']]
    def errors(key):
        err=[abs(r[key]-r[key+'_gt']) for r in ok]
        return dict(mae=float(np.mean(err)),p95=float(np.percentile(err,95))) if err else None
    zero=[r for r in ok if abs(r['omega_gt'])<.01]
    longest=max((len(list(g)) for v,g in groupby(r['alarm'] for r in rows) if v),default=0)
    return dict(n=len(rows),valid=len(ok),omega=errors('omega'),vz=errors('vz'),
                zero_yaw_valid=len(zero),alarms=sum(r['alarm'] for r in rows),
                longest_alarm_frames=longest,longest_alarm_ms=26*longest,
                compute_ms_p50_p95=np.percentile([r['compute_ms'] for r in rows],[50,95]).tolist(),
                serial_ready_delay_ms_p95=float(np.percentile([r['serial_ready_delay_ms'] for r in rows],95)))


def replay(folder,k,out):
    rows=load(folder/'rows.json')
    name=folder.name
    stream=ContinuousPlanar(name,k)
    gray=[]
    depths={}
    records=[]
    signals={}
    finish=0.
    for i,row in enumerate(rows):
        if row['index']!=i or abs(row['sequence_time_s']-.026*i)>1e-8:
            raise ValueError('frame index or assigned time mismatch')
        with Image.open(folder/row['scene_path']) as im:
            if im.size!=(640,192):
                raise ValueError(im.size)
            gray.append(np.array(im.convert('L').resize((160,48),Image.Resampling.LANCZOS)))
        z=np.load(folder/row['depth_path'],allow_pickle=False)
        if z.shape!=(192,640):
            raise ValueError(z.shape)
        depth=cv2.resize(z,(160,48),interpolation=cv2.INTER_NEAREST_EXACT)
        depths[name,i*26,'airsim']=depth
        start=perf_counter()
        pair=stream.push(i*26,gray[-1],{'airsim':depth})
        step=(perf_counter()-start)*1000
        finish=max(finish,i*26)+step
        if pair is None:
            continue
        j=i-16
        joint,short,long,sm,lm=pair
        if joint['center_ms']!=j*26 or joint['ready_ms']!=i*26:
            raise ValueError('misaligned window')
        for branch,m in [('short',sm),('long',lm)]:
            for field in ('rates','flow','q'):
                signals.setdefault(branch+'_'+field,[]).append(m[field])
        verify=j in (16,len(rows)//2,len(rows)-17)
        if verify:
            _,_,control=predict(name,np.stack(gray[-33:]),np.arange(i-32,i+1)*26,j*26,depths,k,['airsim'])
            for key,value in control['airsim'].items():
                if joint[key]!=value:
                    raise ValueError(('independent window mismatch',name,j,key))
        omega,vz=truth(rows,j)
        records.append(dict(**joint,center_index=j,received_index=i,
            short_omega=short['omega_deg_s'],long_vz=long['vz_m_s'],
            short_vz=short['vz_m_s'],long_omega=long['omega_deg_s'],
            omega=joint['omega_deg_s'],vz=joint['vz_m_s'],omega_gt=omega,vz_gt=vz,
            alarm=bool(joint['valid'] and abs(omega)<.01 and abs(joint['omega_deg_s'])>=.3),
            verified=verify,serial_ready_delay_ms=finish-j*26,
            scene_timestamp_raw=rows[j]['scene_timestamp_raw'],depth_timestamp_raw=rows[j]['depth_timestamp_raw']))
    if len(records)!=len(rows)-32:
        raise ValueError('unexpected output count')
    np.savez_compressed(out/(name+'_input.npz'),gray=np.stack(gray),
                        depth_m=np.stack(list(depths.values())),times_ms=np.arange(len(rows))*26)
    np.savez_compressed(out/(name+'.npz'),**signals,center_index=np.arange(16,len(rows)-16))
    return records


def export(capture,out):
    dst=ROOT/'exports'/(stamp()+'__road090_continuous__v01')
    files={f.relative_to(ROOT).as_posix():sha(f) for f in [capture/'checksums.json',out/'checksums.json']}
    with artifact(dst,'export',[capture.name,out.name],files,'Continuous replay and raw acquisition, matching source IDs'):
        for label,source in [('results',out),('capture',capture)]:
            path=dst/(label+'.zip')
            with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for f in source.rglob('*'):
                    if f.is_file():
                        z.write(f,source.name+'/'+f.relative_to(source).as_posix())
            with zipfile.ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError('archive CRC')
            print('RETURN',path,sha(path),flush=True)


def main(folder):
    folder=Path(folder).resolve()
    folder.relative_to(ROOT/'experiments')
    for name,h in load(folder/'checksums.json').items():
        if sha(folder/name)!=h:
            raise ValueError('changed '+name)
    cfg=load(folder/'plan.json')
    if cfg!=plan(cfg['smoke']) or not load(folder/'restore.json')['ok'] or load(folder/'artifact.json')['status']!='completed':
        raise ValueError('incomplete or unexpected capture')
    projection=load(folder/'camera_info.json')['scene_projection_matrix']
    np.testing.assert_allclose(projection,load(ROAD)['projection'],atol=1e-5,rtol=0)
    k=resize_intrinsics(intrinsics_from_projection(projection,640,192),(640,192),(160,48))
    inputs=code_inputs()
    inputs[(folder/'checksums.json').relative_to(ROOT).as_posix()]=sha(folder/'checksums.json')
    kind='scratch' if cfg['smoke'] else 'validation'
    out=ROOT/'experiments'/kind/(stamp()+f"__continuous_160x48_f{cfg['frames']:06d}__py_rate_cpu__r01")
    with artifact(out,kind,[folder.name],inputs,'AirSim DepthPlanar, 26/104 ms dual replay CPU, no parameter fitting'):
        dump(out/'config.json',dict(intrinsics=k,source=folder.name,dt_ms=26,windows=[26,104],
            assigned_delay_ms=416,depth='DepthPlanar optical Z, nearest exact',numpy=np.__version__,
            opencv=cv2.__version__,python=sys.version,compute='push only, serial delay simulated at 26ms excluding I/O'))
        report={}
        total=0
        with (out/'continuous.csv').open('x',encoding='utf-8',newline='') as h:
            writer=None
            for case in cfg['cases']:
                rows=replay(folder/case['name'],k,out)
                if len(rows)!=len(case['poses'])-32:
                    raise ValueError('truncated sequence')
                if writer is None:
                    writer=csv.DictWriter(h,fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                total+=len(rows)
                report[case['name']]=stats(rows)
                print(case['name'],report[case['name']],flush=True)
        if total!=cfg['outputs']:
            raise ValueError('missing outputs')
        dump(out/'summary.json',report)
        with (ROOT/'input/registry.csv').open('a',encoding='utf-8',newline='') as h:
            for case in cfg['cases']:
                fixture=out/(case['name']+'_input.npz')
                csv.writer(h).writerow([fixture.relative_to(ROOT).as_posix(),160,48,len(case['poses']),1,sha(fixture),'fixture'])
    export(folder,out)
    print('DONE',total,'outputs',sum(v['valid'] for v in report.values()),'valid',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
