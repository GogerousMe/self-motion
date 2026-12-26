"""Independent road stress test on original timestamps and planar depth."""
from airsim_depth_common_v01 import ROOT,np,sha,load,register,stamp,dump,Path,csv
import json,cv2
from PIL import Image
from validate_airsim_capture import rotation
from prepare_airsim_heading_stimuli import intrinsics_from_projection,resize_intrinsics
from recover_mt_4103 import solve,moments,solver,xy
from score_cadence_v1_v01 import sample
from prototypes.v1_phase_4103 import sample as phase, constraints
from prototypes.mt_dual_4104 import phase_guard,evidence,compete,route
from planar_motion_v01 import estimate

CAPS = ['20261126_125542_971790__airsimnh_road180_capture__airsim_rpc__r01',
        '20261127_133755_513215__airsimnh_road180_s30kmh_capture__airsim_rpc__r01']

def infer(gray,z,k,dt):
    t = np.arange(4,len(gray)-4)
    rates = np.stack([sample(gray[j-4:j+5],xy,dt,False) for j in t])
    je = np.stack([moments(x,solver())[0] for x in rates])
    re = phase(gray,xy,1)
    jp,power,wrap = constraints(re,1,t)
    u,q,ok = solve(je.mean(2))
    v,r,good = solve(jp.mean(2))
    e = u/dt,q*ok*(rates.sum(-1).mean(2)>=1e-6)
    p = v/dt,r*good
    ev = evidence(u,v,je,jp,phase_guard(re[...,0],t,1,power,wrap))
    pairs = dict(energy=e,phase=p)
    arrays = dict(center=t,**ev)
    for key in ('full','peer'):
        pick,margin = compete(e[1],p[1],ev,key)
        arrays[key+'_pick'] = pick
        pairs[key] = route(e,p,pick)
        if key=='full':
            pairs['shared'] = route(e,p,pick,True)
    # Carry the two separated road090 candidates over without changing the gains.
    for donor in ('full','energy'):
        w = pairs[donor][1]
        pairs['peer_'+donor] = pairs['peer'][0],w*(pairs['peer'][1]>0)
    for key,(flow,w) in pairs.items():
        result = estimate(flow,w,xy[:,4],k,z[t],dt,meters_per_unit=1.)
        if not result['valid'].all() or not np.isfinite(result['vz_m_s']).all():
            raise ValueError('invalid solve '+key)
        arrays[key+'_vz'] = result['vz_m_s']
        arrays[key+'_q'] = w
        arrays[key+'_flow'] = flow
    return arrays,pairs.keys()

def read(folder,inputs):
    checks = load(folder/'checksums.json')
    def checked(name):
        p = folder/name
        digest = sha(p)
        if checks[name]!=digest:
            raise ValueError(p)
        inputs[p.relative_to(ROOT).as_posix()] = digest
        return p
    proj = load(checked('camera_info.json'))['scene_projection_matrix']
    k = resize_intrinsics(intrinsics_from_projection(proj,640,192),(640,192),(160,48))
    rows = [json.loads(x) for x in checked('heading_p000/frames.jsonl').read_text().splitlines()]
    gray,z = [],[]
    for i,row in enumerate(rows):
        if row['index']!=i or abs(row['sequence_time_s']-i*.104)>1e-7:
            raise ValueError('timestamp')
        with Image.open(checked('heading_p000/'+row['scene_path'])) as im:
            assert im.size==(640,192)
            gray.append(np.array(im.convert('L').resize((160,48),Image.Resampling.LANCZOS)))
        d = np.load(checked('heading_p000/'+row['depth_path']))
        assert d.shape==(192,640)
        z.append(cv2.resize(d,(160,48),interpolation=cv2.INTER_NEAREST_EXACT)[xy[:,4,1],xy[:,4,0]])
    return np.stack(gray),np.stack(z),k,rows

def main():
    inputs,arrays,metrics,details = {},{},{},[]
    for cap,label in zip(CAPS,['s108','s30']):
        gray,z,k,rows = read(ROOT/'experiments/validation'/cap,inputs)
        a,keys = infer(gray,z,k,.104)
        poses = [r['scene_pose'] for r in rows]
        pos = np.array([p['position_ned_m'] for p in poses])
        gt = np.array([((pos[j+1]-pos[j-1])@rotation(poses[j]['orientation_xyzw']))[0]/.208
                       for j in a['center']])
        a['gt'] = gt
        arrays.update({label+'_'+n:v for n,v in a.items()})
        metrics[label] = dict(k=k,n=len(gt),mean_gt=gt.mean(),scores={})
        for key in keys:
            err = a[key+'_vz']-gt
            metrics[label]['scores'][key] = dict(mae=abs(err).mean(),bias=err.mean(),p95=np.percentile(abs(err),95))
            for j,v,g in zip(a['center'],a[key+'_vz'],gt):
                details.append(dict(sequence=label,model=key,frame=j,center_ms=j*104,vz=v,gt=g))
        print(label,metrics[label],flush=True)
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road180__transfer4105__v01')
    out.mkdir()
    dump(out/'summary.json',dict(backend='CPU numpy '+np.__version__,seed=None,grid=[160,48],
         step_ms=104,frames=9,depth='AirSim planar',units='m/s',results=metrics))
    np.savez_compressed(out/'responses.npz',**arrays)
    with (out/'centers.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=details[0])
        w.writeheader()
        w.writerows(details)
    for name in ['tools/road180_4105.py','tools/prototypes/mt_dual_4104.py','tools/recover_mt_4103.py',
                 'tools/score_cadence_v1_v01.py','tools/prototypes/v1_phase_4103.py',
                 'tools/prototypes/planar_motion_v01.py','tools/prototypes/mt_local_4103.py','src/mstd/v1_tensor_probe.py']:
        inputs[name] = sha(ROOT/name)
    register(out,'comparison',CAPS,inputs,'python -B tools/road180_4105.py | paired road180 heading_p000 only')
    print(out)

if __name__=='__main__':
    main()
