"""Joint planar replay. Positions, timestamps and truth used only for scoring."""
from audit_yaw_depth_roles_v01 import (np,base,p,frames,seq,src,DT,ROOT,Path,
    sha,load,dump,register,stamp,verify_freeze)
from airsim_depth_common_v01 import CASES
from planar_motion_v01 import estimate
from run_airsim_ideal_v01 import geometry


def velocity(pos,rot,dt):
    return np.einsum('ni,nij->nj',(pos[:,2]-pos[:,0])/(2*dt),rot[:,1])


def stats(x,gt):
    e = x-gt
    return dict(mae=float(abs(e).mean()),bias=float(e.mean()),p95=float(np.percentile(abs(e),95)),
                predicted=float(x.mean()),reference=float(gt.mean()))


def summarize(result, yaw, vz, groups):
    if not result['valid'].all():
        raise ValueError('invalid output, report coverage before scoring')
    out = {}
    for name,m in groups.items():
        w = result['omega_deg_s'][m]
        record = dict(n=int(m.sum()),omega=stats(w,yaw[m]),
            alarms=int(((abs(w)>=.3)&(abs(yaw[m])<.01)).sum()))
        if 'vz_m_s' in result:
            record['vz'] = stats(result['vz_m_s'][m],vz[m])
        else:
            record['forward_units_s_mean'] = float(result['forward_units_s'][m].mean())
        out[name] = record
    return out


def main():
    config = ROOT/'configs/prototypes/airsim_yaw_reference_v01.json'
    cfg = load(config)
    verify_freeze(load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'])
    assert all(sha(ROOT/n)==v for n,v in cfg['sha256'].items())
    parent = base/cfg['run']
    for folder in (parent,p,frames,seq):
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    ref = np.load(parent/'predictions.npz')
    meta = load(p/'plan.json')
    f = np.load(p/'records.npz')
    poses = np.load(frames/'samples.npz')
    sp,center,turn = np.array([(c['kmh'],c['center_m'],c['yaw']) for c in meta['cases']]).T
    moving, rotating = sp>0,turn!=0
    groups = dict(static=~moving&~rotating,pure_yaw=~moving&rotating,straight=moving&~rotating,
                  mixed=moving&rotating,moving=moving,fast=sp>=20)
    groups.update({str(int(s)):sp==s for s in np.unique(sp) if s})
    raw,report = dict(speed_kmh=sp,center_m=center,turn=turn,case=np.array([c['name'] for c in meta['cases']])),{}
    def store(key,result,yaw,vz,masks):
        raw.update({key+'_'+name:x for name,x in result.items()})
        report[key] = summarize(result,yaw,vz,masks)
    for j,ms in enumerate(meta['intervals_ms']):
        dt = int(ms)/1000
        ids = meta['windows'][ms][3:6]
        vel = velocity(poses['pos'][:,ids],poses['rot'][:,ids],dt)
        vz = vel[:,0]
        np.testing.assert_allclose(vz,sp/3.6,atol=.002)
        l,yaw = f['local'][:,j],f['yaw'][:,j,0]
        raw['vz_gt_'+ms],raw['omega_gt_'+ms] = vz,yaw
        for i,scale in enumerate(['full','half']):
            key = scale+ms
            args = (l[:,:,2+i*2:4+i*2],l[:,:,6+i],f['xy'][:,4],meta['intrinsics'],f['depth'],dt)
            for constrained in [False,True]:
                name = key+('_locked' if constrained else '')
                pred = estimate(*args,meters_per_unit=1.,zero_lateral=constrained)
                if not constrained:
                    np.testing.assert_allclose(pred['omega_deg_s'],ref[key+'_yaw_base'],atol=1e-7,rtol=0)
                store(name,pred,yaw,vz,groups)
                paired = []
                for idx in np.flatnonzero(moving&rotating):
                    match = np.flatnonzero((sp==sp[idx])&(center==center[idx])&~rotating)
                    assert len(match)==1
                    paired.append(pred['vz_m_s'][idx]-pred['vz_m_s'][match[0]])
                report[name]['paired_abs_change'] = float(np.mean(np.abs(paired)))
    data = np.load(src)
    fields = data['fields']
    k = load(seq/'run.json')['intrinsics']
    t = np.arange(16,96)[:,None]+np.arange(-1,2)
    pos,rot = [data[n][:,t].reshape((480,3)+data[n].shape[2:]) for n in ('pos','rot')]
    vz = velocity(pos,rot,DT)[:,0]
    yaw,z,d = data['gt'],data['ref'],fields[:,:,3]
    raw.update(seq_vz_gt=vz,seq_omega_gt=yaw,seq_case=np.repeat(CASES,80),
               seq_center_frame=np.tile(t[:,1],6),seq_response_frame=np.tile(t[:,1]+4,6))
    ix = np.arange(480)
    cal = (ix>=80)&(ix<120)
    masks = dict(static=ix<80,straight=(ix>=120)&(ix<160),pure_yaw=(ix>=160)&(ix<320),mixed=ix>=320)
    ratio = z/d
    valid = (z>0)&(z<=80)
    factor = float(np.median(ratio[cal[:,None]&valid]))
    report['scale_m_per_unit'] = factor
    report['scale_check'] = {}
    for name,m in masks.items():
        ok = m[:,None]&valid
        report['scale_check'][name] = dict(n=int(ok.sum()),median_ratio=float(np.median(ratio[ok])),
            abs_rel=float(abs(d[ok]*factor/z[ok]-1).mean()))
    ideal = np.array([geometry(data['xy'],k,depth,xyz,R)[0]/DT for depth,xyz,R in zip(z,pos,rot)])
    for source,flow in [('v1',fields[:,:,:2]/DT),('ideal',ideal)]:
        for label,dep,unit in [('ref',z,1.),('pi3',d,None),('calibrated',d,factor)]:
            pred = estimate(flow,fields[:,:,2],data['xy'],k,dep,DT,meters_per_unit=unit)
            if source=='v1':
                prior = 'ref' if label=='ref' else 'pi3'
                np.testing.assert_allclose(pred['omega_deg_s'],ref['sequence_'+prior+'_yaw_base'],atol=1e-7,rtol=0)
            store('seq_'+source+'_'+label,pred,yaw,vz,masks)
    out = base/(stamp()+'__airsim_planar_160x48_f001128__numpy_cpu__r01')
    out.mkdir()
    np.savez_compressed(out/'predictions.npz',**raw)
    dump(out/'summary.json',report)
    files = [config,parent/'predictions.npz',p/'records.npz',p/'plan.json',seq/'run.json',src,
        frames/'samples.npz',Path(__file__),ROOT/'docs/AIRSIM_PLANAR_PROTOCOL_V01.md',
        ROOT/'tools/run_airsim_ideal_v01.py',ROOT/'tools/airsim_depth_common_v01.py',
        ROOT/'tools/audit_yaw_depth_roles_v01.py']
    files += [ROOT/'tools/prototypes'/(n+'_v01.py') for n in
              ['planar_motion','yaw_axis_reliability','yaw_spatial_consistency']]
    register(out,'validation',[x.name for x in (parent,p,frames,seq)],{x.relative_to(ROOT).as_posix():sha(x) for x in files},
             'python tools/audit_airsim_planar_v01.py. Frozen yaw and forward speed. Pi3 scale fitted on translation frames 16-55 only.')
    print(out)


if __name__=='__main__':
    main()
