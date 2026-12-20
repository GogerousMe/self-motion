"""Prepare image-only probe or evaluate an external depth result, never use pose for inference."""
import argparse
import zipfile
from check_yaw_depth_tolerance_v01 import (ROOT,PARENT,DT,CENTER,project,SAMPLE_XY,load,dump,np,
    digest,verify_freeze,append_registry,datetime,timezone,timedelta,shutil,Path,batch,metrics)
from infer_yaw_depth_v01 import select
from mstd.calibration import inspect_stimulus


def bins(d):
    # Two clusters on log depth, using only the current prediction.
    x = np.log(d)
    lo,hi = x.min(1,keepdims=True),x.max(1,keepdims=True)
    for _ in range(10):
        near = x<=(lo+hi)/2
        lo = (x*near).sum(1,keepdims=True)/near.sum(1,keepdims=True)
        hi = np.where(near.all(1,keepdims=True),lo,
                      (x*~near).sum(1,keepdims=True)/np.maximum(1,(~near).sum(1,keepdims=True)))
    return near


def sample(maps,xy):
    if maps.shape!=(864,48,160):
        raise ValueError('expected 108 sequences times 8 depth maps')
    return maps[:,xy[:,1],xy[:,0]].astype(float)


def evaluate(d,rows):
    flow,q,y,inv = [np.array([r[k] for r in rows]) for k in ('flow','quality','gt','reference_scale')]
    valid = (np.isfinite(d)&(d>0)).all(1)
    safe = np.where(valid[:,None],d,1.)
    labels = bins(safe)
    ref = inv>1
    out = dict(valid=int(valid.sum()),total=len(rows),fallback='uniform scale when any sample is invalid')
    if valid.any():
        out['near_far_accuracy'] = float((labels[valid]==ref[valid]).mean())
        out['relative_depth_mae'] = float(abs((safe*inv/np.median(safe*inv,axis=1,keepdims=True)-1)[valid]).mean())
    pred = {}
    for k,rho in [('uniform',np.ones_like(d)),('raw',1/safe),('two_levels',np.where(labels,2.,1.))]:
        a = batch(flow,q,rho)
        pred[k] = a
        out[k] = metrics(a,y)
    np.testing.assert_allclose(pred['uniform'],[r['open'] for r in rows],atol=1e-8,rtol=0)
    return out,dict(**pred,valid=valid,gt=y,depth=d)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared',type=Path)
    parser.add_argument('--result',type=Path)
    args = parser.parse_args()
    if bool(args.prepared)!=bool(args.result):
        parser.error('provide both --prepared and --result or neither')
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    hashes = load(PARENT/'checksums.json')
    inputs = {}
    def checked(path,h):
        assert digest(path)==h
        inputs[path.relative_to(ROOT).as_posix()] = h
        return path
    def parent(k):
        return load(checked(PARENT/k,hashes[k]))
    specs = parent('scene_manifest_before_generation.json')
    rows = [r for r in parent('predictions.json') if not r['old']]
    ids = parent('artifact.json')['stimulus_ids'][:1]
    bundle = ROOT/'input/stimuli/selfmotion'/ids[0]
    raw_hashes = parent('data_hashes.json')
    assert [(r['seq'],r['p']) for r in rows]==[(s['name'],p) for s in specs for p in range(24,32)]
    xy = np.array(SAMPLE_XY).reshape(32,9,2)[:,4]
    frames = np.arange(20,28)
    sources = [Path(__file__),ROOT/'tools/infer_yaw_depth_v01.py',ROOT/'tools/check_yaw_depth_tolerance_v01.py',
        ROOT/'tools/check_yaw_scales_v01.py',ROOT/'tools/check_yaw_direction_v01.py']
    parents = [PARENT.name]
    if not args.result:
        name = 'depth_bridge'
        note = 'Image preparation and synthetic controls only. No model weights or model scores.'
        images = []
        for s in specs:
            path = bundle/(s['name']+'.dat')
            checked(path,raw_hashes[path.relative_to(ROOT).as_posix()])
            assert inspect_stimulus(path)['frames']==32
            images.append(np.fromfile(path,dtype=np.uint8,offset=25).reshape(32,48,160))
        images = np.stack(images)
        for seq in images:
            for p in range(24,32):
                for model in ('pi3mos','droid_metric'):
                    rgb = select(seq,p,model)
                    np.testing.assert_array_equal(rgb[-1,:,:,0],seq[p-4])
        # Purely synthetic camera-axis depth maps for validation of frame and pixel mapping.
        yy,xx = np.indices((48,160))
        pixels = np.stack([xx,yy],axis=-1)
        truth = []
        for s in specs:
            for t in frames:
                tx,tz = np.array([s['tx'],s['tz']])*(t-CENTER)*DT
                a = np.deg2rad(s['angles_deg'][t])
                world = project(s['layout'],s['angles_deg'][t],tx,tz,pixels)
                truth.append(np.sin(a)*(world[...,0]-tx)+np.cos(a)*(world[...,2]-tz))
        d = sample(np.stack(truth),xy)
        summary,values = evaluate(d,rows)
        np.testing.assert_allclose(values['raw'],[r['exact'] for r in rows],atol=1e-8,rtol=0)
        summary['kind'] = 'geometry_control_only'
    else:
        pack = args.prepared.resolve()
        assert pack.parent.parent==PARENT.parent and pack.name=='images.npz'
        checked(pack,load(pack.parent/'checksums.json')[pack.name])
        parents.append(pack.parent.name)
        result = args.result.resolve()
        checked(result,digest(result))
        with np.load(result,allow_pickle=False) as f:
            assert str(f['input_sha256'])==digest(pack)
            np.testing.assert_array_equal(f['frame'],np.tile(frames,108))
            np.testing.assert_array_equal(f['sequence'],np.repeat(np.arange(108),8))
            np.testing.assert_array_equal(f['xy'],xy)
            summary,values = evaluate(sample(f['depths'],xy),rows)
            summary.update({k:f[k].item() for k in ('backend','weight_sha256','variant','device','torch_version','peak_allocated_bytes')})
            summary['median_seconds'] = float(np.median(f['seconds']))
        name = 'depth_scores'
        note = 'Offline model depth comparison. Model provenance reported by external runner.'
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid = stamp+'__yaw_'+name+'_160x48_f000864__numpy_cpu__r01'
    out = PARENT.parent/rid
    out.mkdir(exist_ok=False)
    for path in sources:
        shutil.copyfile(path,out/path.name)
    dump(out/'plan.json',dict(command='python tools/check_yaw_depth_bridge_v01.py',notes=note,
        alignment='response 24..31 depth 20..27, 104 ms. 32 original pixel centers. Sequence order from parent.',
        sources={p.relative_to(ROOT).as_posix():digest(p) for p in sources},numpy=np.__version__))
    if not args.result:
        np.savez_compressed(out/'images.npz',images=images,xy=xy,source_frames=frames,dt=DT)
        with np.load(out/'images.npz') as f:
            np.testing.assert_array_equal(f['images'],images)
    np.savez_compressed(out/'scores.npz',**values)
    dump(out/'summary.json',summary)
    verify_freeze(freeze)
    dump(out/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',
        parent_run_ids=parents,stimulus_ids=ids,input_paths=list(inputs),input_sha256=inputs,notes=note))
    dump(out/'checksums.json',{p.name:digest(p) for p in out.iterdir()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),
        legacy_path='',status='completed',parent_run_ids=';'.join(parents),stimulus_ids=';'.join(ids),notes=note))
    print(rid,summary)


if __name__=='__main__':
    main()
