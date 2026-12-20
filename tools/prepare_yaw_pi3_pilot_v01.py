"""Build image-only server inputs. Keep labels and source records local."""
import csv
import zipfile
from check_yaw_scales_v01 import (ROOT, DT, CENTER, N, np, cv2, project, texture_for,
    digest, load, dump, verify_freeze, append_registry, datetime, timezone, timedelta,
    struct, STIM_SIGNATURE, inspect_stimulus)
from infer_yaw_pi3_pilot_v01 import windows

PARENT = ROOT/'experiments/validation/20261218_144632__yaw_scales_160x48_f003456__py_rate_cpu__r01'


def render(spec, scale):
    yy, xx = np.indices((48*scale,160*scale))
    pixels = (np.stack((xx,yy),-1)+.5)/scale-.5
    texture = texture_for(spec)
    far = np.roll(texture,(181,93),(0,1))
    frames = []
    for i, angle in enumerate(spec['angles_deg']):
        t = (i-CENTER)*DT
        world = project(spec['layout'],angle,spec['tx']*t,spec['tz']*t,pixels)
        x,y = [(world[...,j]*50+1024).astype('f4') for j in (0,1)]
        assert min(x.min(),y.min())>1 and max(x.max(),y.max())<2046
        frames.append(np.where(world[...,2]==10, cv2.remap(far,x,y,cv2.INTER_LINEAR),
                               cv2.remap(texture,x,y,cv2.INTER_LINEAR)))
    return np.stack(frames).astype('uint8')


def rel(p):
    return p.relative_to(ROOT).as_posix()


def main():
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    registry = ROOT/'input/registry.csv'
    with registry.open(encoding='utf-8-sig') as f:
        hashes = {r['path']:r['sha256'] for r in csv.DictReader(f)}
    specs = [s for s in load(PARENT/'scene_manifest_before_generation.json')
             if s['name'].endswith(('_seed0_m1_r1','_seed0_m1_r2'))]
    assert len(specs)==6
    old = ROOT/'input/stimuli/selfmotion'/load(PARENT/'artifact.json')['stimulus_ids'][0]
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid = stamp+'__yaw_pi3_pilot_mixed_f000768__numpy_cpu__r01'
    out = ROOT/'experiments/validation'/rid
    export = ROOT/'exports'/f'yaw_pi3_pilot__{stamp}__v01'
    images, paths, times, pending = {}, {}, {}, []
    ids = [old.name]
    def read(p):
        assert digest(p)==hashes[rel(p)] and inspect_stimulus(p)['frames']>=N
        paths[rel(p)] = hashes[rel(p)]
        return np.fromfile(p,dtype='u1',offset=25).reshape(-1,h,w)[:N]
    for scale in (1,2,4):
        w,h = 160*scale,48*scale
        batch = []
        for spec in specs:
            frames = render(spec,scale)
            if scale==1:
                np.testing.assert_array_equal(frames,read(old/(spec['name']+'.dat')))
            batch.append(frames)
        for key in ('kitti00_f001453_f001530','kitti04_f000153_f000232'):
            folder, = (ROOT/'input/stimuli/natural/kitti').glob(f'{key}__{w}x{h}__*__dt104ms__gray_resize__v01')
            ids.append(folder.name)
            with (folder/'frame_map.csv').open(encoding='utf-8-sig') as f:
                rows = [{k:r[k] for k in ('frame','source_frame','source_time_s','source_sha256')}
                        for r in list(csv.DictReader(f))[:N]]
            assert len(rows)==N and times.setdefault(key,rows)==rows
            batch.append(read(folder/(folder.name+'.dat')))
        images[f'w{w}'] = np.stack(batch)
    jobs = list(windows())
    assert len(jobs)==576
    for w,d,s,t,idx in jobs:
        assert idx[0]>=0 and idx[-1]==t and len(idx)==5 and (np.diff(idx)==d).all()
        assert images[f'w{w}'][s,idx,:,:,None].shape==(5,w*3//10,w,1)
    out.mkdir()
    export.mkdir()
    meta = dict(schema='mstd-artifact-v1',parent_run_ids=[PARENT.name],status='completed',
                notes='Pi3 pilot input preparation only. No model results.')
    for w in (320,640):
        h = w*3//10
        folder = old.parent/f'yaw_pi3_pilot__{w}x{h}__f000032__dt104ms__v01__t{stamp}'
        ids.append(folder.name)
        folder.mkdir()
        local = {}
        for spec,seq in zip(specs,images[f'w{w}']):
            p = folder/(spec['name']+'.dat')
            with p.open('xb') as f:
                f.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,w,h,N))
                f.write(seq.tobytes())
            hashes[rel(p)] = local[rel(p)] = digest(p)
            np.testing.assert_array_equal(read(p),seq)
            pending.append(dict(path=rel(p),width=w,height=h,frames=N,channels=1,
                                sha256=hashes[rel(p)],scope='reusable'))
        dump(folder/'manifest.json',dict(specs=specs,dt_s=DT,center=CENTER,scale=w//160,
             frames=list(range(N)),time_s=[i*DT for i in range(N)],sha256=local))
        dump(folder/'artifact.json',dict(**meta,kind='stimulus',id=folder.name,stimulus_ids=[folder.name],
            input_paths=list(local),input_sha256=local))
    src = out/'pilot_inputs.npz'
    np.savez_compressed(src,**images)
    with np.load(src) as data:
        for k,v in images.items():
            np.testing.assert_array_equal(data[k],v)
    files = [src,ROOT/'tools/infer_yaw_pi3_pilot_v01.py',ROOT/'tools/infer_yaw_depth_v01.py']
    dump(out/'manifest.json',dict(scenes=[s['name'] for s in specs]+list(times),source_frames=times,
        columns=['width','stride','scene','target','i0','i1','i2','i3','i4'],dt_s=DT,
        rows=[[w,d,s,t,*idx.tolist()] for w,d,s,t,idx in jobs],
        sha256={rel(p):digest(p) for p in files+[ROOT/'tools/prepare_yaw_pi3_pilot_v01.py']}))
    package = export/'yaw_pi3_pilot_v01.zip'
    with zipfile.ZipFile(package,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p,p.name)
        z.writestr('inputs.sha256',digest(src))
        z.writestr('README.txt','Use the previous Pi3 environment and weights.\n'
            'python infer_yaw_pi3_pilot_v01.py --repo /path/to/repo --weights /path/to/model.safetensors\n'
            'Return pi3_pilot_results.npz. Optional --smoke checks 9 windows only.\n')
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None
    verify_freeze(freeze)
    dump(out/'artifact.json',dict(**meta,kind='validation',id=rid,stimulus_ids=ids,
        input_paths=list(paths),input_sha256=paths))
    dump(export/'checksums.json',{package.name:digest(package)})
    dump(export/'artifact.json',dict(meta,kind='export',id=export.name,parent_run_ids=[rid],
        stimulus_ids=ids,input_paths=[rel(p) for p in files],input_sha256={rel(p):digest(p) for p in files}))
    for row in pending:
        append_registry(registry,row)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=rel(out),
        legacy_path='',status='completed',parent_run_ids=PARENT.name,stimulus_ids=';'.join(ids),notes=meta['notes']))
    print(package,package.stat().st_size,rid)


if __name__=='__main__':
    main()
