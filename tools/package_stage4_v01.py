"""Assemble signed-off stage 3 depth samples and gray V1 input. No motion labels."""
from airsim_depth_common_v01 import ROOT,sha,stamp,dump,load,register,np,Path
import sys,zipfile,csv,json
from dual_planar_v01 import centers, windows


def main():
    base=ROOT/'experiments/validation'
    def folder(prefix):
        result,=base.glob(prefix+'*')
        return result
    frames=folder('20261219_233452_')
    motion=folder('20261219_233522_')
    folders={k:folder('20261221_'+v+'_') for k,v in
             dict(metric3d='194934',da3='192854',depthpro='192855',pi3='192856').items()}
    files=[Path(__file__).resolve(),ROOT/'tools/run_stage4_v01.py']
    def checked(dir,name):
        path=dir/name
        assert sha(path)==load(dir/'checksums.json')[name]
        files.append(path)
        return path
    plan=load(checked(frames,'plan.json'))
    samples=np.load(checked(frames,'samples.npz'))
    cases=np.array([c['name'] for c in plan['cases']])
    times=np.array([[round(1000*r['time_s']) for r in c['poses']] for c in plan['cases']])
    for case,t in zip(cases,times):
        for w in windows(case,t,t[8]).values():
            assert list(w.indices)==plan['windows'][str(w.dt_ms)]
    z=samples['depth'][:,centers[:,1],centers[:,0]].astype(float)
    np.testing.assert_array_equal(z,np.load(checked(motion,'records.npz'))['depth'])
    data=dict(gray=samples['gray'],case=cases,times_ms=times,center_ms=times[:,8],
              depth_case=cases,depth_center_ms=times[:,8],airsim=z,intrinsics=json.dumps(plan['intrinsics']))
    for name,parent in folders.items():
        pred=np.load(checked(parent,'predictions.npz'))
        np.testing.assert_array_equal(cases,pred['case'])
        data[name]=pred['depth_104']
        np.testing.assert_array_equal(data[name],pred['depth_26'])
    for mod in list(sys.modules.values()):
        if not getattr(mod,'__file__',None):
            continue
        path=Path(mod.__file__).resolve()
        if path.suffix=='.py' and any(path.is_relative_to(ROOT/k) for k in ('src','tools')) and path!=Path(__file__).resolve():
            files.append(path)
    out=ROOT/'exports'/('airsim_stage4__'+stamp()+'__v01')
    out.mkdir()
    inputs=out/'inputs.npz'
    np.savez_compressed(inputs,**data)
    hashes={f.relative_to(ROOT).as_posix():sha(f) for f in files}
    manifest={n:h for n,h in hashes.items() if n.endswith('.py') and not n.endswith('package_stage4_v01.py')}
    dst=out/'stage4_v01.zip'
    with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as zf:
        for n in manifest:
            zf.write(ROOT/n,n)
        zf.write(inputs,inputs.name)
        zf.writestr('manifest.json',json.dumps(dict(manifest,**{'inputs.npz':sha(inputs)})))
    with zipfile.ZipFile(dst) as zf:
        assert zf.testzip() is None
        zf.extractall(ROOT/'cache'/out.name)
    register(out,'export',[x.name for x in (frames,motion,*folders.values())],hashes,
             'python tools/package_stage4_v01.py. Gray and center Z samples. Pi3 calibrated 104 ms. No labels.')
    with (ROOT/'input/registry.csv').open('a',encoding='utf-8',newline='') as h:
        csv.writer(h).writerow([inputs.relative_to(ROOT).as_posix(),160,48,3672,1,sha(inputs),'fixture'])
    print(dst,sha(dst),dst.stat().st_size)


if __name__=='__main__':
    main()
