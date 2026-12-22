"""Export only RGB and cadence indices. Run under code/."""
from pathlib import Path
import zipfile, hashlib, subprocess, sys, json, csv, os
from airsim_depth_common_v01 import ROOT,load,sha,stamp,dump,register
from render_airsim_planar_inputs_v01 import ARCHIVE,FRAMES


def main():
    parent=next((ROOT/'experiments/validation').glob('20261219_233522_*'))
    plan=load(parent/'plan.json')
    assert sha(ARCHIVE)==load(ARCHIVE.parent/'checksums.json')[ARCHIVE.name]
    assert sha(parent/'plan.json')==load(parent/'checksums.json')['plan.json']
    windows={ms:ids[:5] for ms,ids in plan['windows'].items()}
    ids=sorted(set().union(*windows.values()))
    assert len(plan['cases'])==216 and ids==list(range(9))
    assert plan['intrinsics']['fx_px']==92.02946662902832
    out=ROOT/'exports'/('airsim_stage3__'+stamp()+'__v01')
    out.mkdir()
    print(out,flush=True)
    scripts=[ROOT/'tools'/n for n in ['infer_cadence_depth_v01.py','run_stage3_v01.py']]
    for s in scripts:
        compile(s.read_bytes(),s.name,'exec')
        (out/s.name).write_bytes(s.read_bytes())
    rgb=out/'rgb.zip'
    with zipfile.ZipFile(ARCHIVE) as src, zipfile.ZipFile(rgb,'x') as dst:
        checks=json.loads(src.read('checksums.json'))
        for c,case in enumerate(plan['cases']):
            prefix=case['name']+'/'
            rows=json.loads(src.read(prefix+'rows.json'))
            for ms,indices in windows.items():
                assert indices[-1]==8
                for j,i in enumerate(indices):
                    assert abs(rows[i]['sequence_time_s']-rows[8]['sequence_time_s']-(j-4)*int(ms)/1000)<1e-7
            for i in ids:
                name=prefix+rows[i]['scene_path']
                b=src.read(name)
                assert hashlib.sha256(b).hexdigest()==checks[name]
                dst.writestr(f'{c}/{i}.png',b)
    dump(out/'manifest.json',dict(windows=windows,rgb=sha(rgb),runner=sha(scripts[0])))
    finish(out,parent,scripts)


def finish(out,parent,scripts):
    rgb=out/'rgb.zip'
    assert sha(rgb)==load(out/'manifest.json')['rgb']
    assert all(sha(s)==sha(out/s.name) for s in scripts)
    subprocess.run([sys.executable,'-B',out/scripts[0].name,'pi3','check'],check=True,
                   env=dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path)))
    target=out/'stage3_v01.zip'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in [rgb,out/'manifest.json',*scripts]:
            z.write(f,f.name)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
    paths=[ARCHIVE,parent/'plan.json',Path(__file__).resolve(),*scripts]
    register(out,'export',[ARCHIVE.parent.name,FRAMES.name,parent.name],
             {p.relative_to(ROOT).as_posix():sha(p) for p in paths},
             'python tools/package_stage3_v01.py. 216 cases x 9 RGB frames, source indices 0-8, no ground truth.')
    with (ROOT/'input/registry.csv').open('a',encoding='utf-8',newline='') as f:
        csv.writer(f).writerow([rgb.relative_to(ROOT).as_posix(),640,192,1944,3,sha(rgb),'fixture'])
    print(target.stat().st_size,sha(target))


if __name__=='__main__':
    main()
