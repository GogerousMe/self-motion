"""Cross-road 26 ms acquisition and image-only inference. Build from code root."""
import hashlib,json,zipfile,sys,tempfile,subprocess
from airsim_depth_common_v01 import ROOT,load,sha,stamp,dump,register,Path

def build():
    release = 'airsim_continuous_retry__20261223_133029_160389__v02'
    cap = '20261127_133755_513215__airsimnh_road180_s30kmh_capture__airsim_rpc__r01'
    source = ROOT/'exports'/release/'stage47_v02.zip'
    folder = ROOT/'experiments/validation'/cap
    if sha(source)!='9d96ec987cfecbbcac0dc0e318036bbdf61943fb106fa78c967d13ef592e474e':
        raise ValueError(source)
    for n in ('plan.json','camera_info.json'):
        if sha(folder/n)!=load(folder/'checksums.json')[n]:
            raise ValueError(n)
    plan = load(folder/'plan.json')
    road = dict(anchor=plan['anchor'],route=plan['route'],parents=[cap]+plan['source_run_ids'],
                projection=load(folder/'camera_info.json')['scene_projection_matrix'])
    assert road['anchor']['label']=='direction_180' and plan['route_length_m']>=85.8-1e-6
    with zipfile.ZipFile(source) as z:
        payload = {n:z.read(n) for n in json.loads(z.read('stage47_manifest.json'))}
        entry = z.read('__main__.py')
    old = json.loads(payload.pop('configs/airsim/road090_continuous_v01.json'))
    assert old['projection']==road['projection']
    payload['configs/airsim/road180_continuous_v01.json'] = json.dumps(road,indent=2).encode()
    for n in ('continuous_air_common_v01','collect_continuous_v01','collect_continuous_v02','replay_continuous_v01'):
        key = 'tools/'+n+'.py'
        payload[key] = (payload[key].replace(b'road090',b'road180').replace(b'stage47_v02.zip',b'road4106.zip')
                        .replace(b'stage47_v01.zip',b'road4106.zip').replace(b'__continuous_160',b'__road180_continuous_160'))
    key = 'tools/replay_continuous_v01.py'
    payload[key] = payload[key].replace(b"cfg=load(folder/'plan.json')",
        b"if load(folder/'road.json')!=load(ROAD): raise ValueError('road mismatch')\n    cfg=load(folder/'plan.json')")
    entry = entry.replace(b'if conflicts:',b'if payload:').replace(b"'stage47_'",b"'road4106_'")
    manifest = {n:hashlib.sha256(v).hexdigest() for n,v in payload.items()}
    out = ROOT/'exports'/(stamp()+'__road180__capture4106__v01')
    out.mkdir()
    app = out/'road4106.zip'
    with zipfile.ZipFile(app,'x',zipfile.ZIP_DEFLATED) as z:
        z.writestr('__main__.py',entry)
        z.writestr('stage47_manifest.json',json.dumps(manifest,indent=2))
        for n,v in payload.items():
            z.writestr(n,v)
    names = ['metric_4106.py','stage48_v01.py','continuous_air_common_v01.py']
    metric = out/'metric4106.zip'
    with zipfile.ZipFile(metric,'x',zipfile.ZIP_DEFLATED) as z:
        for n in names:
            data = (ROOT/'tools'/n).read_bytes()
            if n=='stage48_v01.py':
                data = data.replace(b'__stage48_',b'__road180_stage4106_')
            z.writestr('__main__.py' if n==names[0] else n,data)
    for p in [app,metric]:
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None
            for n in z.namelist():
                if n.endswith('.py'):
                    compile(z.read(n),n,'exec')
    with tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
        for key in ['input','experiments']:
            f = Path(tmp)/key/'registry.csv'
            f.parent.mkdir()
            f.write_bytes((ROOT/key/'registry.csv').read_bytes().splitlines()[0]+b'\n')
        for _ in range(2):
            result = subprocess.check_output([sys.executable,'-B',app,'plan'],cwd=tmp)
            assert b'13 cases 2685 images 2269 outputs' in result
        assert not (Path(tmp)/'tools').exists()
        deployed = next((Path(tmp)/'cache').glob('road4106_*'))
        assert load(deployed/'configs/airsim/road180_continuous_v01.json')==road
        subprocess.run([sys.executable,'-B','-c',
            'import sys;sys.path[:0]=sys.argv[1:];import replay_continuous_v01',deployed/'tools',
            ROOT/'cache/time_acceptance_python_deps'],cwd=tmp,check=True)
    files = [source,folder/'plan.json',folder/'camera_info.json',Path(__file__)]+[ROOT/'tools'/n for n in names]
    dump(out/'verification.json',dict(plan=True,zip=True,frames=2685,centers=2269,server_rpc=False,cuda=False))
    register(out,'export',[release,cap],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/package_4106.py | road180 26 ms, capture and Metric3D')
    print(out,sha(app),sha(metric))

if __name__=='__main__':
    build()
