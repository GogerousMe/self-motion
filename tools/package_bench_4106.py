"""Bind the actual 4.9 archives to road180, keeping model inference intact."""
import tempfile,hashlib,zipfile,json,io,subprocess,sys
import road49 as legacy
from transfer_4106 import NEW,DEPTH,ROOT,Path,load,sha,stamp,verify
from continuous_air_common_v01 import artifact
from stage48_v01 import DATA,CAP,RUN,RESULT,HASH

MODELS = ['ufm','sea_raft_m','dpflow','farneback','hybrid','color','mapanything','lk','mstd']
def build():
    inputs = {}
    c,r = verify(NEW,inputs)['parent_run_ids']
    if verify(DEPTH,inputs)['parent_run_ids']!=[c,r]:
        raise ValueError('different input')
    common = dict(inputs)
    entry = ROOT/'tools/bench_4106_entry.py'
    for p in [entry,Path(__file__),ROOT/'tools/road49.py',legacy.BUNDLE,ROOT/'tools/transfer_4106.py']:
        inputs[p.relative_to(ROOT).as_posix()] = sha(p)
    parents = [NEW.name,DEPTH.name,legacy.BUNDLE.parent.name]
    manifest = dict(common=common,models={},depth=DEPTH.relative_to(ROOT).as_posix())
    payload = {}
    with tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
        legacy.A = Path(tmp)
        legacy.APP = legacy.A/'stage49_v01.zip'
        with zipfile.ZipFile(legacy.BUNDLE) as z:
            legacy.APP.write_bytes(z.read(legacy.APP.name))
        for p in [legacy.APP,legacy.prepare_flow(),legacy.prepare_flow(True),legacy.prepare_map()]:
            payload[p.name] = p.read_bytes()
        for model in MODELS:
            folder, = (ROOT/'exports').glob('*__stage49_'+model+'_full__v01')
            parents.append(folder.name)
            a = folder/'artifact.json'
            inputs[a.relative_to(ROOT).as_posix()] = sha(a)
            if sha(a)!=load(folder/'checksums.json')[a.name]:
                raise ValueError(folder)
            required = {}
            runner = legacy.APP.name
            for key,h in load(a)['input_sha256'].items():
                if key.startswith('compare/stage49_local_v01/'):
                    path = legacy.A/Path(key).name
                    if sha(path)!=h:
                        raise ValueError(key)
                    if path.suffix=='.py':
                        runner = path.name
                if key.startswith(('compare/downloads/','compare/weights/')):
                    required[key] = h
            group = legacy.GROUP[model]
            probe = {'cpu':'print(cv2.__version__)','vo':'import open3d; print(open3d.__version__)',
                'map':'from mapanything.models import MapAnything','flow':'import ptlflow',
                'ufm':'from uniflowmatch.models.ufm import UniFlowMatchConfidence'}[group]
            if group not in ('cpu','vo'):
                probe += '; import torch; print(torch.cuda.get_device_name())'
            manifest['models'][model] = dict(group=group,runner=runner,required=required,probe=probe)
    def adapt(data):
        return data.replace(b'__stage49_',b'__road180_bench_').replace(b'road090',b'road180')
    base = legacy.APP.name
    digest = hashlib.sha256(payload[base]).hexdigest().encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(payload[base])) as src,zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():
            raw = src.read(name)
            if name=='stage48_v01.py':
                for old,new in [(DATA,NEW.name),(CAP,c),(RUN,r),(HASH,common['exports/'+NEW.name+'/capture.zip']),
                                (RESULT,common['exports/'+NEW.name+'/results.zip'])]:
                    if old.encode() not in raw:
                        raise ValueError(old)
                    raw = raw.replace(old.encode(),new.encode())
            if name=='__main__.py':
                raw = adapt(raw)
            compile(raw,name,'exec')
            dst.writestr(name,raw)
    payload[base] = buf.getvalue()
    for name,data in payload.items():
        if name!=base:
            payload[name] = adapt(data).replace(digest,hashlib.sha256(payload[base]).hexdigest().encode())
            compile(payload[name],name,'exec')
    manifest['payload'] = {n:hashlib.sha256(b).hexdigest() for n,b in payload.items()}
    out = ROOT/'exports'/(stamp()+'__road180__bench4106__v01')
    with artifact(out,'export',parents,inputs,'python -B tools/package_bench_4106.py | existing 4.9 models only'):
        app = out/'bench4106.zip'
        with zipfile.ZipFile(app,'x',zipfile.ZIP_DEFLATED) as z:
            z.write(entry,'__main__.py')
            z.writestr('manifest.json',json.dumps(manifest,indent=2))
            for n,b in payload.items():
                z.writestr(n,b)
        subprocess.run([sys.executable,'-B',app,'--help'],check=True)
        print(app,sha(app))

if __name__=='__main__':
    build()
