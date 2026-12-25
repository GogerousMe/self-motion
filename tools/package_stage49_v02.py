"""Bundle a versioned compare deployment without modifying archived files."""
from continuous_air_common_v01 import ROOT,artifact,stamp,sha
from stage48_v01 import CAP,RUN
import zipfile,io
from pathlib import Path
src=ROOT/'exports/20261223_200414_133180__stage49__v01/stage49_v01.zip'
if sha(src)!='a14c6bbff33676bfd9debf253b520d6e4d3ebe5919fddd501c27e0505960ef34':
    raise ValueError(src)
deploy=ROOT/'tools/manage_stage49_v02.py'
out=ROOT/'exports'/(stamp()+'__stage49__v02')
files={p.relative_to(ROOT).as_posix():sha(p) for p in (src,deploy,Path(__file__).resolve())}
with artifact(out,'export',[CAP,RUN,src.parent.name],files,'python -B tools/package_stage49_v02.py | compare deployment'):
    buf=io.BytesIO()
    with zipfile.ZipFile(src) as z,zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as dest:
        for n in z.namelist():
            raw=z.read(n)
            if n=='__main__.py':
                raw=raw.replace(b"W=ROOT/'cache/stage49'",b"W=ROOT/'compare/weights'").replace(b"repo=W/'WAFT'",b"repo=ROOT/'compare/sources/WAFT'")
                if b'compare/weights' not in raw or b'compare/sources/WAFT' not in raw:
                    raise ValueError('path mismatch')
            dest.writestr(n,raw)
    with zipfile.ZipFile(out/'stage49_v02.zip','x',compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr('stage49_v01.zip',buf.getvalue())
        bundle.writestr('run.py',deploy.read_bytes())
print(out,sha(out/'stage49_v02.zip'))
