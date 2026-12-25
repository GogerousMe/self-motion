"""Bundle compatible stage49 deployment files without changing the original runner."""
import zipfile

from continuous_air_common_v01 import ROOT, artifact, sha, stamp
from stage48_v01 import CAP, RUN

source = ROOT / 'exports/20261223_201915_546687__stage49__v02/stage49_v02.zip'
adapter = ROOT / 'tools/stage49_mapanything_v01.py'
if sha(source) != '3f5b0e15a59ef36191b6da22654f22793c6273450ca7b8528112a48721f96ba1':
    raise ValueError(source)
out = ROOT / 'exports' / (stamp()+'__stage49_rgb__v01')
inputs = {p.relative_to(ROOT).as_posix(): sha(p) for p in
          (source, adapter, ROOT/'tools/package_stage49_rgb_v01.py')}
with artifact(out, 'export', [CAP, RUN, source.parent.name], inputs, 'stage49 RGB adapter, CUDA untested'):
    dest = out / 'stage49_rgb_v01.zip'
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(dest, 'x', compression=zipfile.ZIP_DEFLATED) as new:
        for name in ('stage49_v01.zip', 'run.py'):
            new.writestr(name, old.read(name))
        new.write(adapter, adapter.name)
print(dest, sha(dest))
