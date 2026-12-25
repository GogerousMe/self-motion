from continuous_air_common_v01 import ROOT,artifact,stamp,sha
from stage48_v01 import CAP,RUN
import zipfile
out=ROOT/'exports'/(stamp()+'__stage49__v01')
files=['tools/'+n+'.py' for n in ('stage49_v01','stage48_v01','continuous_air_common_v01',
       'prototypes/planar_motion_v01','prototypes/yaw_axis_reliability_v01','prototypes/yaw_spatial_consistency_v01')]
setup=ROOT/'tools/setup_stage49_v01.sh'
inputs={n:sha(ROOT/n) for n in files+['tools/package_stage49_v01.py','tools/setup_stage49_v01.sh']}
with artifact(out,'export',[CAP,RUN],inputs,'python -B tools/package_stage49_v01.py | server GPU and VO untested'):
    with zipfile.ZipFile(out/'stage49_v01.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in files:
            z.write(ROOT/n,'__main__.py' if n==files[0] else (ROOT/n).name)
    (out/setup.name).write_bytes(setup.read_bytes().replace(b'\r\n',b'\n'))
print(out)
