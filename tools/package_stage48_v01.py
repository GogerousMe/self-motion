"""Build from code root. No weights, input frames or credentials."""
from continuous_air_common_v01 import ROOT,artifact,stamp,sha
from stage48_v01 import CAP,RUN
import zipfile,sys,subprocess

def build():
    out=ROOT/'exports'/(stamp()+'__stage48__v01')
    sources={'__main__.py':'tools/stage48_v01.py','continuous_air_common_v01.py':'tools/continuous_air_common_v01.py'}
    inputs={s:sha(ROOT/s) for s in [*sources.values(),'tools/package_stage48_v01.py']}
    with artifact(out,'export',[CAP,RUN],inputs,'python -B tools/package_stage48_v01.py, CUDA untested'):
        app=out/'stage48_v01.zip'
        with zipfile.ZipFile(app,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for name,s in sources.items():
                z.write(ROOT/s,name)
        subprocess.run([sys.executable,'-B',app,'--help'],check=True)
        print(app,sha(app))

if __name__=='__main__':
    build()
