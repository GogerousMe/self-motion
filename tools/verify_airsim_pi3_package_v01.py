"""Verify completed local artifacts and execute portable input check after extraction."""
import argparse,tempfile,zipfile,subprocess,os
from airsim_depth_common_v01 import *

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--export',type=Path,required=True)
    parser.add_argument('--comparison',type=Path,required=True)
    args=parser.parse_args()
    for root in (args.prepared,args.export,args.comparison):
        for p,h in load(root/'checksums.json').items():
            if sha(root/p)!=h: raise ValueError(str(root/p))
    with np.load(args.comparison/'local_v1_rates.npz') as f:
        assert f['rates'].shape==(6,80,32,9,28)
        np.testing.assert_array_equal(f['source_frames'],np.arange(20,100))
    with tempfile.TemporaryDirectory(dir=ROOT/'cache',prefix='airsim_pi3_check_') as td:
        with zipfile.ZipFile(args.export/'airsim_pi3_v01.zip') as z:
            assert set(z.namelist())=={'airsim_images.npz','image_manifest.json','infer_airsim_pi3_v01.py','README.txt'}
            assert z.testzip() is None
            z.extractall(td)
        env=os.environ.copy()
        env['PYTHONPATH']=str(ROOT/'cache/time_acceptance_python_deps')+os.pathsep+env.get('PYTHONPATH','')
        subprocess.run([sys.executable,str(Path(td)/'infer_airsim_pi3_v01.py'),'--check-inputs'],
                       check=True,env=env)
    print('Artifacts, native responses and extracted server package verified.')

if __name__=='__main__': main()
