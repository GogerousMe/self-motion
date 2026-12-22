"""Package only the archived RGB frames and the offline server tools."""
import zipfile
from airsim_depth_common_v01 import ROOT,load,sha,register,stamp,json
from infer_airsim_metric_depth_v02 import IMAGE_HASH


def main():
    orig = next((ROOT/'experiments/validation').glob('20261219_133731*'))
    plan = next((ROOT/'experiments/validation').glob('20261220_190649*'))
    rgb = next((ROOT/'exports').glob('airsim_pi3__20261219_133731*/run_v01/airsim_images.npz'))
    assert sha(rgb)==IMAGE_HASH
    sources = [rgb,ROOT/'tools/run_metric_server_v02.py',ROOT/'tools/infer_airsim_metric_depth_v02.py']
    hashes = {p.name:sha(p) for p in sources}
    out = ROOT/'exports'/('airsim_metric__'+stamp()+'__v02')
    out.mkdir()
    target = out/'airsim_metric_v02.zip'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sources:
            z.write(p,p.name)
        z.writestr('checksums.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for p in sources[1:]:
            compile(z.read(p.name),p.name,'exec')
    register(out,'export',[orig.name,plan.name],
             {p.relative_to(ROOT).as_posix():sha(p) for p in sources+[ROOT/'tools/package_airsim_metric_v02.py']},
             'python tools/package_airsim_metric_v02.py. DA3, Depth Pro, Metric3D v2 RGB only, 6x100.')
    print(target,target.stat().st_size,sha(target))


if __name__=='__main__':
    main()
