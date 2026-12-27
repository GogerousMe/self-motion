"""Bind frozen stage48 Metric3D to a completed, full road180 export."""
from pathlib import Path
import os,sys,json,zipfile
import stage48_v01 as runner

def bind(folder):
    base = (Path.cwd()/'exports').resolve()
    folder = Path(folder).resolve()
    if folder.parent!=base or not folder.name.endswith('__road180_continuous__v01'):
        raise ValueError('expected road180 export directory')
    info = json.loads((folder/'artifact.json').read_text())
    if info['status']!='completed' or info['id']!=folder.name:
        raise ValueError('incomplete export')
    cap,run = info['parent_run_ids']
    if not cap.endswith('__road180_continuous_640x192_f002685__airsim_rpc__r01'):
        raise ValueError('requires full capture')
    digest = json.loads((folder/'checksums.json').read_text())['capture.zip']
    with zipfile.ZipFile(folder/'capture.zip') as archive:
        config = json.loads(archive.read(cap+'/plan.json'))
        road = json.loads(archive.read(cap+'/road.json'))
        if road['route']['road_yaw_deg']!=180 or config['smoke'] or config['dt_ms']!=26:
            raise ValueError('wrong geometry or cadence')
        if [(r['name'],len(r['poses'])) for r in config['cases']]!=list(zip(runner.CASES,runner.LENGTHS)):
            raise ValueError('wrong frame order')
    runner.CAP,runner.RUN,runner.DATA,runner.HASH = cap,run,folder.name,digest

if __name__=='__main__':
    if sys.argv[1:2]==['_worker']:
        bind(os.environ['MSTD_4106_EXPORT'])
    else:
        if len(sys.argv)!=3 or sys.argv[1] not in ('check','smoke','full'):
            raise SystemExit('usage: metric4106.zip check|smoke|full exports/<road180 export ID>')
        os.environ['MSTD_4106_EXPORT'] = str(Path(sys.argv[2]).resolve())
        bind(sys.argv[2])
        sys.argv[2] = 'metric3d'
    runner.main()
