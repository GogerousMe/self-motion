"""Independent geometric correspondences: freeze new observer before regressions."""
import sys,shutil,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from prototypes import image_relative_yaw as old
from prototypes import image_relative_yaw_v03 as new
from run_airsim_rotation_baseline import load
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256

def pairs(seed,rate,translation,scene):
    rng=np.random.default_rng(seed);n=800;k=dict(fx_px=368.,fy_px=368.,cx_px=319.5,cy_px=95.5)
    # Concentrated texture with remaining scene coverage; no GT-based filtering.
    u=rng.uniform(10,630,n);v=rng.uniform(10,182,n);concentrated=rng.random(n)<.65;u[concentrated]=rng.uniform(10,220,concentrated.sum())
    a=np.stack((u,v),axis=1);depth=rng.uniform(8,70,n) if scene=='nonplanar' else 12/(.15+v/192)+10*(u>320)
    matrix=old.camera_matrix(k);p=(np.c_[a,np.ones(n)]@np.linalg.inv(matrix).T)*depth[:,None];angle=np.deg2rad(rate*.416);camera=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]);q=(p-[0,0,translation])@camera@matrix.T;b=q[:,:2]/q[:,2:]
    a+=rng.normal(0,.1,a.shape);b+=rng.normal(0,.1,b.shape);outliers=rng.random(n)<.05;b[outliers]+=rng.normal(0,15,(outliers.sum(),2))
    return a,b,k

def main():
    cv2.setNumThreads(1);configs={name:load(ROOT/f'configs/prototypes/image_relative_yaw_{name}.json') for name in ['v01','v03']};hashes={name:file_sha256(ROOT/f'configs/prototypes/image_relative_yaw_{name}.json') for name in configs};module_sha=file_sha256(ROOT/'tools/prototypes/image_relative_yaw_v03.py')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__image_yaw_v03_controls__opencv_cpu__r01');out.mkdir(parents=True,exist_ok=False);records=[]
    for group,seeds in [('development',[66001]),('holdout',[66011,66012,66013])]:
        for seed in seeds:
            for scene in ['nonplanar','layers']:
                for rate in [-1,0,1]:
                    for translation in [0,3.4]:
                        a,b,k=pairs(seed,rate,translation,scene)
                        for name,method in [('v01',old),('v03',new)]:
                            r=method.solve_correspondences(a,b,k,(192,640),configs[name]);records.append(dict(group=group,seed=seed,scene=scene,rate_gt=rate,translation=translation,version=name,error=None if not r['valid'] else abs(r['yaw_rate_deg_s']-rate),**r))
        print('CONTROL_GROUP',group,flush=True)
    summary=[]
    for group in ['development','holdout']:
        for name in ['v01','v03']:
            rows=[r for r in records if r['group']==group and r['version']==name];valid=[r for r in rows if r['valid']];errors=[r['error'] for r in valid];summary.append(dict(group=group,version=name,cases=len(rows),valid=len(valid),rate_mae=float(np.mean(errors)) if errors else None,rate_p95=float(np.percentile(errors,95)) if errors else None,maximum=max(errors) if errors else None))
    dump_json(out/'per_case.json',records);dump_json(out/'summary.json',summary);dump_json(out/'freeze.json',dict(config_hashes=hashes,v03_module_sha256=module_sha,real_six_read=False));dump_json(out/'completion.json',dict(complete=True,model_integrated=False));shutil.copy2(__file__,out/'runner_snapshot.py');shutil.copy2(ROOT/'tools/prototypes/image_relative_yaw_v03.py',out/'observer_snapshot.py')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[],stimulus_ids=[],input_paths=['configs/prototypes/image_relative_yaw_v03.json'],input_sha256=hashes['v03'],notes='Independent synthetic noisy/outlier/concentrated 2-view controls; development/heldout seeds; v03 frozen before six-case regression, no neural model modification.'));print('OUTPUT',out,summary,flush=True)

if __name__=='__main__':main()

