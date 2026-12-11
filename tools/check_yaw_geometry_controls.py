"""Known-correspondence geometry controls; no image tracker, tuning or candidate."""
import json,sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from relative_yaw_acceptance import load,verify_freeze
from prototypes.image_relative_yaw_v03 import solve_correspondences
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def main():
    cv2.setNumThreads(1);verify_freeze(runtime=True);parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT);k=load(parent/'plan.json')['native_intrinsics'];cfg=load(ROOT/'configs/prototypes/image_relative_yaw_v03.json');stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__yaw_geometry_correspondence_controls__opencv_cpu__r01');out.mkdir(exist_ok=False)
    protocol=dict(shapes=['frontoparallel_plane','slanted_plane','nonplanar','two_depth_layers'],heading_deg=[-11,11],noise_std_px=[0,.15,.3],outlier_fraction=[0,.05],seeds=[98201,98202,98203,98204],correspondences=800,true_yaw_delta_deg=0,translation_m=30/3.6*.416,notes='Known exact pinhole projections; independent endpoint Gaussian pixel noise and random replacements. No tracker/GT in solver. Same frozen geometric gates; jackknife disabled only for control speed, main solve unchanged.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');shutil.copy2(__file__,out/'runner_snapshot.py');rows=[]
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix(),'configs/prototypes/image_relative_yaw_v03.json'],input_sha256=file_sha256(ROOT/'configs/prototypes/image_relative_yaw_v03.json'),notes='Post-failure synthetic solver diagnostics; exact known pinhole correspondences, planar/nonplanar/noise/outlier controls. No inference modification or independent acceptance.')
    try:
        for shape in protocol['shapes']:
          for heading in protocol['heading_deg']:
           for seed in protocol['seeds']:
            rng=np.random.default_rng(seed);a=rng.uniform([12,12],[628,180],(800,2));x=(a[:,0]-k['cx_px'])/k['fx_px'];y=(a[:,1]-k['cy_px'])/k['fy_px']
            if shape=='frontoparallel_plane':z=np.full(800,30.)
            elif shape=='slanted_plane':z=30/(1+.3*x+.2*y)
            elif shape=='two_depth_layers':z=rng.choice([15.,50.],800)
            else:z=rng.uniform(8,80,800)
            xyz=np.stack((x*z,y*z,z),axis=1);h=np.radians(heading);xyz2=xyz-protocol['translation_m']*np.array([np.sin(h),0,np.cos(h)]);b=np.stack((k['fx_px']*xyz2[:,0]/xyz2[:,2]+k['cx_px'],k['fy_px']*xyz2[:,1]/xyz2[:,2]+k['cy_px']),axis=1);keep=(b[:,0]>3)&(b[:,0]<637)&(b[:,1]>3)&(b[:,1]<189);aa=a[keep];bb=b[keep]
            for noise in protocol['noise_std_px']:
             for fraction in protocol['outlier_fraction']:
              perturb=np.random.default_rng(seed+5);an=aa+perturb.normal(0,noise,aa.shape);bn=bb+perturb.normal(0,noise,bb.shape);count=int(len(bn)*fraction);indices=perturb.choice(len(bn),count,replace=False);bn[indices]=perturb.uniform([3,3],[637,189],(count,2));result=solve_correspondences(an,bn,k,(192,640),cfg,jackknife=False);rows.append(dict(shape=shape,heading_deg=heading,seed=seed,noise_std_px=noise,outlier_fraction=fraction,**result))
        (out/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');verify_freeze(runtime=True);artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,diagnostic_only=True)),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
