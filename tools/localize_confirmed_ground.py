"""Matched-position diagnostics on exactly the causally confirmed ground cases."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1 import MotionEnergyV1
from mstd.v1_recording import raw_info,iter_raw,dump_json
from mstd.calibration import file_sha256
from run_residual_entry_controls import load
from run_mt_spatial_controls import register_run
from run_steady_translation_scope import recorded
from localize_ground_error import image_window,corner,angular
SCOPE='experiments/validation/20261124_125104_875__steady_scope_pilot_80x80_f000480__py_rate_cpu__r01'
FULL='experiments/validation/20261124_134836_096__no_gate_controls_80x80_f000480__py_rate_cpu__r01'
METHODS=['current_MT','V1_constraint_center','V1_constraint_patch9','image_LK9','image_FB9']

def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def stats(a):
    if not len(a):return dict(samples=0)
    result=dict(samples=len(a),MT_coverage=float((a[:,7]>=.02).mean()),methods={})
    for j,k in enumerate(METHODS):
        p=a[:,12+j*3:14+j*3];err=a[:,14+j*3];gt=a[:,4:6];side=[]
        for col in [0,1]:
            side.append(float(np.linalg.lstsq(np.column_stack([gt[:,col],np.ones(len(a))]),p[:,col],rcond=None)[0][0]) if np.var(gt[:,col])>1e-8 else None)
        angle=np.degrees(np.arctan2(gt[:,0]*p[:,1]-gt[:,1]*p[:,0],(gt*p).sum(1)))
        result['methods'][k]=dict(mae=float(err.mean()),within22p5=float((err<=22.5).mean()),x_slope=side[0],y_slope=side[1],x_bias=float((p[:,0]-gt[:,0]).mean()),signed_angle_bias=float(angle.mean()))
    return result

def main():
    cases=[c for c in load(ROOT/SCOPE/'plan.json')['cases'] if c['scene']=='ground' and not c['static']]
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];out=ROOT/'experiments/validation'/f'{stamp}__confirmed_ground_localization_80x80_f000120__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    frozen={f:file_sha256(ROOT/f) for f in ['src/mstd/v1.py','src/mstd/constraint_direction_readout.py','src/mstd/v1_tensor_probe.py','tools/localize_ground_error.py','configs/readouts/constraint_residual_v01.json']}
    plan=dict(cases=cases,source=SCOPE,full=FULL,methods=METHODS,training=False,production_edits=False,ground_frames=list(range(20,40)),V1_delay=4,same_window='p-8..p: V1 raw and median8 adjacent image estimates; center p-4. Eulerian flow is steady for this constant pure-translation infinite ground plane, not a general video alignment rule.',control='seed51001 random translation texture;16conditions8directions x1/2px;diagnostic corner>=.02 contrast>=5 interior12; fixed before ground evaluation',subsets='full shared positions first; MT emitted, boundary, GT-direction left/right, displacement and image-good subsets offline only. No inference mask.',frozen=frozen);dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'runner_snapshot.py')
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[Path(SCOPE).name,Path(FULL).name,'20261125_151359_626__ground_direction_causal_80x80_f000360__py_rate_cpu__r01'],stimulus_ids=[],input_paths=[SCOPE,FULL],input_sha256=file_sha256(out/'plan.json'),notes='Fixed ground-only matched positions/time; independently checked V1 constraint diagnostics and image references; no training or model edits; negative decoding does not prove information loss.')
    try:
        solver=RateConstraints();v1=MotionEnergyV1(80,80);rng=np.random.default_rng(51001);base=cv2.GaussianBlur(rng.integers(0,256,(120,120),dtype='u1'),(3,3),.6)[20:100,20:100];ratio,contrast=corner(base);yy,xx=np.indices((80,80));eligible=(xx>=12)&(xx<68)&(yy>=12)&(yy<68)&(ratio>=.02)&(contrast>=5);controls=[]
        for speed in [1.,2.]:
            for angle in range(0,360,45):
                d=speed*np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]);v1.reset()
                for i in range(9):
                    shift=(i-4)*d;im=cv2.warpAffine(base,np.array([[1,0,shift[0]],[0,1,shift[1]]],dtype='f4'),(80,80),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101);raw=v1.step(im,i*.05)
                f=solver.features(raw);controls.append(dict(speed=speed,direction=angle,samples=int(eligible.sum()),center_mae=float(angular(f[...,6:8],d)[eligible].mean()),patch9_mae=float(angular(f[...,17:19],d)[eligible].mean())))
        dump_json(out/'independent_decoder_controls.json',controls);print('[controls]',{k:max(c[k] for c in controls) for k in ['center_mae','patch9_mae']},flush=True)
        data=[];summary=[];inputs={}
        for ci,c in enumerate(cases):
            folder=ROOT/FULL/c['name']/'no_gate';a=np.load(folder/'local_samples.npz')['values'];src=ROOT/SCOPE/c['name']/'monitors/v1';info=raw_info(src);assert info['frames']==40 and info['frame_interval_s']==.05;inputs[str(src.relative_to(ROOT))]=file_sha256(src/'rates.f32')
            dat=ROOT/c['stimulus'];assert file_sha256(dat)==c['stimulus_sha256'];images=np.memmap(dat,dtype='u1',offset=25,mode='r',shape=(40,80,80));arrays=[]
            for i,raw in enumerate(iter_raw(src)):
                if i<20:continue
                rows=a[a[:,0]==i];q=np.rint(rows[:,1:3]).astype(int);assert np.max(np.abs(rows[:,1:3]-q))<1e-8;x,y=q[:,0],q[:,1];f=solver.features(raw);lk,fb,_=image_window(images[i-8:i+1]);r,contrast=corner(images[i-4]);fields=[rows[:,8:10],f[y,x,6:8],f[y,x,17:19],lk[y,x],fb[y,x]]
                common=np.column_stack([np.full(len(rows),ci),rows[:,0:3],rows[:,6:8],rows[:,3:6],rows[:,11],r[y,x],contrast[y,x]])
                values=[]
                for field in fields:values.extend([unit(field),angular(field,rows[:,6:8])[:,None]])
                arrays.append(np.concatenate([common,*values],axis=1))
            images._mmap.close();v=np.concatenate(arrays);data.append(v);conditions={'all':np.ones(len(v),bool),'MT_emitted':v[:,7]>=.02,'image_border':v[:,9]==0,'internal_boundary':v[:,9]==1,'interior':v[:,9]==2,'GT_left':v[:,4]<-.2,'GT_right':v[:,4]>.2,'image_both_good':(v[:,23]<=10)&(v[:,26]<=10),'disp_1_to_2':(v[:,6]>=1)&(v[:,6]<2),'disp_2_to_4':(v[:,6]>=2)&(v[:,6]<4)}
            item=dict(heading=c['heading_deg'],groups={k:stats(v[m]) for k,m in conditions.items()});summary.append(item);dump_json(out/'summary.json',summary);print('[ground]',c['heading_deg'],item['groups']['all'],flush=True)
        np.savez_compressed(out/'matched_positions.npz',values=np.concatenate(data));dump_json(out/'columns.json',['case','frame','x','y','GT_ux','GT_uy','displacement','MT_norm','old_confidence','region','corner_ratio','contrast']+[m+'_'+k for m in METHODS for k in ['ux','uy','error']]);dump_json(out/'input_checksums.json',inputs)
        assert all(file_sha256(ROOT/f)==h for f,h in frozen.items());dump_json(out/'completion.json',dict(complete=True,cases=3,training=False));artifact['status']='completed'
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
