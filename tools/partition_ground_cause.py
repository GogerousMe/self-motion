"""Offline spatial attribution of known failed ground direction fields; no fit."""
import sys,shutil,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from diagnose_ground_direction_cause import replace_defined,SCOPE,SOURCES
from mstd.reliability_scenes import samples,camera_for,fixed_world,plane_geometry
from mstd.selfmotion import Motion
from mstd.tensor_pipeline import TensorMSTd
from mstd.v1 import ArrayOps
from mstd.data import V1Spec
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig,heading_readout
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from run_steady_translation_scope import recorded
from run_residual_entry_controls import load,read_rows,score
from run_mt_spatial_controls import register_run
NAMES=['actual','all_ground','left_image','right_image','image_border','internal_boundary','ground_interior','disp_lt1','disp_1to2','disp_ge2']
def main():
    cases=[c for c in load(ROOT/SCOPE/'plan.json')['cases'] if c['scene']=='ground' and not c['static']];source=SOURCES['no_gate_old_weight'];stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];out=ROOT/'experiments/validation'/f'{stamp}__ground_partition_causal_80x80_f000120__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'plan.json',dict(source=source,cases=cases,branches=NAMES,GT_offline_only=True,production_edits=False,training=False,predefined_regions='left/right at image cx; border6; internal plane-valid distance<=4; displacement bins<1,1..2,>=2px. Region interventions overlap; gains not additive.',fixed='background, weighted per-pixel norm, support/evidence, MSTd/time from source'))
    shutil.copy2(__file__,out/'runner_snapshot.py');summary=[];ops=ArrayOps();camera=camera_for(80,80)
    for c in cases:
        src=ROOT/source/c['name']/'no_gate';cfg=load(src/'model_config.json');report=load(src/'model_report.json');actual=read_rows(src/'estimates.jsonl');centers=report['model']['mstd_template_centers_px'];spec=V1Spec(80,80,tuple(-np.arange(8)*np.pi/4),**c['intrinsics']);make=lambda:TensorMSTd(ops,spec,centers,DynamicsConfig(**cfg['mstd_dynamics']),ValidityConfig(**cfg['mstd_validity']),ReadoutConfig(**cfg['mstd_readout']));nets={k:make() for k in NAMES};rows={k:[] for k in NAMES};mass={k:[] for k in NAMES};v=recorded(src,'heading_weighting_vectors');support=recorded(src,'mt_vectors');motion=Motion(speed_mps=3,heading_deg=c['heading_deg']);world=fixed_world(camera,c['seed'])
        for i in range(40):
            fields={k:np.asarray(v[i]) for k in NAMES}
            if i>=5:
                xy,flow,_=samples(camera,'ground',motion,i-4,50,world);q=np.rint(xy).astype(int);good=(q[:,0]>=0)&(q[:,0]<80)&(q[:,1]>=0)&(q[:,1]<80)&(np.linalg.norm(flow,axis=1)>1e-12);xy,flow,q=xy[good],flow[good],q[good];d=np.linalg.norm(flow,axis=1);border=(q[:,0]<6)|(q[:,0]>=74)|(q[:,1]<6)|(q[:,1]>=74);valid=plane_geometry(camera,'ground',motion.pose((i-4)*.05))[3];distance=cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3);boundary=(~border)&(distance[q[:,1],q[:,0]]<=4)
                masks=dict(all_ground=np.ones(len(xy),bool),left_image=xy[:,0]<camera.cx,right_image=xy[:,0]>=camera.cx,image_border=border,internal_boundary=boundary,ground_interior=~(border|boundary),disp_lt1=d<1,disp_1to2=(d>=1)&(d<2),disp_ge2=d>=2)
                for k,m in masks.items():
                    fields[k],changed=replace_defined(v[i],xy[m],flow[m]);a=np.linalg.norm(v[i],axis=0);mass[k].append(float(a[changed].sum()/max(a.sum(),1e-12)))
            for k in NAMES:
                net=nets[k];r=net.step(dict(vectors=ops.array(fields[k]),support_vectors=ops.array(support[i]),evidence=actual[i]['mt_evidence']),.05);cand=heading_readout(r['activity'],net.centers,spec,r['winner_index'],True,net.readout_config);r.update(frame=i,candidate_alpha_x_deg=cand['alpha_x_deg']);rows[k].append(r)
        delta=max(abs(a['candidate_alpha_x_deg']-b['candidate_alpha_x_deg']) for a,b in zip(actual,rows['actual']));assert delta<1e-5;assert all(a['bearing_valid']==b['bearing_valid'] for a,b in zip(actual,rows['actual']))
        metrics={k:dict(**score(rr,np.full(40,c['heading_deg']),20,False),mean_intervened_vote_mass=float(np.mean(mass[k][15:])) if mass[k] else 0.) for k,rr in rows.items()};item=dict(heading=c['heading_deg'],branches=metrics,replay_max_delta=delta);summary.append(item);dest=out/c['name'];dest.mkdir()
        for k,rr in rows.items():
            with (dest/(k+'.jsonl')).open('x',encoding='utf-8') as f:
                for r in rr:f.write(json.dumps(r,allow_nan=False)+'\n')
        dump_json(out/'summary.json',summary);print('[partition]',c['heading_deg'],{k:(round(r['candidate_mae_deg'],3),r['valid_frames']) for k,r in metrics.items()},flush=True);v._mmap.close();support._mmap.close()
    dump_json(out/'completion.json',dict(complete=True,GT_offline_only=True));register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(source).name,'20261125_151359_626__ground_direction_causal_80x80_f000360__py_rate_cpu__r01'],stimulus_ids=[],input_paths=[source],input_sha256=file_sha256(out/'plan.json'),notes='Fixed partition direction interventions, background/amplitude/weights/support/MSTd/time unchanged; no production GT mask; effects nonadditive.'));print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
