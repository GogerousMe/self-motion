"""OFFLINE causal intervention. Never imported by production inference."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.v1 import ArrayOps
from mstd.tensor_pipeline import TensorMSTd
from mstd.data import V1Spec
from mstd.mstd import DynamicsConfig
from mstd.readout import ReadoutConfig,heading_readout
from mstd.validity import ValidityConfig
from mstd.selfmotion import Motion
from mstd.reliability_scenes import camera_for,fixed_world,samples
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_residual_entry_controls import load,read_rows,score
from run_steady_translation_scope import recorded
from run_mt_spatial_controls import register_run
SCOPE='experiments/validation/20261124_125104_875__steady_scope_pilot_80x80_f000480__py_rate_cpu__r01'
SOURCES={'old_gate':SCOPE,'no_gate_old_weight':'experiments/validation/20261124_134836_096__no_gate_controls_80x80_f000480__py_rate_cpu__r01','no_gate_new_weight':'experiments/validation/20261125_135218_425__corrected_reliability_controls_80x80_f000480__py_rate_cpu__r01'}

def replace_defined(v,xy,flow):
    """Dense integer GT points only. Preserve native vote amplitude & background."""
    result=np.array(v,copy=True);mask=np.zeros(v.shape[1:],bool)
    if not len(xy):return result,mask
    q=np.rint(xy).astype(int);assert np.max(np.abs(q-xy))<1e-9
    norm=np.linalg.norm(flow,axis=1);valid=(q[:,0]>=0)&(q[:,0]<mask.shape[1])&(q[:,1]>=0)&(q[:,1]<mask.shape[0])&(norm>1e-12)
    q,flow,norm=q[valid],flow[valid],norm[valid];mask[q[:,1],q[:,0]]=True
    amp=np.linalg.norm(v[:,q[:,1],q[:,0]],axis=0)
    result[:,q[:,1],q[:,0]]=(flow/norm[:,None]).T*amp[None]
    assert np.array_equal(result[:,~mask],v[:,~mask])
    assert np.allclose(np.linalg.norm(result,axis=0),np.linalg.norm(v,axis=0),atol=1e-7,rtol=2e-7)
    assert np.array_equal(np.linalg.norm(result,axis=0)>0,np.linalg.norm(v,axis=0)>0)
    return result,mask

def main():
    cases=[c for c in load(ROOT/SCOPE/'plan.json')['cases'] if c['scene']=='ground' and not c['static']]
    protocol=load(ROOT/'configs/steady_translation_scope_v01.json');assert file_sha256(ROOT/'src/mstd/reliability_scenes.py')==protocol['renderer_sha256']
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];out=ROOT/'experiments/validation'/f'{stamp}__ground_direction_causal_80x80_f000360__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    plan=dict(sources=SOURCES,cases=cases,intervention='only analytic-GT-defined ground directions, p-4 aligned; preserve per-pixel weighted amplitude, native support, evidence and all background votes',warmup_frames=20,initial_frames='0..4 unchanged: no two observed frames at aligned center yet',GT_runtime=False,offline_oracle_only=True,new_training=False,new_stimuli=False,frozen={f:file_sha256(ROOT/f) for f in ['src/mstd/tensor_pipeline.py','src/mstd/validity.py','src/mstd/readout.py','src/mstd/reliability_scenes.py']});dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'diagnostic_snapshot.py')
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[Path(v).name for v in SOURCES.values()],stimulus_ids=[],input_paths=list(SOURCES.values()),input_sha256=file_sha256(out/'plan.json'),notes='OFFLINE analytic ground-only direction replacement; unknown background unchanged; exact amplitude/weight/support/time/MSTd; no production GT input.')
    summary=[];ops=ArrayOps()
    try:
        for variant,source in SOURCES.items():
            for c in cases:
                folder=ROOT/source/c['name'];folder=folder/'no_gate' if variant=='no_gate_old_weight' else folder
                cfg=load(folder/'model_config.json');rep=load(folder/'model_report.json');original=read_rows(folder/'estimates.jsonl');assert rep['complete'] and len(original)==40
                spec=V1Spec(c['width'],c['height'],tuple(-np.arange(8)*np.pi/4),**c['intrinsics']);centers=rep['model']['mstd_template_centers_px']
                make=lambda:TensorMSTd(ops,spec,centers,DynamicsConfig(**cfg['mstd_dynamics']),ValidityConfig(**cfg['mstd_validity']),ReadoutConfig(**cfg['mstd_readout']))
                networks=[make(),make()];field=recorded(folder,'mt_vectors');votes=recorded(folder,'heading_weighting_vectors');conf=recorded(folder,'heading_weighting_confidence')
                camera=camera_for(c['width'],c['height']);world=fixed_world(camera,c['seed']);motion=Motion(speed_mps=c['speed_mps'],heading_deg=c['heading_deg']);rows=[[],[]];records=[]
                vote_hash=file_sha256(folder/'monitors/heading_weighting_vectors/values.f32');support_hash=file_sha256(folder/'monitors/mt_vectors/values.f32');max_norm_delta=0
                for i in range(40):
                    v=np.asarray(votes[i]);support=np.asarray(field[i]);mask=np.zeros(v.shape[1:],bool);replaced=v
                    if i>=5:
                        xy,flow,_=samples(camera,'ground',motion,i-4,c['frame_ms'],world);replaced,mask=replace_defined(v,xy,flow)
                    max_norm_delta=max(max_norm_delta,float(np.max(np.abs(np.linalg.norm(replaced,axis=0)-np.linalg.norm(v,axis=0)))))
                    mass=np.linalg.norm(v,axis=0);records.append(dict(frame=i,GT_defined_pixels=int(mask.sum()),existing_votes_corrected=int((mask&(mass>0)).sum()),GT_defined_vote_mass_fraction=float(mass[mask].sum()/max(mass.sum(),1e-12))))
                    for n,value,target in zip(networks,[v,replaced],rows):
                        r=n.step(dict(vectors=ops.array(value),support_vectors=ops.array(support),evidence=original[i]['mt_evidence']),c['frame_ms']/1000)
                        candidate=heading_readout(r['activity'],n.centers,spec,r['winner_index'],True,n.readout_config);r.update(frame=i,candidate_alpha_x_deg=candidate['alpha_x_deg']);target.append(r)
                assert all(a['bearing_valid']==b['bearing_valid'] for a,b in zip(original,rows[0]))
                replay_error=max(abs(a['candidate_alpha_x_deg']-b['candidate_alpha_x_deg']) for a,b in zip(original,rows[0]));activity_error=max(float(np.max(np.abs(np.asarray(a['activity'])-b['activity']))) for a,b in zip(original,rows[0]));assert replay_error<1e-5 and activity_error<1e-6,(replay_error,activity_error)
                dest=out/variant/c['name'];dest.mkdir(parents=True,exist_ok=False)
                for label,values in zip(['actual_replay','ground_GT_direction_only'],rows):
                    with (dest/(label+'.jsonl')).open('x',encoding='utf-8') as f:
                        for r in values:f.write(json.dumps(r,allow_nan=False)+'\n')
                dump_json(dest/'intervention_support.json',records);truth=np.full(40,c['heading_deg']);metrics={k:score(r,truth,20,False) for k,r in zip(['actual','ground_GT'],rows)};common=[i for i in range(20,40) if all(r[i]['bearing_valid'] for r in rows)]
                a,b=metrics['actual'],metrics['ground_GT'];item=dict(variant=variant,heading=c['heading_deg'],source=str(folder.relative_to(ROOT)),metrics=metrics,candidate_error_reduced_deg=a['candidate_mae_deg']-b['candidate_mae_deg'],candidate_error_reduced_fraction=(a['candidate_mae_deg']-b['candidate_mae_deg'])/a['candidate_mae_deg'],net_valid_frames_gained=b['valid_frames']-a['valid_frames'],rescued_frames=sum(not rows[0][i]['bearing_valid'] and rows[1][i]['bearing_valid'] for i in range(20,40)),lost_frames=sum(rows[0][i]['bearing_valid'] and not rows[1][i]['bearing_valid'] for i in range(20,40)),common_valid_frames=len(common),common_valid_mae={label:float(np.mean([abs(r[i]['alpha_x_deg']-c['heading_deg']) for i in common])) if common else None for label,r in zip(['actual','ground_GT'],rows)},verification=dict(replay_candidate_max_delta_deg=replay_error,replay_activity_max_delta=activity_error,background_bitwise_unchanged=True,weights_not_recomputed=True,support_bitwise_unchanged=True,evidence_unchanged=True,per_pixel_vote_norm_max_delta=max_norm_delta,source_votes_sha256=vote_hash,source_support_sha256=support_hash),mean_corrected_vote_mass_fraction=float(np.mean([r['GT_defined_vote_mass_fraction'] for r in records[20:]])))
                for arr in [field,votes,conf]:arr._mmap.close()
                assert vote_hash==file_sha256(folder/'monitors/heading_weighting_vectors/values.f32');dump_json(dest/'metrics.json',item);summary.append(item);dump_json(out/'summary.json',summary);print('[result]',variant,c['heading_deg'],a['candidate_mae_deg'],'->',b['candidate_mae_deg'],'valid',a['valid_frames'],'->',b['valid_frames'],flush=True)
        assert all(file_sha256(ROOT/f)==h for f,h in plan['frozen'].items());dump_json(out/'completion.json',dict(complete=True,conditions=9,offline_only=True));artifact['status']='completed'
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
