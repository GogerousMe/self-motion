"""Same-V1 additive motion rescue audit. Truth opened only after inference.

Reuses the frozen scope pilot, or constructs paired baseline V1 from its
existing DAT files. No new stimuli, threshold search or test fitting.
"""
import argparse,json,sys,shutil
from copy import deepcopy
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.model import load_model_config
from mstd.simulation import simulate
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from mstd.localization import sample_field
from mstd.v1 import ArrayOps
from run_steady_translation_scope import recorded,local_metrics,audit_case
from run_residual_entry_controls import load,read_rows,score
from run_mt_spatial_controls import register_run


def resolved_cfg(profile,c,backend,device):
    cfg=load_model_config(ROOT/profile)
    for key in ('model','gate','rescue'):
        path=cfg['mt_direction_readout'].get(key+'_path')
        if path:cfg['mt_direction_readout'][key+'_path']=str(ROOT/path)
    cfg['heading_weighting']['model_path']=str(ROOT/cfg['heading_weighting']['model_path'])
    cfg.update(backend=backend,device=device,frame_ms=c['frame_ms'],intrinsics=c['intrinsics'],progress_every=20)
    return cfg


def audit(source,folder,c):
    # Baseline reference and native old-mask output must agree at every pixel.
    old=recorded(source,'mt_vectors');legacy=recorded(folder,'mt_legacy_vectors');new=recorded(folder,'mt_vectors')
    pc=recorded(source,'heading_weighting_confidence');pn=recorded(folder,'heading_weighting_confidence');add=recorded(folder,'mt_rescue_added')
    delta=float(np.max(np.abs(old-legacy)));confidence_delta=float(np.max(np.abs(pc-pn)))
    accepted=np.linalg.norm(old,axis=1)>0
    retained_delta=float(np.max(np.abs((new-old)*accepted[:,None])))
    assert delta<=1e-7 and confidence_delta<=1e-7 and retained_delta<=1e-7,(delta,confidence_delta,retained_delta)
    newrows=read_rows(folder/'estimates.jsonl');oldrows=read_rows(source/'estimates.jsonl')
    assert len(newrows)==len(oldrows)==c['frames']
    truth=None if c['static'] else np.full(c['frames'],c['heading_deg'])
    metrics={b:score(r,truth,20,c['static']) for b,r in [('old',oldrows),('rescue',newrows)]}
    common=[i for i in range(20,c['frames']) if oldrows[i]['bearing_valid'] and newrows[i]['bearing_valid']]
    common_error={b:float(np.mean([abs(r[i]['alpha_x_deg']-truth[i]) for i in common])) if common and truth is not None else None for b,r in [('old',oldrows),('rescue',newrows)]}
    olda=np.load(source/'local_samples.npz')['values'].astype(float);a=olda.copy()
    for i in np.unique(a[:,0]).astype(int):
        take=a[:,0]==i;v=sample_field(np.moveaxis(np.asarray(new[i]),0,-1),a[take,1:3]);norm=np.linalg.norm(v,axis=1);unit=v/np.maximum(norm[:,None],1e-12)
        a[take,4]=norm;a[take,8:10]=unit
        err=np.degrees(np.arccos(np.clip(np.sum(unit*a[take,6:8],axis=1),-1,1)));err[norm<1e-12]=180;a[take,10]=err
    np.savez_compressed(folder/'local_samples.npz',values=a.astype('f4'))
    def local_pair(mask):
        x,y=olda[mask],a[mask];ok=x[:,4]>=.02;nk=y[:,4]>=.02;added=(~ok)&nk
        return dict(old=local_metrics(x),rescue=local_metrics(y),new_emitted=int(added.sum()),new_correct=int((added&(y[:,10]<=22.5)).sum()),new_wrong=int((added&(y[:,10]>22.5)).sum()),
                    new_correct_fraction=float((y[added,10]<=22.5).mean()) if added.any() else None,
                    # Bilinear samples can combine newly nonzero neighboring pixels;
                    # whole-pixel old acceptance is the preservation invariant above.
                    previously_emitted_now_below_threshold=int((ok&~nk).sum()))
    bins={f'{lo:g}_to_{hi:g}':local_pair((a[:,3]>=lo)&(a[:,3]<hi)) for lo,hi in [(0,1),(1,2),(2,4),(4,1e9)]}
    result=dict(case=c,heading=metrics,common_valid_frames=len(common),common_valid_mae_deg=common_error,
       all_frame_static_false_publications={b:sum(r['bearing_valid'] for r in rows) for b,rows in [('old',oldrows),('rescue',newrows)]} if c['static'] else None,
       local=local_pair(np.ones(len(a),bool)),displacement_bins=bins,
       preservation=dict(old_vectors_max_delta=delta,old_accepted_vectors_max_delta=retained_delta,frozen_reliability_max_delta=confidence_delta,old_accepted_pixels=int(accepted.sum()),
          old_accepted_removed_pixels=int(np.sum(accepted&(np.linalg.norm(new,axis=1)==0)))),
       added_pixels_all_frames=int(add.sum()),added_pixels_stable=int(add[20:].sum()),
       score_time='fixed V1 delay4 for local GT, frames20+; heading at same original frame; no fitted alignment',
       GT_use='scoring only; inference was completed before loading local GT')
    for arr in [old,legacy,new,pc,pn,add]:arr._mmap.close()
    dump_json(folder/'rescue_metrics.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--reuse-scope',type=Path);p.add_argument('--scenes',nargs='+',choices=['plane','ground','cloud']);p.add_argument('--backend',choices=['numpy','torch'],default='torch');p.add_argument('--device',default='cuda');p.add_argument('--plan-only',action='store_true');args=p.parse_args()
    protocol=load(ROOT/'configs/steady_translation_scope_v01.json');cases=[c for c in protocol['cases'] if c['static'] or c['speed_mps']==3]
    if args.scenes:cases=[c for c in cases if c['scene'] in args.scenes]
    frozen={f:file_sha256(ROOT/f) for f in ['configs/readouts/constraint_residual_v01.json','configs/readouts/motion_gate_v01.json','configs/readouts/legacy_reliability_v01.json','configs/readouts/motion_rescue_candidate_v01.json','src/mstd/v1.py','src/mstd/tensor_pipeline.py']}
    source=(args.reuse_scope if args.reuse_scope.is_absolute() else ROOT/args.reuse_scope) if args.reuse_scope else None
    if source:
        prior=load(source/'plan.json');assert all(c in prior['cases'] for c in cases)
        assert prior['backend']==args.backend and prior['device']==args.device,'same backend/device required for exact old-mask audit'
        for c in cases:
            assert (source/c['name']/'monitors/v1/rates.f32').is_file()
            saved=load(source/c['name']/'model_report.json');assert saved['complete'] and saved['frames']==c['frames'] and saved['input']['stimulus_sha256']==c['stimulus_sha256']
    for c in cases:assert file_sha256(ROOT/c['stimulus'])==c['stimulus_sha256']
    plan=dict(cases=cases,reused_scope=source.relative_to(ROOT).as_posix() if source else None,frozen=frozen,backend=args.backend,device=args.device,
       changed_module='only additive motion mask; V1/direction/amplitude recipe/reliability/MSTd frozen',training=False,truth_at_runtime=False,warmup=20,
       criteria=['all previously accepted pixel vectors identical','identical-static additions=0 and false publications=0','local recovered correct vs incorrect reported without GT selection','heading MAE and formal coverage reported together; not automatically promoted'])
    if args.plan_only:print(json.dumps(plan,ensure_ascii=False,indent=2));return
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];token='cuda' if args.device.startswith('cuda') else 'cpu'
    out=ROOT/'experiments/validation'/f'{stamp}__motion_rescue_controls_80x80_f{len(cases)*40:06d}__py_rate_{token}__r01';out.mkdir(parents=True,exist_ok=False);dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'runner_snapshot.py')
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[source.name] if source else [],stimulus_ids=[Path(protocol['manifest']).parent.name],input_paths=[c['stimulus'] for c in cases],input_sha256=file_sha256(out/'plan.json'),notes='Additive rescue frozen before seed13001 evaluation; same-V1 normal-entry pair; old default unchanged; not promoted.')
    summaries=[]
    try:
        for j,c in enumerate(cases):
            print('[case]',j+1,len(cases),c['name'],flush=True)
            baseline=source/c['name'] if source else out/c['name']/'baseline'
            if not source:
                cfg=resolved_cfg('configs/model_constraint_residual_reliable_v01.json',c,args.backend,args.device)
                cfg.update(input=dict(kind='stimulus_dat',path=str(ROOT/c['stimulus'])),output=str(baseline));cfg['monitors']['v1']=True
                simulate(cfg);audit_case(baseline,c,cfg,ArrayOps(args.backend,args.device))
            folder=out/c['name']/'rescue';cfg=resolved_cfg('configs/model_motion_rescue_candidate_v01.json',c,args.backend,args.device)
            cfg.update(input=dict(kind='v1_recording',path=str(baseline/'monitors/v1')),output=str(folder));cfg['layers']['v1']=False;cfg['monitors']['v1']=False;cfg['heading_weighting']['stimulus_path']=str(ROOT/c['stimulus'])
            simulate(cfg);item=audit(baseline,folder,c);summaries.append(item);dump_json(out/'summary.json',summaries)
            print('[result]',c['name'],json.dumps(dict(heading=item['heading'],local=item['local'],preservation=item['preservation'])),flush=True)
        assert all(file_sha256(ROOT/f)==h for f,h in frozen.items());artifact['status']='completed';dump_json(out/'completion.json',dict(complete=True,cases=len(cases),default_promoted=False))
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)
    print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)

if __name__=='__main__':main()
