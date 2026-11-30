"""Frozen complete-sequence V1/direction/MSTd comparison on existing DATs.

No training, new stimuli or local-recovery prerequisite. All actual fields are
computed before GT; two matched GT-direction branches remain diagnostics only.
"""
import sys,time,shutil,argparse
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.constraint_direction_readout import RateConstraints,combine,predict_encoded
from mstd.spatial_direction_readout import v1_features
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.selfmotion import Camera,Motion
from mstd.direction_field_audit import partition
from mstd.learned_readout import predict as old_predict,eight_activity,UNITS
from mstd.motion_validity import scores
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.calibration import file_sha256,inspect_stimulus
from mstd.reliability_replay import reduce_fields,replay
from mstd.readout import heading_readout
from check_learned_heading import load,GATE,model as make_mstd
from localize_ground_error import angular
from run_mt_spatial_controls import register_run
DEFAULT_FIT='20261123_231612__constraint_residual_fit__py_rate_cpu__r01'
SCREEN='experiments/validation/20261123_232105__constraint_residual_screen_80x80_f000031__py_rate_cpu__r01'
CONFIG='experiments/validation/20261123_185218__direction_spectrum_controls__py_rate_cpu__r01/mstd_config.json'
BRANCHES=['baseline','candidate','baseline_gt_defined','candidate_gt_defined']


def summarize(states,heading):
    valid=[s for s in states if s['valid']];errors=[abs(s['alpha_x_deg']-heading) for s in valid] if heading is not None else []
    candidate=[abs(s['candidate_deg']-heading) for s in states] if heading is not None else []
    return dict(frames=len(states),valid_frames=len(valid),valid_fraction=len(valid)/len(states),
        candidate_mae=float(np.mean(candidate)) if candidate else None,
        formal_mae=float(np.mean(errors)) if errors else None,formal_rmse=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        formal_max_error=float(max(errors)) if errors else None,
        formal_within1=sum(e<=1 for e in errors),formal_within3=sum(e<=3 for e in errors),formal_within5=sum(e<=5 for e in errors),
        rejected_by={reason:sum(reason in s['validity'].get('rejected_by',[]) for s in states) for reason in ['evidence','active_fraction','template_score','geometry_excess']},
        mean_geometry_excess=float(np.mean([s['validity']['geometry_excess'] for s in states])),
        constant_zero_mae=abs(heading) if heading is not None else None)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fit',default=DEFAULT_FIT);args=ap.parse_args();started=time.monotonic();fit=ROOT/'experiments/validation'/args.fit;fr=load(fit/'freeze.json')
    assert file_sha256(fit/'models.json')==fr['model_sha256'] and all(file_sha256(ROOT/p)==s for p,s in fr['frozen_sources'].items())
    models=load(fit/'models.json');candidate=models['constraint_residual'];base=candidate['base'];cfg=load(ROOT/CONFIG)
    tests=[r['case'] for r in load(ROOT/SCREEN/'summary.json') if r['case']['kind']=='ground'];assert len(tests)==42
    for c in tests:assert file_sha256(ROOT/c['path'])==c['sha256'] and inspect_stimulus(ROOT/c['path'])['frames']==40
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/f'{stamp}__residual_heading_80x80_f000040__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    plan=dict(fit=args.fit,source_screen=SCREEN,branches=BRANCHES,frame_ms=50,frames_per_case=40,scored_frames=[20,39],v1_center_delay=4,
        cases=42,moving_cases=39,static_cases=3,headings=[-7,0,7],speeds_mps=[1.5,3,6],
        question='Does frozen residual direction improvement transfer to heading? Local50percent recovery is NOT a heading acceptance rule.',
        scope='Continuous research V1/direction/MSTd complete sequence; not default spiking EI or fullSLAM pose/speed evaluation',
        evidence='All actual pixels keep original motion gate and vector norm; no GT actual selection',
        oracle='For each actual branch, replace directions only where GTdefined and preserve its own undefined-region directions; same norm/support/time',
        metrics='Candidate(allframes) and formal(validframes) errors, coverage, same-common-valid errors, constant0, static false publications with/without warmup',
        unchanged_heading_criteria=dict(valid_fraction=.95,gap_to_matched_oracle_deg=1,static_false_publications=0),
        selection='Weights remain exactly frozen; no retraining, threshold change, new stimuli or after-test choice')
    dump_json(out/'plan.json',plan);dump_json(out/'cases.json',tests);shutil.copy2(__file__,out/'source_snapshot.py');dump_json(out/'candidate_model.json',candidate)
    frozen=dict(fr['frozen_sources'])
    for p in [CONFIG,'src/mstd/reliability_replay.py','tools/check_learned_heading.py']:frozen[p]=file_sha256(ROOT/p)
    dump_json(out/'freeze.json',dict(fit_weights_sha256=fr['model_sha256'],candidate_sha256=file_sha256(out/'candidate_model.json'),frozen_sources=frozen))
    net=make_mstd(ArrayOps(),cfg,80,80);effective=load(ROOT/CONFIG);effective['mstd_dynamics']=vars(net.config);dump_json(out/'mstd_config.json',effective)
    camera=Camera();v1=MotionEnergyV1(80,80);solver=RateConstraints();gate=load(ROOT/GATE);summary=[];norm_delta=0.;screen_delta=0.
    for ci,c in enumerate(tests):
        folder=out/f'c{ci:04d}_{c["split"]}';folder.mkdir();case={**c,'run_case_index':ci,'source_screen_name':c['name'],'name':folder.name};dump_json(folder/'case.json',case)
        monitor=folder/'monitors/mt_vectors';monitor.mkdir(parents=True);stream=(monitor/'values.f32').open('xb');v1.reset();reduced=[];local={k:[] for k in ['baseline','candidate']};case_norm=0.
        motion=Motion(mode='static') if c.get('static') else Motion(speed_mps=c['speed'],heading_deg=c['heading']);center_image=None;fields30=None
        try:
            for p,im in iter_stimulus(ROOT/c['path']):
                raw=v1.step(im,p*.05)
                if p==26:center_image=im.copy()
                encoded,h0=combine(raw,base,solver);h1=predict_encoded(candidate,encoded,h0)
                x=v1_features(raw).reshape(-1,420);x28=x[:,:84].reshape(-1,3,28).sum(1);h=old_predict(gate['direction_readout'],x28);a=eight_activity(h);a/=1+a.sum(1,keepdims=True)
                keep=(scores(gate,x28)>gate['threshold'])&(np.linalg.norm(h,axis=1)>1e-12);original=np.moveaxis(((a@UNITS)*keep[:,None]).reshape(80,80,2),-1,0);amp=np.linalg.norm(original,axis=0)
                # Actual candidate and baseline do not consult any truth or image reference.
                actual=[np.moveaxis(v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12),-1,0)*amp[None] for v in [h0,h1]]
                stream.write(np.stack(actual).astype('<f4').tobytes())
                labels=partition(camera,motion,p-4);gt=labels['gt'];truth=np.moveaxis(gt/np.maximum(np.linalg.norm(gt,axis=-1,keepdims=True),1e-12),-1,0)*amp[None]
                oracles=[np.where(labels['defined'][None],truth,f) if p>=5 else f.copy() for f in actual]
                fields=actual+oracles;delta=max(float(abs(np.linalg.norm(f,axis=0)-amp).max()) for f in fields);assert delta<1e-12;case_norm=max(case_norm,delta);reduced.append(reduce_fields(net,fields,[original]*4))
                if p>=20 and labels['defined'].any():
                    for k,h in [('baseline',h0),('candidate',h1)]:local[k].append(angular(h,gt)[labels['defined']])
                if p==30:
                    cached=np.load(ROOT/SCREEN/c['name']/'frame30.npz');screen_delta=max(screen_delta,float(abs(cached['historical8']-h0).max()),float(abs(cached['constraint_residual']-h1).max()),float(abs(cached['amplitude']-amp).max()))
                    fields30=dict(input=center_image,gt=gt,defined=labels['defined'],amplitude=amp,baseline=h0,candidate=h1)
            assert p==39
        finally:stream.close()
        dump_json(monitor/'metadata.json',dict(schema='mstd-vector-series-v1',dtype='float32-le',shape=[40,2,2,80,80],layout='FBCYX',branch_names=['baseline','candidate'],component_names=['image_x_right','image_y_down'],units='dimensionless_direction_times_frozen_evidence',not_units=['Hz','pixels_per_second','vehicle_speed'],frame_ms=50,input_frame_start=0,v1_center_delay_frames=4,stimulus_sha256=c['sha256'],values_sha256=file_sha256(monitor/'values.f32')))
        assert (monitor/'values.f32').stat().st_size==40*2*2*80*80*4
        rows=replay(net,reduced,.05)
        with (folder/'estimates.jsonl').open('x',encoding='utf-8') as f:
            for p,states in enumerate(rows):
                for j,state in enumerate(states):
                    instantaneous_winner=int(np.argmax(reduced[p]['scores'][j]));instant=heading_readout(reduced[p]['scores'][j],net.centers,net.spec,instantaneous_winner,True,net.readout_config)
                    state['instantaneous_candidate_deg']=instant['alpha_x_deg']
                import json
                f.write(json.dumps(dict(frame=p,input_time_s=p*.05,center_frame=p-4,center_time_s=(p-4)*.05,available_time_s=(p+1)*.05,warmup=p<20,gt_heading_deg=c['heading'],branches=dict(zip(BRANCHES,states))))+'\n')
        np.savez_compressed(folder/'frame30.npz',**fields30)
        result=dict(case=case,stable={k:summarize([r[j] for r in rows[20:]],c['heading']) for j,k in enumerate(BRANCHES)},
            all_frames={k:summarize([r[j] for r in rows],c['heading']) for j,k in enumerate(BRANCHES)},
            local_mae={k:float(np.concatenate(v).mean()) if v else None for k,v in local.items()},amplitude_max_delta=case_norm)
        summary.append(result);dump_json(out/'summary_partial.json',summary);norm_delta=max(norm_delta,case_norm)
        print('[heading sequence]',ci+1,'/',len(tests),'seed',c['seed'],'GT',c['heading'],'valid',result['stable']['baseline']['valid_frames'],'->',result['stable']['candidate']['valid_frames'],flush=True)
    assert norm_delta<1e-12 and screen_delta<1e-10 and all(file_sha256(ROOT/p)==s for p,s in frozen.items()) and file_sha256(fit/'models.json')==fr['model_sha256']
    dump_json(out/'summary.json',summary);dump_json(out/'verification.json',dict(input_hashes_checked=42,frozen_weights_and_sources=True,amplitude_max_delta=norm_delta,single_frame_screen_reproduction_delta=screen_delta,no_gt_actual_selection=True))
    dump_json(out/'completion.json',dict(complete=True,cases=len(tests),processed_frames=1680,scored_moving_frames=780,scored_static_frames=60,wall_seconds=time.monotonic()-started,trained=False))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[args.fit,Path(SCREEN).name],stimulus_ids=load(ROOT/SCREEN/'artifact.json')['stimulus_ids'],input_paths=[c['path'] for c in tests],input_sha256=file_sha256(out/'cases.json'),notes='Frozen complete-sequence baseline/candidate/matched-GT heading comparison, existing42inputs, no new training or thresholds. Reports candidate/formal errors with coverage and zero baseline; continuous research bridge, no default spiking integration.'))
    print('OUTPUT',out,flush=True)


if __name__=='__main__':main()
