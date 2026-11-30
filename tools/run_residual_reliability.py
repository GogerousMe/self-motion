"""Frozen legacy reliability transfer onto saved current MT; no V1/MT rerun."""
import argparse,json,sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').exists():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.v1 import ArrayOps
from mstd.v1_recording import raw_info,iter_raw,iter_stimulus,dump_json
from mstd.calibration import file_sha256
from mstd.direction_reliability import observable_fields,confidence
from mstd.tensor_pipeline import TensorMSTd
from mstd.data import V1Spec
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig,heading_readout
from mstd.monitors import ArrayMonitor
from run_residual_entry_controls import load,read_rows,score
from run_mt_spatial_controls import register_run
MODES=('native','equal','reliable_native','reliable_equal')
SOURCE='experiments/validation/20261124_010933_851__residual_entry_mixed_f000520__py_rate_cuda__r01'


def vote_fields(field,probability):
    """Weights alter vote strength only; zero support stays zero everywhere."""
    v=np.asarray(field,dtype=float);p=np.asarray(probability,dtype=float)
    if v.ndim!=3 or v.shape[0]!=2 or p.shape!=v.shape[1:] or not np.isfinite(v).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('finite 2HW vectors and HW probabilities [0,1] required')
    norm=np.linalg.norm(v,axis=0);unit=np.divide(v,norm[None],out=np.zeros_like(v),where=norm[None]>1e-12)
    return dict(native=v,equal=unit,reliable_native=v*p[None],reliable_equal=unit*p[None])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',default=SOURCE)
    ap.add_argument('--cases',nargs='+');ap.add_argument('--backend',choices=['numpy','torch'],default='torch');ap.add_argument('--device',default='cuda');ap.add_argument('--plan-only',action='store_true')
    args=ap.parse_args();source=Path(args.source);source=source if source.is_absolute() else ROOT/source
    protocol=load(source/'plan.json');completion=load(source/'completion.json');assert completion['complete']
    cases=protocol['cases'];known={c['id'] for c in cases}
    if args.cases:
        if set(args.cases)-known or len(set(args.cases))!=len(args.cases):ap.error('unknown or duplicate cases')
        cases=[c for c in cases if c['id'] in args.cases]
    bundle=load(ROOT/'configs/readouts/legacy_reliability_provenance_v01.json')
    for path,digest in bundle['files'].items():
        if file_sha256(ROOT/path)!=digest:raise ValueError('frozen model/feature checksum changed: '+path)
    checkpoint=load(ROOT/'configs/readouts/legacy_reliability_v01.json');gate=load(ROOT/'configs/readouts/motion_gate_v01.json')
    for c in cases:
        folder=source/c['id'];m=raw_info(folder/'baseline/monitors/v1')
        if m['frames']!=c['frames'] or m['provenance']['stimulus_sha256']!=c['sha256'] or m['provenance']['config']!=gate['feature_signature']['v1_config']:raise ValueError('source V1 mismatch')
        if file_sha256(ROOT/c['stimulus'])!=c['sha256']:raise ValueError('stimulus changed')
        if c.get('truth') and file_sha256(ROOT/c['truth'])!=c['truth_sha256']:raise ValueError('truth changed')
        meta=load(folder/'candidate/monitors/mt_vectors/metadata.json');assert meta['shape']==[c['frames'],2,c['height'],c['width']]
        assert (folder/'candidate/monitors/mt_vectors/values.f32').stat().st_size==int(np.prod(meta['shape']))*4
    plan=dict(source=source.relative_to(ROOT).as_posix(),cases=[c['id'] for c in cases],modes=MODES,backend=args.backend,device=args.device,confidence_device='numpy/cpu',training=False,
        transfer_warning='Legacy confidence predicts old linear direction quality, not calibrated new residual quality. Original feature recipe preserved; exploratory transfer only.',
        historical_selected_application=bundle['historical_selected_application'],templates='unchanged geometric MSTd templates, no new trained heading template',
        input='saved current candidate MT + original saved V1 + image past center p-4, no V1/MT recomputation',
        support='same actual current field for evidence and active support in all modes; no new gate, no GT runtime input',
        metrics='full sequence and predefined stable window, formal/candidate MAE, validity and same-common-valid errors, static false publication, constant0')
    if args.plan_only:print(json.dumps(plan,indent=2,ensure_ascii=False));return
    ops=ArrayOps(args.backend,args.device);stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];token='cuda' if args.device.startswith('cuda') else 'cpu'
    out=ROOT/'experiments/validation'/f'{stamp}__residual_reliability_mixed_f{sum(c["frames"] for c in cases):06d}__py_rate_{token}__r01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'plan.json',plan);dump_json(out/'confidence.json',checkpoint);dump_json(out/'confidence_provenance.json',bundle);shutil.copy2(__file__,out/'runner_snapshot.py')
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[source.name,bundle['study_id']],stimulus_ids=[Path(c['stimulus']).parent.name for c in cases],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'summary.json'),notes='Frozen old confidence transfer onto new saved residual MT; no V1/MT rerun, no GT runtime, unchanged MSTd and support; four voting controls, no auto-promotion.')
    summary=[]
    try:
        for c in cases:
            folder=source/c['id'];current=folder/'candidate';cfg=load(current/'model_config.json');report=load(current/'model_report.json');reference=read_rows(current/'estimates.jsonl')
            w,h=c['width'],c['height'];spec=V1Spec(w,h,tuple(-np.arange(8)*np.pi/4),**cfg['intrinsics'])
            nets={b:TensorMSTd(ops,spec,report['model']['mstd_template_centers_px'],DynamicsConfig(**cfg['mstd_dynamics']),ValidityConfig(**cfg['mstd_validity']),ReadoutConfig(**cfg['mstd_readout'])) for b in MODES}
            target=out/c['id'];target.mkdir();dump_json(target/'case.json',c);dump_json(target/'mstd_config.json',{k:cfg[k] for k in ['intrinsics','mstd_dynamics','mstd_validity','mstd_readout']})
            field=np.memmap(current/'monitors/mt_vectors/values.f32',dtype='<f4',mode='r',shape=(c['frames'],2,h,w));images=[im for _,im in iter_stimulus(ROOT/c['stimulus'])]
            recording=folder/'baseline/monitors/v1';rawhash=file_sha256(recording/'rates.f32');assert rawhash==load(current/'artifact.json')['v1_recording_sha256']
            monitor=ArrayMonitor(target/'confidence',(h,w),'YX','probability of legacy direction accuracy',dict(feature_image_delay_frames=4,not_calibrated_for_new_head=True));rows={b:[] for b in MODES};parity=dict(valid_flags_identical=True,activity_max_delta=0.,stable_candidate_max_delta_deg=0.)
            streams={b:(target/(b+'.jsonl')).open('x',encoding='utf-8') for b in MODES}
            try:
                for i,raw in enumerate(iter_raw(recording)):
                    features,_,_=observable_fields(raw,images[max(0,i-4)],gate);prob=confidence(checkpoint,features);monitor.append(prob,i,i*c['frame_ms']/1000)
                    actual=np.asarray(field[i]);votes=vote_fields(actual,prob);support=ops.array(actual);evidence=reference[i]['mt_evidence']
                    assert abs(evidence-float(np.linalg.norm(actual,axis=0).mean()))<2e-6
                    for b in MODES:
                        s=nets[b].step(dict(vectors=ops.array(votes[b]),support_vectors=support,evidence=evidence),c['frame_ms']/1000)
                        candidate=heading_readout(s['activity'],nets[b].centers,spec,s['winner_index'],True,nets[b].readout_config)
                        s.update(frame=i,candidate_alpha_x_deg=candidate['alpha_x_deg'],input_timestamp_s=i*c['frame_ms']/1000)
                        rows[b].append(s);streams[b].write(json.dumps(s,allow_nan=False)+'\n')
                    native=rows['native'][-1];parity['valid_flags_identical']&=native['bearing_valid']==reference[i]['bearing_valid'];parity['activity_max_delta']=max(parity['activity_max_delta'],float(np.max(abs(np.asarray(native['activity'])-reference[i]['activity']))))
                    if i>=c['warmup_frames']:parity['stable_candidate_max_delta_deg']=max(parity['stable_candidate_max_delta_deg'],abs(native['candidate_alpha_x_deg']-reference[i]['candidate_alpha_x_deg']))
                    if (i+1)%20==0:print('[reweight]',c['id'],i+1,'/',c['frames'],flush=True)
            finally:
                for f in streams.values():f.close()
                monitor.close(len(rows['native'])==c['frames']);field._mmap.close()
            if not parity['valid_flags_identical'] or parity['activity_max_delta']>2e-5 or parity['stable_candidate_max_delta_deg']>.001:raise AssertionError('native reference not reproduced: '+str(parity))
            # Truth is accessed for scoring only after all actual branches finish.
            truth=None if c['static'] else np.array([t['expected_heading_deg'] for t in read_rows(ROOT/c['truth'])]) if 'truth' in c else np.full(c['frames'],c['expected_heading_deg'])
            metrics={b:score(v,truth,c['warmup_frames'],c['static']) for b,v in rows.items()};all_metrics={b:score(v,truth,0,c['static']) for b,v in rows.items()};paired={}
            for b in MODES[1:]:
                common=[i for i in range(c['warmup_frames'],c['frames']) if rows['native'][i]['bearing_valid'] and rows[b][i]['bearing_valid']]
                paired[b]=dict(common_valid=len(common),native_mae=float(np.mean([abs(rows['native'][i]['alpha_x_deg']-truth[i]) for i in common])) if common and truth is not None else None,weighted_mae=float(np.mean([abs(rows[b][i]['alpha_x_deg']-truth[i]) for i in common])) if common and truth is not None else None)
            item=dict(case=c['id'],static=c['static'],stable=metrics,all_frames=all_metrics,paired=paired,native_parity=parity,v1_sha256=rawhash,current_mt_sha256=file_sha256(current/'monitors/mt_vectors/values.f32'))
            dump_json(target/'metrics.json',item);summary.append(item);dump_json(out/'summary.json',summary)
            lines=['# 冻结旧可靠性权重迁移至新版MT','',plan['transfer_warning'],'', '| Case | Voting | Stable candidate MAE | Formal MAE | Valid | Zero MAE |','|---|---|---:|---:|---:|---:|']
            for item in summary:
                for b,m in item['stable'].items():lines.append(f'| {item["case"]} | {b} | {m["candidate_mae_deg"]} | {m["formal_mae_deg"]} | {m["valid_frames"]}/{m["frames"]} | {m["constant_zero_mae_deg"]} |')
            (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        artifact['status']='completed';dump_json(out/'completion.json',dict(complete=True,cases=len(cases),native_parity_passed=True,training=False,models_promoted=False))
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)
    print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
