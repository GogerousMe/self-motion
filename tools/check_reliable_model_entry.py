"""Normal simulate entry vs frozen reliability replay; no new training/stimuli."""
import argparse,sys,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.model import load_model_config
from mstd.simulation import simulate
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from run_residual_entry_controls import load,read_rows,score
from run_mt_spatial_controls import register_run

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backend',choices=['numpy','torch'],default='torch');ap.add_argument('--device',default='cuda');ap.add_argument('--cases',nargs='+');ap.add_argument('--plan-only',action='store_true');args=ap.parse_args()
    source=ROOT/'experiments/validation/20261124_010933_851__residual_entry_mixed_f000520__py_rate_cuda__r01'
    ref=ROOT/'experiments/validation/20261124_102240_802__residual_reliability_mixed_f000520__py_rate_cuda__r01'
    assert load(source/'completion.json')['complete'] and load(ref/'completion.json')['complete']
    cases=load(source/'plan.json')['cases'];known={c['id'] for c in cases}
    if args.cases:
        if set(args.cases)-known or len(set(args.cases))!=len(args.cases):ap.error('unknown or duplicate cases')
        cases=[c for c in cases if c['id'] in args.cases]
    base=load_model_config(ROOT/'configs/model_constraint_residual_reliable_v01.json')
    for c in cases:
        for p in [source/c['id']/'baseline/monitors/v1/metadata.json',ref/c['id']/'reliable_native.jsonl',ROOT/c['stimulus']]:
            if not p.is_file():raise FileNotFoundError(p)
        assert file_sha256(ROOT/c['stimulus'])==c['sha256']
    plan=dict(cases=[c['id'] for c in cases],backend=args.backend,device=args.device,normal_entry=True,recompute_V1=False,recompute_MT=True,training=False,reference=ref.name)
    if args.plan_only:print(json.dumps(plan,indent=2));return
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];token='cuda' if args.device.startswith('cuda') else 'cpu'
    out=ROOT/'experiments/validation'/f'{stamp}__reliable_model_entry_mixed_f{sum(c["frames"] for c in cases):06d}__py_rate_{token}__r01';out.mkdir(parents=True,exist_ok=False);dump_json(out/'plan.json',plan)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[source.name,ref.name],stimulus_ids=[Path(c['stimulus']).parent.name for c in cases],input_paths=[source.relative_to(ROOT).as_posix(),ref.relative_to(ROOT).as_posix()],input_sha256=file_sha256(ref/'summary.json'),notes='Normal model corrected continuous MT + reliable_native integrated; paired against frozen saved weighting replay, no training or spiking migration.')
    summary=[]
    try:
        for c in cases:
            cfg=load_model_config(ROOT/'configs/model_constraint_residual_reliable_v01.json')
            for k in ('model','gate'):cfg['mt_direction_readout'][k+'_path']=str(ROOT/cfg['mt_direction_readout'][k+'_path'])
            cfg['heading_weighting']['model_path']=str(ROOT/cfg['heading_weighting']['model_path']);cfg['heading_weighting']['stimulus_path']=str(ROOT/c['stimulus'])
            cfg.update(backend=args.backend,device=args.device,frame_ms=c['frame_ms'],intrinsics=c['intrinsics'],input=dict(kind='v1_recording',path=str(source/c['id']/'baseline/monitors/v1')),output=str(out/c['id']))
            cfg['layers']['v1']=False;cfg['monitors']['v1']=False
            report=simulate(cfg);assert report['complete'] and report['frames']==c['frames']
            actual=read_rows(out/c['id']/'estimates.jsonl');expected=read_rows(ref/c['id']/'reliable_native.jsonl')
            delta=max(abs(a['candidate_alpha_x_deg']-b['candidate_alpha_x_deg']) for a,b in zip(actual[20:],expected[20:]))
            activity=max(float(np.max(abs(np.asarray(a['activity'])-b['activity']))) for a,b in zip(actual,expected));flags=all(a['bearing_valid']==b['bearing_valid'] for a,b in zip(actual,expected))
            assert flags and delta<.001 and activity<2e-5,dict(case=c['id'],delta=delta,activity=activity,flags=flags)
            truth=None if c['static'] else np.array([r['expected_heading_deg'] for r in read_rows(ROOT/c['truth'])]) if c.get('truth') else np.full(c['frames'],c['expected_heading_deg'])
            item=dict(case=c['id'],passed=True,stable_candidate_max_delta_deg=delta,activity_max_delta=activity,all_valid_flags_identical=flags,stable=score(actual,truth,20,c['static']),all_frames=score(actual,truth,0,c['static']))
            summary.append(item);dump_json(out/'summary.json',summary);print('[entry verified]',c['id'],delta,flush=True)
        artifact['status']='completed';dump_json(out/'completion.json',dict(complete=True,parity_passed=True,cases=len(cases)))
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)
    print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)

if __name__=='__main__':main()
