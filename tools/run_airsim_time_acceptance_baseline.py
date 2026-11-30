"""Frozen eleven-case time-interface acceptance neural baseline; compensation evaluated separately after recording."""
import argparse,csv,json,shutil,sys
from pathlib import Path
from copy import deepcopy
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mstd.model import load_model_config
from mstd.simulation import simulate
from mstd.calibration import file_sha256,inspect_stimulus
from mstd.v1_recording import dump_json
PROFILE='configs/model_constraint_residual_reliable_v01.json'
PROFILE_SHA='8546a152fd46a00aeee3e164b0ea31b4d4fe81ba5a585fdd22d2c16bb24ebbd8'
CASES=['static_h000', 'translation_hm009', 'translation_hp009', 'rotation_smooth_left', 'rotation_linear_right', 'mixed_hm006_yp065', 'mixed_hp006_ym065', 'mixed_smooth_hm003_right', 'mixed_smooth_hp003_left', 'mixed_linear_hm009_left', 'mixed_linear_hp009_right']
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read_rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def score(rows,truth,phase,warmup=20):
    if len(rows)!=len(truth) or any(r['frame']!=i or t['frame']!=i for i,(r,t) in enumerate(zip(rows,truth))):raise ValueError('estimate/truth frames mismatch')
    selected=rows[warmup:];valid=[r for r in selected if r['bearing_valid']]
    if not selected:raise ValueError('no stable frames')
    result=dict(frames=len(selected),valid_frames=len(valid),valid_fraction=len(valid)/len(selected))
    if phase in ['static','rotation']:
        if any(t['expected_heading_deg'] is not None for t in truth):raise ValueError('No-translation heading must remain null')
        result.update(translation_heading_defined=False,false_publications_stable=len(valid),false_publications_all=sum(r['bearing_valid'] for r in rows),center_candidate_mae_deg=None,current_candidate_mae_deg=None)
        return result
    if phase not in ['translation','translation_rotation']:raise ValueError('Unknown phase')
    gt=np.array([t['expected_heading_deg'] for t in truth],dtype=float)
    if not np.isfinite(gt).all():raise ValueError('moving heading missing')
    result['translation_heading_defined']=True
    for label,delay in [('center',4),('current',0)]:
        errors=[abs(r['candidate_alpha_x_deg']-gt[max(0,r['frame']-delay)]) for r in selected]
        formal=[abs(r['alpha_x_deg']-gt[max(0,r['frame']-delay)]) for r in valid]
        if not np.isfinite(errors).all() or not np.isfinite(formal).all():raise ValueError('nonfinite prediction')
        result.update({label+'_candidate_mae_deg':float(np.mean(errors)),label+'_candidate_p95_deg':float(np.percentile(errors,95)),label+'_candidate_max_deg':float(np.max(errors)),label+'_formal_mae_deg':float(np.mean(formal)) if formal else None,label+'_formal_p95_deg':float(np.percentile(formal,95)) if formal else None,label+'_constant_zero_mae_deg':float(np.mean([abs(gt[max(0,r['frame']-delay)]) for r in selected]))})
    return result


def register(out,artifact):
    dump_json(out/'artifact.json',artifact);index=ROOT/'experiments/registry.csv'
    keys=['id','kind','path','legacy_path','status','parent_run_ids','stimulus_ids','notes']
    exists=index.exists()
    if exists:
        with index.open(encoding='utf-8-sig',newline='') as f:keys=csv.DictReader(f).fieldnames
    with index.open('a',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,keys)
        if not exists:w.writeheader()
        w.writerow(dict(id=artifact['id'],kind=artifact['kind'],path=out.relative_to(ROOT).as_posix(),legacy_path='',status=artifact['status'],parent_run_ids=';'.join(artifact['parent_run_ids']),stimulus_ids=';'.join(artifact['stimulus_ids']),notes=artifact['notes']))

def write_summary(out,summary,smoke):
    dump_json(out/'summary.json',summary)
    lines=['# AirSim frozen rotation controls','', 'No model/weight/threshold changes. Warmup20; all80 candidates scored. Center=p-4 GT; current=p GT; availability retained. Pure rotation has undefined translation heading.', '', '| Case | Center candidate MAE | Current candidate MAE | Center formal MAE | Valid | False publications stable/all |','|---|---:|---:|---:|---|---|']
    fmt=lambda x:'--' if x is None else f'{x:.3f}'
    for s in summary:
        m=s['metrics']
        if not m:continue
        formal=m.get('center_formal_mae_deg');false='--' if m['translation_heading_defined'] else f"{m['false_publications_stable']}/{m['false_publications_all']}"
        lines.append(f"| {s['case']} | {fmt(m['center_candidate_mae_deg'])} | {fmt(m['current_candidate_mae_deg'])} | {fmt(formal)} | {m['valid_frames']}/{m['frames']} | {false} |")
    if smoke:lines+=['','SMOKE ONLY: no heading scoring or acceptance.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resolution',choices=['320x96'],default='320x96');p.add_argument('--backend',choices=['torch','numpy'],default='torch');p.add_argument('--device',default='cuda');p.add_argument('--cases',nargs='+',choices=CASES,default=CASES);p.add_argument('--plan-only',action='store_true');p.add_argument('--smoke-frames',type=int);args=p.parse_args()
    if args.smoke_frames is not None and not 1<=args.smoke_frames<=10:p.error('smoke frames must be1..10; official run omits this option')
    if args.backend=='numpy' and args.device!='cpu':p.error('numpy requires --device cpu')
    road_token='090_time_acceptance'
    profile=ROOT/PROFILE
    if file_sha256(profile)!=PROFILE_SHA:raise ValueError('baseline config changed; synchronize frozen original profile, do not use failed candidates')
    cfg=load_model_config(profile);frozen={PROFILE:PROFILE_SHA}
    for section,key,prefix in [('mt_direction_readout','model','model'),('mt_direction_readout','gate','gate'),('heading_weighting','model','model')]:
        value=cfg[section];path=ROOT/value[key+'_path'];digest=value[prefix+'_sha256']
        if file_sha256(path)!=digest:raise ValueError('frozen weight checksum mismatch: '+str(path))
        frozen[path.relative_to(ROOT).as_posix()]=digest;value[key+'_path']=str(path)
    bundle=ROOT/f'input/stimuli/selfmotion/airsimnh_road{road_token}__{args.resolution}__f000100__dt104ms__gray_resize__v01';manifest=load(bundle/'manifest.json');camera=load(bundle/'intrinsics.json')
    if manifest['frame_ms']!=104 or manifest['frames_per_condition']!=100 or camera!=manifest['intrinsics']:raise ValueError('AirSim timing/intrinsics mismatch')
    if manifest.get('schema')!='airsim-time-acceptance-stimulus-suite-v1' or manifest['evaluation']['center_delay_frames']!=4:raise ValueError('Rotation manifest/center mismatch')
    contract=manifest['frozen_contract']
    for group in ['neural_files','neural_source_sha256']:
        for relative,digest in contract[group].items():
            if file_sha256(ROOT/relative)!=digest:raise ValueError('Holdout frozen neural contract mismatch: '+relative)
    conditions=[c for c in manifest['conditions'] if c['name'] in args.cases]
    if len(conditions)!=len(set(args.cases)):raise ValueError('manifest case mismatch')
    for c in conditions:
        path=bundle/c['dat'];info=inspect_stimulus(path)
        if file_sha256(path)!=c['sha256'] or any(info[k]!=c[k] for k in ['frames','width','height']):raise ValueError('stimulus mismatch '+c['name'])
        if not (bundle/c['truth']).is_file() or file_sha256(bundle/c['truth'])!=c['truth_sha256']:raise ValueError('scoring truth checksum mismatch')
    hashes={str(p.relative_to(ROOT)):file_sha256(p) for p in sorted((ROOT/'src/mstd').glob('*.py'))}
    plan=dict(holdout_frozen_contract=contract,observer_adapter_files_recorded_for_later_local_eval=True,translation_speed_kmh=30.,center_delay_frames=4,profile=PROFILE,frozen_weights=frozen,source_hashes=hashes,bundle=bundle.relative_to(ROOT).as_posix(),manifest_sha256=file_sha256(bundle/'manifest.json'),intrinsics=camera,frame_ms=104,warmup_frames=20,cases=conditions,backend=args.backend,device=args.device,smoke_frames=args.smoke_frames,training=False,GT_inference=False,record_V1=True,V1_size_GB=sum(c['width']*c['height']*84*(args.smoke_frames or 100)*4 for c in conditions)/1e9)
    if args.plan_only:print(json.dumps(plan,ensure_ascii=False,indent=2));return
    import cv2
    if args.backend=='torch':
        import torch
        torch.set_num_threads(1)
        if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    free=shutil.disk_usage(ROOT).free;required=int(plan['V1_size_GB']*1e9*1.6)+500_000_000
    if free<required:raise RuntimeError(f'insufficient disk: need about{required/1e9:.1f}GB incl monitors')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];token='cuda' if args.device.startswith('cuda') else 'cpu';frames=len(conditions)*(args.smoke_frames or 100);out=ROOT/('experiments/scratch' if args.smoke_frames else 'experiments/validation')/f'{stamp}__airsim_road{road_token}_baseline_{args.resolution}_f{frames:06d}__py_rate_{token}__r01';out.mkdir(parents=True,exist_ok=False);dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'runner_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='smoke_test' if args.smoke_frames else 'validation',status='running',parent_run_ids=[Path(manifest['source_capture']).name],stimulus_ids=[c['stimulus_id'] for c in conditions],input_paths=[str((bundle/c['dat']).relative_to(ROOT)) for c in conditions],input_sha256=plan['manifest_sha256'],notes='Frozen new-motion holdout neural baseline: no training; no observer or compensation activated in this recording; signed yaw/time-varying translation GT for offline scoring only; no model access to motion labels or truth; local flow GT uncertified.');dump_json(out/'artifact.json',artifact);summary=[]
    try:
        for i,c in enumerate(conditions):
            current=deepcopy(cfg);folder=out/c['name'];current.update(input=dict(kind='stimulus_dat',path=str(bundle/c['dat'])),output=str(folder),backend=args.backend,device=args.device,frame_ms=104,intrinsics=camera,max_frames=args.smoke_frames,progress_every=10)
            print('[case]',i+1,len(conditions),c['name'],flush=True);report=simulate(current);rows=read_rows(folder/'estimates.jsonl');metrics=None
            if not args.smoke_frames:metrics=score(rows,read_rows(bundle/c['truth']),c['phase'])
            summary.append(dict(case=c['name'],complete=report['complete'],frames=report['frames'],metrics=metrics));write_summary(out,summary,args.smoke_frames);print('[done]',c['name'],metrics,flush=True)
        assert all(file_sha256(ROOT/f)==h for f,h in {**frozen,**hashes}.items());dump_json(out/'completion.json',dict(complete=True,cases=len(conditions),smoke_only=bool(args.smoke_frames),model_accuracy_passed=None));artifact['status']='completed'
    except BaseException:artifact['status']='failed';raise
    finally:register(out,artifact)
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)
if __name__=='__main__':main()
