"""Frozen AirSim image baseline; portable, no AirSim server/client required."""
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
CASES=['static_p000','heading_m015','heading_m007','heading_p000','heading_p007','heading_p015']
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read_rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def score(rows,truth,static,warmup=20):
    if len(rows)!=len(truth) or any(r['frame']!=i or t['frame']!=i for i,(r,t) in enumerate(zip(rows,truth))):raise ValueError('estimate/truth frames mismatch')
    selected=rows[warmup:];valid=[r for r in selected if r['bearing_valid']]
    if not selected:raise ValueError('no stable evaluation frames')
    result=dict(frames=len(selected),valid_frames=len(valid),valid_fraction=len(valid)/len(selected))
    if static:
        if any(t['expected_heading_deg'] is not None for t in truth):raise ValueError('static heading must remain null')
        result.update(static_false_publications=len(valid),static_false_publications_all=sum(r['bearing_valid'] for r in rows),candidate_mae_deg=None,formal_mae_deg=None,constant_zero_mae_deg=None);return result
    gt=np.array([t['expected_heading_deg'] for t in truth],dtype=float)
    if not np.isfinite(gt).all():raise ValueError('moving heading undefined')
    errors=[abs(r['candidate_alpha_x_deg']-gt[r['frame']]) for r in selected]
    formal=[abs(r['alpha_x_deg']-gt[r['frame']]) for r in valid]
    result.update(candidate_mae_deg=float(np.mean(errors)),candidate_p95_deg=float(np.percentile(errors,95)),formal_mae_deg=float(np.mean(formal)) if formal else None,formal_p95_deg=float(np.percentile(formal,95)) if formal else None,constant_zero_mae_deg=float(np.mean(np.abs(gt[warmup:]))),candidate_delay4_mae_deg=float(np.mean([abs(r['candidate_alpha_x_deg']-gt[max(0,r['frame']-4)]) for r in selected])))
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
    lines=['# AirSim冻结主基线','', '主模型：方向修正+原可靠性+原硬门控；连续MT，无重新训练。V1/MSTd可在CUDA，学习方向读出和可靠性在NumPy CPU。',
        '输入104ms名义间隔；航向为相机坐标平移方向，段内相机朝向固定。局部光流GT尚未认证；MT局部方向不能用本表角误差代替验证。',
        '固定前20帧预热、后80帧评分。正式无效帧不当0°。含全部候选误差、正式误差与有效率、恒0°参照；静止只统计误发布，包括预热另计。', '',
        '| 条件 | 候选MAE | 正式MAE | 正式有效 | 恒0°MAE | 静止全帧误发布 |','|---|---:|---:|---|---:|---:|']
    fmt=lambda v:'—' if v is None else f'{v:.3f}°'
    for s in summary:
        m=s['metrics']
        if m:lines.append(f'| {s["case"]} | {fmt(m["candidate_mae_deg"])} | {fmt(m["formal_mae_deg"])} | {m["valid_frames"]}/{m["frames"]} | {fmt(m["constant_zero_mae_deg"])} | {m.get("static_false_publications_all","—")} |')
    if smoke:lines+=['','此目录仅短入口冒烟检查，不进行航向评分，不是正式600帧测试。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--road',choices=['180','090'],default='180');p.add_argument('--speed-kmh',type=float,choices=[10.8,30.],default=10.8);p.add_argument('--resolution',choices=['320x96','160x48'],default='320x96');p.add_argument('--backend',choices=['torch','numpy'],default='torch');p.add_argument('--device',default='cuda');p.add_argument('--cases',nargs='+',choices=CASES,default=CASES);p.add_argument('--plan-only',action='store_true');p.add_argument('--smoke-frames',type=int);args=p.parse_args()
    if args.smoke_frames is not None and not 1<=args.smoke_frames<=10:p.error('smoke frames must be1..10; official run omits this option')
    if args.backend=='numpy' and args.device!='cpu':p.error('numpy requires --device cpu')
    road_token=args.road+('_s30kmh' if args.speed_kmh==30. else '')
    profile=ROOT/PROFILE
    if file_sha256(profile)!=PROFILE_SHA:raise ValueError('baseline config changed; synchronize frozen original profile, do not use failed candidates')
    cfg=load_model_config(profile);frozen={PROFILE:PROFILE_SHA}
    for section,key,prefix in [('mt_direction_readout','model','model'),('mt_direction_readout','gate','gate'),('heading_weighting','model','model')]:
        value=cfg[section];path=ROOT/value[key+'_path'];digest=value[prefix+'_sha256']
        if file_sha256(path)!=digest:raise ValueError('frozen weight checksum mismatch: '+str(path))
        frozen[path.relative_to(ROOT).as_posix()]=digest;value[key+'_path']=str(path)
    bundle=ROOT/f'input/stimuli/selfmotion/airsimnh_road{road_token}__{args.resolution}__f000100__dt104ms__gray_resize__v01';manifest=load(bundle/'manifest.json');camera=load(bundle/'intrinsics.json')
    if manifest['frame_ms']!=104 or manifest['frames_per_condition']!=100 or camera!=manifest['intrinsics']:raise ValueError('AirSim timing/intrinsics mismatch')
    if args.speed_kmh==30. and (manifest.get('route_id')!=f'airsimnh_road{road_token}' or not np.isclose(manifest.get('nominal_speed_mps',-1),30/3.6,rtol=0,atol=1e-9)):raise ValueError('30km/h manifest identity/speed mismatch')
    conditions=[c for c in manifest['conditions'] if c['name'] in args.cases]
    if len(conditions)!=len(set(args.cases)):raise ValueError('manifest case mismatch')
    for c in conditions:
        path=bundle/c['dat'];info=inspect_stimulus(path)
        if file_sha256(path)!=c['sha256'] or any(info[k]!=c[k] for k in ['frames','width','height']):raise ValueError('stimulus mismatch '+c['name'])
        if not (bundle/c['truth']).is_file():raise FileNotFoundError('missing scoring truth')
    hashes={str(p.relative_to(ROOT)):file_sha256(p) for p in sorted((ROOT/'src/mstd').glob('*.py'))}
    plan=dict(nominal_speed_kmh=args.speed_kmh,profile=PROFILE,frozen_weights=frozen,source_hashes=hashes,bundle=bundle.relative_to(ROOT).as_posix(),manifest_sha256=file_sha256(bundle/'manifest.json'),intrinsics=camera,frame_ms=104,warmup_frames=20,cases=conditions,backend=args.backend,device=args.device,smoke_frames=args.smoke_frames,training=False,GT_inference=False,record_V1=True,V1_size_GB=sum(c['width']*c['height']*84*(args.smoke_frames or 100)*4 for c in conditions)/1e9)
    if args.plan_only:print(json.dumps(plan,ensure_ascii=False,indent=2));return
    import cv2
    if args.backend=='torch':
        import torch
        torch.set_num_threads(1)
        if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    free=shutil.disk_usage(ROOT).free;required=int(plan['V1_size_GB']*1e9*1.6)+500_000_000
    if free<required:raise RuntimeError(f'insufficient disk: need about{required/1e9:.1f}GB incl monitors')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];token='cuda' if args.device.startswith('cuda') else 'cpu';frames=len(conditions)*(args.smoke_frames or 100);out=ROOT/('experiments/scratch' if args.smoke_frames else 'experiments/validation')/f'{stamp}__airsim_road{road_token}_baseline_{args.resolution}_f{frames:06d}__py_rate_{token}__r01';out.mkdir(parents=True,exist_ok=False);dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'runner_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='smoke_test' if args.smoke_frames else 'validation',status='running',parent_run_ids=[Path(manifest['source_capture']).name],stimulus_ids=[c['stimulus_id'] for c in conditions],input_paths=[str((bundle/c['dat']).relative_to(ROOT)) for c in conditions],input_sha256=plan['manifest_sha256'],notes='Frozen original learned continuous baseline, no training; pose GT offline scoring only; local flow GT uncertified.');dump_json(out/'artifact.json',artifact);summary=[]
    try:
        for i,c in enumerate(conditions):
            current=deepcopy(cfg);folder=out/c['name'];current.update(input=dict(kind='stimulus_dat',path=str(bundle/c['dat'])),output=str(folder),backend=args.backend,device=args.device,frame_ms=104,intrinsics=camera,max_frames=args.smoke_frames,progress_every=10)
            print('[case]',i+1,len(conditions),c['name'],flush=True);report=simulate(current);rows=read_rows(folder/'estimates.jsonl');metrics=None
            if not args.smoke_frames:metrics=score(rows,read_rows(bundle/c['truth']),c['phase']=='static')
            summary.append(dict(case=c['name'],complete=report['complete'],frames=report['frames'],metrics=metrics));write_summary(out,summary,args.smoke_frames);print('[done]',c['name'],metrics,flush=True)
        assert all(file_sha256(ROOT/f)==h for f,h in {**frozen,**hashes}.items());dump_json(out/'completion.json',dict(complete=True,cases=len(conditions),smoke_only=bool(args.smoke_frames),model_accuracy_passed=None));artifact['status']='completed'
    except BaseException:artifact['status']='failed';raise
    finally:register(out,artifact)
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)
if __name__=='__main__':main()
