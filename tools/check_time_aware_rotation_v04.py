"""Synthetic and full AirSim DEVELOPMENT regression; not independent acceptance."""
import csv,json,sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter,defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from prototypes.time_aware_rotation_v04 import estimate_at,symmetric_rotation_pixels
from prototypes.time_aware_rotation_v02 import estimate_at as old_estimate
from prototypes.rotation_constrained_mt_v02 import image_displacement
from diagnostic_rotation_adapter import compensate
from collect_airsim_time_acceptance import schedule
from time_interface_acceptance import load,verify_freeze,paired_case,PROTOCOL
from run_rotation_constrained_mt import mst_model,step
from analyze_airsim_baseline import array
from run_airsim_rotation_baseline import read_rows
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def synthetic(cfg):
    groups=defaultdict(list)
    for shape in ['linear','smoothstep']:
      for motion in ['start','reverse','stop','steady']:
       for length in [9,17]:
        end=22+length
        for amp in [.8,1.7]:
         a,b={'start':(0,amp),'reverse':(amp,-amp),'stop':(amp,0),'steady':(amp,amp)}[motion];spec=dict(profile='waveform',knots_frames=[0,22,end,80],rates_deg_s=[a,a,b,b],ramp_shape=shape);angle=lambda f:schedule({},spec,f,104)[1]
         for noise in [0,.05,.12]:
          for seed in ([0] if noise==0 else range(4)):
           perturb=np.random.default_rng(84000+seed).normal(0,noise,81)
           for gap,offsets in dict(none=[],ramp_end=[-1,0],after_end=[1,2],later=[4,5],long=list(range(-1,9))).items():
            rows=[dict(frame=i,valid=i>=4 and i not in [end+d for d in offsets],yaw_rate_deg_s=(angle(i)-angle(i-4))/.416+perturb[i],jackknife_span_deg=.04,method='essential') for i in range(81)]
            for i in range(end,end+12):
             c=i-4;truth=(angle(c+1)-angle(c-1))/.208;new=estimate_at(rows,i,c,cfg);old=old_estimate(rows,i,c,cfg)
             groups[(motion,noise,gap)].append(dict(old_valid=old['valid'],new_valid=new['valid'],state=new['state'],old_error=abs(old['yaw_rate_deg_s']-truth) if old['valid'] else None,new_error=abs(new['yaw_rate_deg_s']-truth) if new['valid'] else None))
    result=[]
    for key,rows in groups.items():
        valid=[r for r in rows if r['new_valid']];old=[r for r in rows if r['old_valid']];pair=[r for r in valid if r['old_valid']]
        mean=lambda rs,k:float(np.mean([r[k] for r in rs])) if rs else None
        result.append(dict(motion=key[0],noise=key[1],gap=key[2],frames=len(rows),old_valid=len(old),new_valid=len(valid),states=dict(Counter(r['state'] for r in rows)),old_valid_mae=mean(old,'old_error'),new_valid_mae=mean(valid,'new_error'),paired_old_mae=mean(pair,'old_error'),paired_new_mae=mean(pair,'new_error')))
    return result

def main():
    import cv2;cv2.setNumThreads(1)
    verify_freeze();parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT);pp=load(parent/'plan.json');run=ROOT/pp['neural_run'];plan=load(run/'plan.json');bundle=ROOT/plan['bundle'];manifest=load(bundle/'manifest.json');specs={c['name']:c for c in manifest['motion_config']['cases']};cfg=load(ROOT/'configs/prototypes/time_aware_rotation_v04.json');base=load(ROOT/'configs/prototypes/rotation_constrained_mt_v02.json');protocol=load(ROOT/PROTOCOL)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__time_aware_rotation_v04_development__numpy_cpu__r01');out.mkdir(exist_ok=False)
    files=['tools/prototypes/time_aware_rotation_v04.py','configs/prototypes/time_aware_rotation_v04.json','tools/check_time_aware_rotation_v04.py','tests/test_time_aware_rotation_v04.py']
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name,run.name],stimulus_ids=[c['stimulus_id'] for c in plan['cases']],input_paths=[parent.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'per_condition.json'),notes='V04 development regression, not independent acceptance. Saved observers and neural responses, same gates, unavailable rotation falls back original MT. Compare v02/v04 all frames, including fallback.')
    (out/'plan.json').write_text(json.dumps(dict(development_only=True,config=cfg,files_sha256={f:file_sha256(ROOT/f) for f in files},parent=parent.relative_to(ROOT).as_posix(),synthetic='same mechanism grid plus 10 missing endpoints; no parameter search'),indent=2),encoding='utf-8')
    for f in files:shutil.copy2(ROOT/f,out/Path(f).name)
    results=[]
    try:
        synth=synthetic(cfg);(out/'synthetic.json').write_text(json.dumps(synth,indent=2),encoding='utf-8');print('SYNTHETIC COMPLETE',flush=True)
        for c in plan['cases']:
            name=c['name'];obs=load(parent/(name+'__estimated_observations.json'));whitelist=[{k:r[k] for k in ['frame','valid','yaw_rate_deg_s','duration_s','jackknife_span_deg','method'] if k in r} for r in obs];folder=run/name;mc=load(folder/'model_config.json');model=mst_model(320,96,plan['intrinsics'],mc);old=read_rows(folder/'estimates.jsonl');truth=read_rows(bundle/c['truth']);v=array(folder,'mt_vectors');prob=array(folder,'heading_weighting_confidence');dat=np.memmap(bundle/c['dat'],dtype='u1',offset=25,mode='r',shape=(100,96,320));rows=[];diags=[];cache={}
            try:
                for i in range(100):
                    center=max(0,i-4)
                    if center not in cache:
                        f,fm=image_displacement(np.array(dat[center]),np.array(dat[center+1]),base);b,bm=image_displacement(np.array(dat[center]),np.array(dat[center-1]),base) if center else (-f,fm);cache[center]=((f-b)/2,fm&bm)
                    flow,mask=cache[center];o=estimate_at(whitelist,i,center,cfg);rot=symmetric_rotation_pixels(320,96,plan['intrinsics'],o,104) if o['valid'] else None;vector,d=compensate(v[i],prob[i],flow,mask,plan['intrinsics'],o,base,rotation_pixels=rot);rows.append(step(model,vector,prob[i],old[i]['mt_evidence'],v[i],i,d['rotation_dominant']));diags.append(dict(frame=i,observation=o,adapter=d))
            finally:v._mmap.close();prob._mmap.close();dat._mmap.close()
            for suffix,value in [('candidate',rows),('diagnostics',diags)]: (out/(name+'__'+suffix+'.json')).write_text(json.dumps(value,indent=2),encoding='utf-8')
            result=paired_case(load(parent/(name+'__candidate.json')),rows,truth,specs[name],protocol);result['rotation_states_scored']=dict(Counter(d['observation']['state'] for d in diags[20:]));result['rotation_fallback_scored']=sum(not d['observation']['valid'] for d in diags[20:]);results.append(result);(out/'per_condition.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print('DEVELOPMENT',name,result['passed'],result['rotation_states_scored'],flush=True)
        lines=['# V04三状态时间接口：开发回归','','本轮是开发检查，不能重新称为独立验收。reference列为v02，candidate列为v04；沿用原协议检查线，不修改发布门槛。不可用旋转按原规则回退未补偿MT，回退帧全部计入航向误差和有效率。','','| 条件 | 当前MAE v02→v04 | 中心MAE v02→v04 | 有效帧 v02→v04 | 旋转不可用/80 | 检查通过 |','|---|---|---|---|---|---|']
        for r in results:
            a=r['versions']['reference']['whole'];b=r['versions']['candidate']['whole']
            if r['moving']:lines.append(f"| {r['case']} | {a['current_candidate_mae_deg']:.3f}→{b['current_candidate_mae_deg']:.3f} | {a['center_candidate_mae_deg']:.3f}→{b['center_candidate_mae_deg']:.3f} | {a['valid_frames']}→{b['valid_frames']} | {r['rotation_fallback_scored']} | {r['passed']} |")
            else:lines.append(f"| {r['case']} | 误发布{a['false_publications_all']}→{b['false_publications_all']}/100 | 无定义 | — | {r['rotation_fallback_scored']} | {r['passed']} |")
        lines+=['','## 未通过项目','']+[f"- {r['case']}: "+', '.join(k for k,v in r['checks'].items() if not v) for r in results if not r['passed']]
        (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');verify_freeze();artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,development_only=True,independent_acceptance=False,all_development_checks_passed=all(r['passed'] for r in results))),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
