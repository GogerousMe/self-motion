"""New-stage contract and scoring; truth enters scoring only."""
import json,hashlib,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
FREEZE='configs/prototypes/relative_yaw_freeze_v01.json'
PROTOCOL='configs/prototypes/relative_yaw_acceptance_v01.json'
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify_freeze(runtime=False):
    d=load(ROOT/FREEZE)
    bad=[f for f,h in d['files_sha256'].items() if not (ROOT/f).is_file() or sha(ROOT/f)!=h]
    if bad:raise ValueError('Relative-yaw frozen files changed/missing: '+repr(bad))
    if runtime:
        import cv2
        if np.__version__!=d['runtime']['numpy'] or cv2.__version__!=d['runtime']['opencv']:raise ValueError('Evaluation NumPy/OpenCV versions differ from frozen runtime')
    return d

def validate_plan(cfg,route):
    p=load(ROOT/PROTOCOL)
    if route['frames']!=p['frames'] or route['frame_ms']!=p['frame_ms'] or len(cfg['cases'])!=11:raise ValueError('Fixed eleven cases/100 frames/104ms required')
    if len({c['name'] for c in cfg['cases']})!=11:raise ValueError('Duplicate case names')
    from collect_airsim_time_acceptance import target
    for c in cfg['cases']:
        for i in range(100):
            _,_,heading,rate=target(cfg,c,i,route)
            if not math.isfinite(heading+rate) or abs(heading)>15 or abs(rate)>2:raise ValueError('Outside reviewed view/rate envelope')
        for e in c.get('acceptance_events',[]):
            if e['start_frame']<20 or e['end_frame']+8>100:raise ValueError('Incomplete event window')

def score(intervals,gt_delta,case,fx,protocol):
    # Explicit scoring function; never called from observer or output interface.
    if len(intervals)!=100 or len(gt_delta)!=100:raise ValueError('Complete 100-frame interval sequence required')
    for i,r in enumerate(intervals):
        if r['endpoint_frame']!=i:raise ValueError('Frame order mismatch')
        if r['valid'] and (r['start_frame']!=i-4 or r['end_frame']!=i):raise ValueError('Wrong observer time support')
    w=protocol['whole'];dt=.416
    def metrics(ids):
        ids=list(ids);valid=[i for i in ids if intervals[i]['valid']];errors=[abs(intervals[i]['yaw_delta_deg']-gt_delta[i]) for i in valid];signs=[intervals[i]['yaw_delta_deg']*gt_delta[i]>0 for i in valid if abs(gt_delta[i]/dt)>=w['sign_rate_line_deg_s']]
        return dict(frames=len(ids),valid=len(valid),fraction=len(valid)/len(ids),angle_mae_deg=float(np.mean(errors)) if errors else None,angle_p95_deg=float(np.percentile(errors,95)) if errors else None,rate_mae_deg_s=float(np.mean(errors)/dt) if errors else None,rate_p95_deg_s=float(np.percentile(errors,95)/dt) if errors else None,sign_fraction=float(np.mean(signs)) if signs else None)
    whole=metrics(range(20,100));checks=dict(coverage=whole['fraction']>=w['valid_fraction_min'],whole_errors=whole['rate_mae_deg_s'] is not None and whole['rate_mae_deg_s']<=w['rate_mae_max_deg_s'] and whole['rate_p95_deg_s']<=w['rate_p95_max_deg_s'],sign=whole['sign_fraction'] is None or whole['sign_fraction']>=w['sign_correct_min']);short=[];recovery=[]
    errors={i:None if not intervals[i]['valid'] else abs(intervals[i]['yaw_delta_deg']-gt_delta[i])/dt for i in range(4,100)}
    from time_interface_acceptance import longest_run
    maximum=max((errors[i]*dt for i in range(20,100) if errors[i] is not None),default=None);run=longest_run([errors[i] is not None and errors[i]>protocol['spikes']['rate_error_line_deg_s'] for i in range(20,100)])
    checks['spikes']=maximum is not None and maximum<=math.degrees(math.atan(protocol['spikes']['maximum_native_pixel_angle_error']/fx)) and run<=protocol['spikes']['maximum_consecutive']
    for e in case.get('acceptance_events',[]):
        for anchor in ['start_frame','end_frame']:
            a=e[anchor];m=metrics(range(a,a+8));short.append(dict(event=e['name'],anchor=anchor,frames=[a,a+7],metrics=m))
        origin=e['end_frame'];r=protocol['recovery'];first=next((i for i in range(origin,98) if all(errors[j] is not None and errors[j]<=r['rate_error_max_deg_s'] for j in range(i,i+3))),None);recovery.append(dict(event=e['name'],origin=origin,delay_frames=None if first is None else first-origin))
    checks['short']=all(s['metrics']['fraction']>=protocol['short']['valid_fraction_min'] and s['metrics']['rate_mae_deg_s'] is not None and s['metrics']['rate_mae_deg_s']<=protocol['short']['rate_mae_max_deg_s'] for s in short)
    checks['recovery']=all(r['delay_frames'] is not None and r['delay_frames']<=protocol['recovery']['maximum_delay_frames'] for r in recovery)
    false_count=None
    if case['phase'] in ['static','translation']:
        false_count=sum(intervals[i]['valid'] and abs(intervals[i]['yaw_rate_deg_s'])>=protocol['zero_rotation']['rate_line_deg_s'] for i in range(4,100));checks['zero_rotation']=false_count==0
    composition=[]
    for anchor in protocol['composition']['anchors']:
        chosen=[intervals[i] for i in range(anchor+4,100,4)];complete=len(chosen)==24 and all(r['valid'] for r in chosen);entry=dict(anchor=anchor,blocks=len(chosen),valid=sum(r['valid'] for r in chosen),complete=complete,prefix_max_error_deg=None,final_error_deg=None)
        # For pure yaw, signed window GT increments compose without overlap.
        if complete:
            cumulative=0.;errs=[]
            for r in chosen:cumulative+=r['yaw_delta_deg']-gt_delta[r['endpoint_frame']];errs.append(cumulative)
            entry.update(prefix_max_error_deg=max(abs(e) for e in errs),final_error_deg=errs[-1])
        composition.append(entry)
    limit=math.degrees(math.atan(protocol['composition']['max_prefix_error_native_px']/fx));checks['composition']=all(c['complete'] and c['prefix_max_error_deg']<=limit and abs(c['final_error_deg'])<=limit for c in composition)
    return dict(case=case['name'],whole=whole,short=short,recovery=recovery,spikes=dict(maximum_angle_error_deg=maximum,maximum_consecutive_over_line=run),false_rotation_crossings=false_count,composition=composition,composition_limit_deg=limit,checks=checks,passed=all(checks.values()))
