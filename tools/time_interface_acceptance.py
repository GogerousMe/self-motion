"""Predeclared protocol validation and scoring, never used by neural inference."""
import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL='configs/prototypes/time_interface_acceptance_v01.json'
FREEZE='configs/prototypes/time_interface_freeze_v02.json'
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify_freeze():
    contract=load(ROOT/FREEZE)
    bad=[f for f,h in contract['files_sha256'].items() if not (ROOT/Path(f.replace('\\','/'))).is_file() or digest(ROOT/Path(f.replace('\\','/')))!=h]
    if bad:raise ValueError('Frozen files changed or missing: '+repr(bad))
    return contract
def validate_protocol(config,route):
    protocol=load(ROOT/config['protocol_path'])
    if route['frames']!=100 or route['frame_ms']!=104 or protocol['short_window_frames']!=8:raise ValueError('Fixed cadence/length/window mismatch')
    for c in config['cases']:
        if c['profile']=='constant':continue
        knots=c['knots_frames'];rates=c['rates_deg_s']
        if knots[0]!=0 or knots[-1]!=99 or len(knots)!=len(rates) or any(a>=b for a,b in zip(knots,knots[1:])):raise ValueError('Invalid knots')
        if c['ramp_shape'] not in ['linear','smoothstep'] or not np.isfinite(rates).all():raise ValueError('Invalid waveform')
        if knots==[0,20,30,50,60,80,90,99]:raise ValueError('Old development trajectory must not be reused as acceptance')
        for event in c['acceptance_events']:
            if event['end_frame']+protocol['short_window_frames']>route['frames'] or event['start_frame']<20:raise ValueError('Every predeclared window must be complete and after warmup')
def longest_run(flags):
    best=run=0
    for flag in flags:run=run+1 if flag else 0;best=max(best,run)
    return best
def paired_case(reference,candidate,truth,case,protocol):
    """Score every candidate, including fallback/rejected rows; coverage separate."""
    from run_airsim_rotation_baseline import score
    warmup=protocol['warmup_frames'];moving=case['phase'] in ['translation','translation_rotation'];result=dict(case=case['name'],phase=case['phase'],moving=moving,versions={},checks={})
    for name,rows in [('reference',reference),('candidate',candidate)]:
        if len(rows)!=100 or len(truth)!=100:raise ValueError('Require complete 100-frame recording')
        metrics=score(rows,truth,case['phase'],warmup);entry=dict(whole=metrics,short=[],recovery=[]);result['versions'][name]=entry
        if not moving:continue
        errors={}
        for timeline,delay in [('center',4),('current',0)]:
            errors[timeline]=np.array([abs(r['candidate_alpha_x_deg']-truth[max(0,i-delay)]['expected_heading_deg']) for i,r in enumerate(rows)])
            entry[timeline+'_spikes']=dict(maximum_error_deg=float(errors[timeline][warmup:].max()),maximum_consecutive_over_line=longest_run(errors[timeline][warmup:]>protocol['spikes']['error_line_deg']))
        n=protocol['short_window_frames']
        for event in case.get('acceptance_events',[]):
            for anchor in ['start_frame','end_frame']:
                start=event[anchor];end=start+n
                if end>len(rows):raise ValueError('Truncated short window forbidden')
                item=dict(event=event['name'],anchor=anchor,frames=[start,end-1],valid_fraction=sum(r['bearing_valid'] for r in rows[start:end])/n)
                for timeline,e in errors.items():item[timeline+'_mae_deg']=float(e[start:end].mean());item[timeline+'_maximum_deg']=float(e[start:end].max())
                entry['short'].append(item)
            origin=event['end_frame'];required=protocol['recovery']['consecutive_valid_frames'];first=None
            for i in range(origin,len(rows)-required+1):
                if all(rows[j]['bearing_valid'] and errors['current'][j]<=protocol['recovery']['error_line_deg'] for j in range(i,i+required)):first=i;break
            entry['recovery'].append(dict(event=event['name'],origin_frame=origin,first_recovered_frame=first,delay_frames=None if first is None else first-origin,consecutive_frames=required))
    b=result['versions']['candidate'];a=result['versions']['reference'];checks=result['checks']
    if not moving:checks['no_false_publications']=b['whole']['false_publications_all']<=protocol['no_translation']['maximum_false_publications_all']
    else:
        checks['coverage']=b['whole']['valid_fraction']>=protocol['whole']['minimum_valid_fraction']
        for timeline in ['center','current']:
            checks[timeline+'_whole']=b['whole'][timeline+'_candidate_mae_deg']<=protocol['whole']['mae_max_deg'] and b['whole'][timeline+'_candidate_p95_deg']<=protocol['whole']['p95_max_deg']
            checks[timeline+'_spikes']=b[timeline+'_spikes']['maximum_error_deg']<=protocol['spikes']['maximum_error_deg'] and b[timeline+'_spikes']['maximum_consecutive_over_line']<=protocol['spikes']['maximum_consecutive_over_line']
        checks['short_windows']=all(w['valid_fraction']>=protocol['short']['minimum_valid_fraction'] and all(w[t+'_mae_deg']<=protocol['short']['mae_max_deg'] for t in ['center','current']) for w in b['short'])
        checks['current_recovery']=all(r['delay_frames'] is not None and r['delay_frames']<=protocol['recovery']['maximum_delay_frames'] for r in b['recovery'])
        checks['paired_recovery_noninferiority']=all(bb['delay_frames'] is not None and (aa['delay_frames'] is None or bb['delay_frames']<=aa['delay_frames']+protocol['recovery']['paired_allowance_frames']) for aa,bb in zip(a['recovery'],b['recovery']))
        if case['profile']=='constant':
            checks['steady_noninferiority']=all(b['whole'][t+'_candidate_mae_deg']<=a['whole'][t+'_candidate_mae_deg']+protocol['steady_noninferiority']['maximum_mae_increase_deg'] for t in ['center','current']) and b['whole']['valid_fraction']>=a['whole']['valid_fraction']-protocol['steady_noninferiority']['maximum_valid_fraction_drop']
    result['passed']=all(checks.values());return result
