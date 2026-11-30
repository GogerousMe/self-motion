"""Synthetic mechanism audit of frozen v02; no candidate tuning or acceptance."""
import csv
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from prototypes.time_aware_rotation_v02 import estimate_at
from collect_airsim_time_acceptance import schedule
from time_interface_acceptance import verify_freeze
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run


def main():
    verify_freeze()
    config_path = ROOT/'configs/prototypes/time_aware_rotation_v02.json'
    cfg = json.loads(config_path.read_text())
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = ROOT/'experiments/validation'/(stamp+'__rotation_missing_observation_mechanism__numpy_cpu__r01')
    out.mkdir(exist_ok=False)
    protocol = dict(schema='mstd-synthetic-rotation-mechanism-v1', ramp_start=22,
                    ramp_lengths=[9,17], amplitudes_deg_s=[.8,1.7],
                    shapes=['linear','smoothstep'], motions=['start','reverse','stop','steady'],
                    noise_std_deg_s=[0,.05,.12], noisy_seeds=list(range(4)),
                    signs=[-1,1], gaps=dict(none=[],ramp_end=[-1,0],after_end=[1,2],later=[4,5]),
                    scored_output_frames='ramp_end .. ramp_end+11 inclusive',
                    observation='exact integral average over [endpoint-4, endpoint], plus Gaussian rate noise; uncertainty span fixed .04 deg',
                    pairing='Same noise samples with/without missing endpoints; mirrored signs use sign-reflected identical noise.',
                    purpose='diagnosis only; no new candidate, parameter sweep, pass threshold, image or neural simulation')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    shutil.copy2(__file__,out/'runner_snapshot.py')
    artifact = dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',
                    parent_run_ids=['20261130_183018__time_interface_recovery_diagnosis__numpy_cpu__r01'],
                    stimulus_ids=[],input_paths=['configs/prototypes/time_aware_rotation_v02.json',
                    'tools/prototypes/time_aware_rotation_v02.py'],input_sha256=file_sha256(config_path),
                    notes='Exact synthetic four-frame observation windows; paired missing-data and mirror audit of frozen v02. Diagnostic only, no tuning or independent acceptance.')
    groups=defaultdict(list);examples=[];count=0;mirror_max=0.
    try:
        with (out/'per_frame.csv').open('x',encoding='utf-8',newline='') as stream:
            writer=None
            for shape in protocol['shapes']:
                for motion in protocol['motions']:
                    for length in protocol['ramp_lengths']:
                        end=22+length
                        for amp in protocol['amplitudes_deg_s']:
                            a,b={'start':(0,amp),'reverse':(amp,-amp),'stop':(amp,0),'steady':(amp,amp)}[motion]
                            spec=dict(profile='waveform',knots_frames=[0,22,end,80],rates_deg_s=[a,a,b,b],ramp_shape=shape)
                            angle=lambda frame:schedule({},spec,frame,104)[1]
                            for noise in protocol['noise_std_deg_s']:
                                for seed in ([0] if noise==0 else protocol['noisy_seeds']):
                                    rng=np.random.default_rng(84000+seed);perturb=rng.normal(0,noise,81)
                                    clean=[dict(frame=i,valid=i>=4,yaw_rate_deg_s=(angle(i)-angle(i-4))/.416+perturb[i],jackknife_span_deg=.04,method='essential') for i in range(81)]
                                    for gap,offsets in protocol['gaps'].items():
                                        rows=[dict(r,valid=r['valid'] and r['frame'] not in [end+d for d in offsets]) for r in clean]
                                        count+=2
                                        for i in range(end,end+12):
                                            c=i-4;target=(angle(c+1)-angle(c-1))/.208
                                            baseline=estimate_at(clean,i,c,cfg);result=estimate_at(rows,i,c,cfg)
                                            mirror=estimate_at([dict(r,yaw_rate_deg_s=-r['yaw_rate_deg_s']) for r in rows],i,c,cfg)
                                            assert mirror['valid']==result['valid']
                                            if result['valid']:
                                                assert mirror['filter_mode']==result['filter_mode']
                                                mirror_max=max(mirror_max,abs(mirror['yaw_rate_deg_s']+result['yaw_rate_deg_s']))
                                            row=dict(shape=shape,motion=motion,length=length,amplitude=amp,noise=noise,seed=seed,gap=gap,frame=i,offset=i-end,target_rate=target,
                                                     true_interval_change=abs((angle(c+1)-angle(c))/.104-(angle(c)-angle(c-1))/.104),
                                                     valid=result['valid'],baseline_mode=baseline.get('filter_mode'),mode=result.get('filter_mode'),
                                                     estimate=result.get('yaw_rate_deg_s'),baseline_estimate=baseline.get('yaw_rate_deg_s'),
                                                     absolute_error=None if not result['valid'] else abs(result['yaw_rate_deg_s']-target),
                                                     baseline_error=None if not baseline['valid'] else abs(baseline['yaw_rate_deg_s']-target),
                                                     source_count=len(result.get('source_frames',[])))
                                            if writer is None:writer=csv.DictWriter(stream,list(row));writer.writeheader()
                                            writer.writerow(row);groups[(shape,motion,noise,gap)].append(row)
                                            if shape=='smoothstep' and motion=='start' and length==17 and amp==1.7 and noise in [0,.12] and seed==0:examples.append(row)
        summary=[]
        for key,rr in groups.items():
            good=[r for r in rr if r['valid']];paired=[r for r in good if r['baseline_error'] is not None]
            summary.append(dict(shape=key[0],motion=key[1],noise=key[2],gap=key[3],frames=len(rr),valid=len(good),
                                mae=float(np.mean([r['absolute_error'] for r in good])) if good else None,
                                baseline_mae=float(np.mean([r['baseline_error'] for r in paired])) if paired else None,
                                fitted_to_median=sum(r['baseline_mode']=='time_fitted' and r['mode']=='steady_median' for r in paired),
                                switched_error_increases=sum(r['baseline_mode']=='time_fitted' and r['mode']=='steady_median' and r['absolute_error']>r['baseline_error']+1e-10 for r in paired),
                                worse=sum(r['absolute_error']>r['baseline_error']+1e-10 for r in paired),better=sum(r['absolute_error']<r['baseline_error']-1e-10 for r in paired)))
        (out/'summary.json').write_text(json.dumps(dict(scenarios_including_mirrors=count,mirror_max_discrepancy=mirror_max,groups=summary),indent=2),encoding='utf-8')
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
        for col,noise in enumerate([0,.12]):
            for gap in ['none','ramp_end','after_end','later']:
                rr=[r for r in examples if r['noise']==noise and r['gap']==gap];x=[r['offset'] for r in rr]
                axes[0,col].plot(x,[r['estimate'] for r in rr],marker='.',label=gap)
                axes[1,col].plot(x,[r['absolute_error'] for r in rr],marker='.',label=gap)
            rr=[r for r in examples if r['noise']==noise and r['gap']=='none'];axes[0,col].plot([r['offset'] for r in rr],[r['target_rate'] for r in rr],color='black',ls='--',label='GT interval mean')
            axes[0,col].set_title(f'Synthetic smooth startup, noise std={noise} deg/s');axes[0,col].set_ylabel('estimated rate deg/s');axes[1,col].set_ylabel('absolute rate error deg/s')
            for ax in axes[:,col]:ax.set_xlabel('output frame - ramp end');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.savefig(out/'mechanism_examples.png',dpi=150);plt.close(fig)
        verify_freeze();artifact['status']='completed'
        (out/'completion.json').write_text(json.dumps(dict(complete=True,diagnostic_only=True,parent_acceptance_modified=False)),encoding='utf-8')
        print('OUTPUT',out,'scenarios',count,'mirror difference',mirror_max,flush=True)
    except BaseException as exc:
        artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)

if __name__=='__main__':main()
