"""Ideal-field checks of feedback mapping, geometric gating and synaptic delay.

The MT field is prescribed throughout this protocol. Full neuron-loop effects
are evaluated separately by run_heading_feedback_end_to_end.py.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mstd.calibration import file_sha256
from mstd.data import V1Spec
from mstd.heading_feedback import HeadingFeedback, TICK_FIELDS, TICK_UNITS, feedback_variants
from mstd.monitors import ArrayMonitor
from mstd.mstd import horizontal_centers
from mstd.neural import DelayLine, ExpConductance
from mstd.readout import ReadoutConfig
from mstd.temporal import ideal_sequence
from mstd.tensor_pipeline import TensorMSTd
from mstd.v1 import ArrayOps
from mstd.validity import ValidityConfig
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import append_index, register_run


CASES = ['static','random','hold','step','sweep','occlusion','uniform','noise_stop']


def sequence(spec, case, frames, seed):
    if case not in ('static','random'):
        yield from ideal_sequence(spec,case,frames,seed)
        return
    rng = np.random.default_rng(seed)
    for frame in range(frames):
        angles = rng.uniform(-np.pi,np.pi,(spec.height,spec.width))
        vectors = np.stack((np.cos(angles),np.sin(angles))).astype(np.float32)*.7
        if case == 'static': vectors[:] = 0
        yield vectors, dict(frame=frame,heading_deg=None,phase=case)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=['numpy','torch'],default='torch')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--width',type=int,default=32)
    parser.add_argument('--frames',type=int,default=100)
    parser.add_argument('--seed',type=int,default=43)
    parser.add_argument('--cases',nargs='+',choices=CASES,default=CASES)
    parser.add_argument('--variants',nargs='+',choices=list(feedback_variants()),
                        default=['zero_gain','population_g001','population_hold100','winner_g001'])
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    if args.width<8 or args.frames<80 or not 0<=args.seed<2**31:
        parser.error('width>=8, frames>=80 and uint31 seed required')
    if len(set(args.cases))!=len(args.cases) or len(set(args.variants))!=len(args.variants):
        parser.error('duplicate cases or variants')
    variants={name:feedback_variants()[name] for name in args.variants}
    plan=dict(protocol='prescribed ideal MT fields; no feedback modification of input field',
              width=args.width,height=args.width,frames=args.frames,frame_ms=50,dt_ms=1,delay_ticks=1,
              seed=args.seed,cases=args.cases,variants={k:asdict(v) for k,v in variants.items()},
              backend=args.backend,device=args.device,command=[sys.executable,*sys.argv])
    if args.plan_only: print(json.dumps(plan,indent=2)); return
    op=ArrayOps(args.backend,args.device)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    device='cuda' if op.device.startswith('cuda') else 'cpu'
    rid=f'{stamp}__heading_feedback_ideal_{args.width}x{args.width}_f{args.frames:06d}__py_rate_{device}__r01'
    output=ROOT/'experiments/validation'/rid; output.mkdir(parents=True,exist_ok=False)
    dump_json(output/'plan.json',plan)
    paths=['src/mstd/heading_feedback.py','src/mstd/tensor_pipeline.py','src/mstd/validity.py','src/mstd/temporal.py',
           'src/mstd/neural.py','src/mstd/v1.py','tools/run_heading_feedback_controls.py']
    artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='running',parent_run_ids=[],stimulus_ids=[],
                  input_paths=[],source_hashes={p:file_sha256(ROOT/p) for p in paths},
                  notes='Prescribed ideal fields, device-side geometry gate and delayed conductance. Separate full neuron-loop protocol required.')
    spec=V1Spec(args.width,args.width,tuple(np.arange(8)*np.pi/4),args.width,args.width,(args.width-1)/2,(args.width-1)/2)
    centers=horizontal_centers(spec,np.linspace(-20,20,9))
    units=op.array(np.stack((np.cos(spec.directions_rad),np.sin(spec.directions_rad)),axis=1))
    summaries=[]
    try:
        for case in args.cases:
            mst=TensorMSTd(op,spec,centers,validity_config=ValidityConfig(mode='geometry_support'),
                          readout_config=ReadoutConfig(mode='local_quadratic'))
            controllers={name:HeadingFeedback(op,mst,units,1,cfg) for name,cfg in variants.items()}
            delays={name:DelayLine(op,(8,args.width,args.width),1) for name in variants}
            synapses={name:ExpConductance(op,(8,args.width,args.width),5) for name in variants}
            folder=output/case; folder.mkdir()
            source=ArrayMonitor(folder/'input_vectors',(2,args.width,args.width),'CYX','dimensionless',
                                {'timestamp_reference':'frame_start','frame_interval_s':.05,'seed':args.seed})
            monitors={}
            streams={}
            stats={name:dict(gated_ticks=0,total_ticks=0,max_generated=0.,max_conductance=0.,
                            nonheading_gated_ticks=0,nonheading_ticks=0) for name in variants}
            success=False
            try:
                for name in variants:
                    root=folder/name; root.mkdir()
                    monitors[name]={
                        'ticks':ArrayMonitor(root/'monitors/heading_feedback_ticks',(len(TICK_FIELDS),),'F','mixed',
                            {'fields':list(TICK_FIELDS),'field_units':list(TICK_UNITS),'dt_ms':1,'timestamp_reference':'tick_end'}),
                        'generated':ArrayMonitor(root/'monitors/heading_feedback_generated',(8,args.width,args.width),'DYX','effective conductance increment'),
                        'conductance':ArrayMonitor(root/'monitors/heading_feedback_conductance',(8,args.width,args.width),'DYX','effective conductance'),
                        'activity':ArrayMonitor(root/'monitors/mstd_activity',(9,),'K','dimensionless',{'centers_px':centers}),
                    }
                    streams[name]=(root/'estimates.jsonl').open('x',encoding='utf-8')
                for vectors,truth in sequence(spec,case,args.frames,args.seed):
                    frame=truth['frame']; source.append(vectors,frame,frame*.05)
                    mt=dict(vectors=op.array(vectors),evidence=float(np.linalg.norm(vectors,axis=0).mean()))
                    tick_rows={name:[] for name in variants}
                    with op.validation_scope():
                        for tick in range(50):
                            state=mst.step(mt,.001,return_state=tick==49)
                            for name,controller in controllers.items():
                                arriving=delays[name].read()
                                g=synapses[name].step(arriving,1)
                                outgoing=controller.step(mt)
                                delays[name].write(outgoing)
                                tick_rows[name].append(controller.tick_diagnostics(arriving,g))
                    for name,controller in controllers.items():
                        mon=monitors[name]
                        data=op.host(op.stack(tick_rows[name]))
                        mon['ticks'].append_batch(data,list(range(frame*50,(frame+1)*50)),
                                                  ((np.arange(50)+1)*.001+frame*.05).tolist())
                        mon['generated'].append(op.host(controller.state['generated']),frame,(frame+1)*.05)
                        mon['conductance'].append(op.host(synapses[name].g),frame,(frame+1)*.05)
                        mon['activity'].append(state['activity'],frame,(frame+1)*.05)
                        streams[name].write(json.dumps({**state,**truth},allow_nan=False)+'\n')
                        summary=stats[name]
                        gated=int(data[:,TICK_FIELDS.index('gate')].sum())
                        summary['gated_ticks']+=gated; summary['total_ticks']+=50
                        summary['max_generated']=max(summary['max_generated'],float(data[:,TICK_FIELDS.index('generated_max')].max()))
                        summary['max_conductance']=max(summary['max_conductance'],float(data[:,TICK_FIELDS.index('conductance_max')].max()))
                        if truth['heading_deg'] is None:
                            summary['nonheading_gated_ticks']+=gated; summary['nonheading_ticks']+=50
                success=True
            finally:
                source.close(success)
                for group in monitors.values():
                    for monitor in group.values(): monitor.close(success)
                for stream in streams.values(): stream.close()
            source_file=folder/'input_vectors/values.f32'
            artifact['input_paths'].append(source_file.relative_to(ROOT).as_posix())
            append_index(ROOT/'input/registry.csv',dict(path=source_file.relative_to(ROOT).as_posix(),width=args.width,height=args.width,
                frames=args.frames,channels=2,sha256=file_sha256(source_file),scope='fixture'),
                ['path','width','height','frames','channels','sha256','scope'])
            for name in variants:
                cfg=variants[name]; summary=stats[name]
                heading_case=case in ('hold','step','sweep','occlusion','noise_stop')
                checks=dict(increment_capped=summary['max_generated']<=cfg.max_increment_per_ms+1e-8,
                            zero_gain_silent=cfg.gain_per_ms>0 or summary['max_generated']==0,
                            nonheading_gate_closed=summary['nonheading_gated_ticks']==0,
                            supported_heading_drives_feedback=(not heading_case or not cfg.enabled
                                or cfg.gain_per_ms==0 or cfg.max_increment_per_ms==0 or summary['max_generated']>0))
                summaries.append(dict(case=case,variant=name,**summary,checks=checks,passed=all(checks.values())))
                register_run(folder/name,{**artifact,'id':rid+'__'+case+'__'+name,'parent_run_ids':[rid],
                                          'status':'completed','feedback':asdict(cfg),'case':case})
            dump_json(output/'summary.json',summaries)
            print('COMPLETE',case,flush=True)
        artifact.update(status='completed',passed=all(row['passed'] for row in summaries))
    except BaseException:
        artifact['status']='failed'; raise
    finally: register_run(output,artifact)
    print('OUTPUT',output.relative_to(ROOT).as_posix(),flush=True)
    if not artifact['passed']: raise SystemExit('ideal feedback control checks failed; inspect summary.json')


if __name__=='__main__': main()
