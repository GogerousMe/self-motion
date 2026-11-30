"""Passive layer localization through the normal image/V1/spiking simulation entry."""
import argparse
from collections import defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from math import exp
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from mstd.calibration import file_sha256, inspect_stimulus
from mstd.localization import projected_activity, rate_activity, vectors_from_activity, motion_reference, direction_samples, direction_summary
from mstd.model import load_model_config
from mstd.monitors import ArrayMonitor
from mstd.readout import heading_readout
from mstd.simulation import simulate
from mstd.tensor_pipeline import TensorMSTd
from mstd.validity import decide_validity
from mstd.v1_recording import dump_json, iter_stimulus
from run_mt_spatial_controls import register_run

STAGES = ('v1_continuous','v1_sampled_frame','v1_sampled_trace','mt_frame','mt_trace')
TICK_FIELDS = ['exc_spikes','inh_spikes','exc_conductance_mean','inh_conductance_mean','inh_drive_mean']


def decode(model, vectors, activities=None):
    """Instantaneous matching or saved dynamical population, using native gate/readout."""
    templates = model.ops.host(model.mstd.templates)
    magnitude = np.linalg.norm(vectors, axis=2)
    norm = max(float(magnitude.sum()),1e-12)
    scores = np.maximum(np.einsum('kcyx,yxc->k',templates,vectors)/norm,0)
    activities = scores if activities is None else np.asarray(activities)
    order = np.argsort(activities)
    winner = int(order[-1])
    margin = float(activities[winner]-activities[order[-2]])
    uniform = float(np.linalg.norm(vectors.sum(axis=(0,1)))/norm)
    config = model.mstd.validity_config
    valid, detail = decide_validity(config,model.mstd.config,float(magnitude.mean()),margin,scores,winner,
                                   uniform,float((magnitude>=config.local_evidence_threshold).mean()))
    candidate = heading_readout(activities.tolist(),model.centers,model.mstd.spec,winner,True,model.mstd.readout_config)
    return dict(candidate_deg=candidate['alpha_x_deg'],formal_deg=candidate['alpha_x_deg'] if valid else None,
                valid=valid,winner=winner,template_scores=scores.tolist(),activity=activities.tolist(),validity=detail)


class LayerObserver:
    def __init__(self,model,case,truth,output):
        self.model,self.case,self.truth,self.output = model,case,truth,output
        self.op = model.ops
        self.frame_ticks = round(model.config['frame_ms']/model.mt.config.dt_ms)
        self.dt_s = model.mt.config.dt_ms/1000
        self.decay = exp(-model.mt.config.dt_ms/model.mt.config.trace_tau_ms)
        self.counts = self.op.zeros(model.mt.input_shape)
        self.input_trace = self.op.zeros(model.mt.input_shape)
        self.exc_counts = self.op.zeros(model.mt.shape)
        self.tick_rows = []
        self.direction = defaultdict(list)
        self.frame_rows = []
        self.arrays = {name:ArrayMonitor(output/name,(8,model.height,model.width),'DYX','dimensionless',
                      dict(directions_rad=list(model.projection.directions_rad),coordinates='x-right_y-down')) for name in STAGES[:4]}
        self.signed = ArrayMonitor(output/'v1_signed_drive',(8,model.height,model.width),'DYX','weighted Hz')
        fields = TICK_FIELDS+[f'score_{i}' for i in range(len(model.centers))]+[f'activity_{i}' for i in range(len(model.centers))]
        self.ticks = ArrayMonitor(output/'timing',(len(fields),),'F','mixed',dict(fields=fields,
                    dt_ms=model.mt.config.dt_ms,timestamp_reference='tick_end'))
        self.stream = (output/'per_frame.jsonl').open('w',encoding='utf-8')
        self.ideal = None
        if case.get('heading_deg') is not None or case['kind'] in ('cloud_static','static'):
            self.ideal = TensorMSTd(self.op,model.mstd.spec,model.centers,model.mstd.config,
                                   model.mstd.validity_config,model.mstd.readout_config)
            y,x = np.indices((model.height,model.width))
            center = model.mstd.spec.cx_px+model.mstd.spec.fx_px*np.tan(np.radians(case.get('heading_deg') or 0))
            vectors = np.stack((x-center,y-model.mstd.spec.cy_px))
            norm = np.linalg.norm(vectors,axis=0)
            vectors = np.divide(vectors,np.maximum(norm,1e-12)[None])*.5
            if case['kind'] in ('cloud_static','static'):
                vectors *= 0
            self.ideal_vectors = vectors
            self.ideal_input = dict(vectors=self.op.array(vectors),evidence=float(np.linalg.norm(vectors,axis=0).mean()))
        self.pixels = None
        if case['kind']=='kitti':
            self.pixels = dict(iter_stimulus(ROOT/case['stimulus']))
            spec = importlib.util.spec_from_file_location('flow_reference',ROOT/'examples/compare_mt_flow_regions.py')
            self.reference_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.reference_module)

    def __call__(self,tick,timestamp,events):
        model,op = self.model,self.op
        self.counts += events['v1']
        self.exc_counts += events['exc']
        self.input_trace = self.input_trace*self.decay+events['v1']*((1-self.decay)/self.dt_s)
        if self.ideal is not None:
            self.ideal.step(self.ideal_input,self.dt_s,return_state=False)
        sums = [events['exc'].sum(),events['inh'].sum(),model.mt.ge.g.mean(),model.mt.gi.g.mean(),model.mt.drive_i.g.mean()]
        self.tick_rows.append(op.stack(sums+[value for value in model.mstd.scores]+[value for value in model.mstd.activity]))
        if (tick+1)%self.frame_ticks:
            return
        frame = tick//self.frame_ticks
        projection = model.projection
        signed,continuous = projected_activity(op.host(model.mt.rates),projection,model.mt.config.input_weight)
        _,sampled = projected_activity(op.host(self.counts)/model.interval,projection,model.mt.config.input_weight)
        _,sampled_trace = projected_activity(op.host(self.input_trace),projection,model.mt.config.input_weight)
        stages = dict(v1_continuous=continuous,v1_sampled_frame=sampled,v1_sampled_trace=sampled_trace,
                      mt_frame=rate_activity(op.host(self.exc_counts)/model.interval),
                      mt_trace=op.host(model.mt.readout()['activity']))
        self.signed.append(signed,frame,timestamp)
        for name,monitor in self.arrays.items():
            monitor.append(stages[name],frame,timestamp)
        self.ticks.append_batch(op.host(op.stack(self.tick_rows)),list(range(tick+1-self.frame_ticks,tick+1)),
                                [timestamp-(self.frame_ticks-1-i)*self.dt_s for i in range(self.frame_ticks)])
        self.tick_rows.clear()
        if self.case['kind']=='kitti' and frame:
            flow,mask,_ = self.reference_module.reference(self.pixels[frame-1],self.pixels[frame])
            y,x = np.nonzero(mask)
            positions = np.column_stack((x,y));reference = flow[y,x]
            moving = np.ones(len(x),bool)
        elif self.case['kind']=='kitti':
            positions,reference,moving = np.empty((0,2)),np.empty((0,2)),np.empty(0,bool)
        else:
            positions,reference,moving = motion_reference(self.case,self.truth,frame,model.width,model.height)
        row = dict(frame=frame,input_timestamp_s=frame*model.interval,available_timestamp_s=timestamp,stages={})
        for name,activity in stages.items():
            sample = direction_samples(activity,projection.directions_rad,positions,reference,moving)
            if frame>=self.case['warmup_frames']:
                self.direction[name].append(sample)
            row['stages'][name] = dict(direction=direction_summary([sample]),
                instant=decode(model,vectors_from_activity(activity,projection.directions_rad)))
        vectors = vectors_from_activity(stages['mt_trace'],projection.directions_rad)
        row['dynamic'] = decode(model,vectors,op.host(model.mstd.activity))
        if self.ideal is not None:
            row['ideal'] = decode(model,np.moveaxis(self.ideal_vectors,0,-1),op.host(self.ideal.activity))
        self.stream.write(json.dumps(row,allow_nan=False)+'\n')
        self.frame_rows.append(row)
        self.counts *= 0
        self.exc_counts *= 0

    def close(self,success):
        self.stream.close()
        for monitor in [*self.arrays.values(),self.signed,self.ticks]:
            monitor.close(success)

    def summarize(self):
        rows = self.frame_rows[self.case['warmup_frames']:]
        expected = self.case.get('heading_deg')
        if self.case['kind']=='kitti':
            heading = [self.truth[row['frame']]['expected_heading_deg'] for row in rows]
        else:
            heading = [expected for _ in rows]
        result = {name:direction_summary(self.direction[name]) for name in STAGES}
        for name in STAGES:
            result[name]['instant_heading'] = heading_summary([row['stages'][name]['instant'] for row in rows],heading)
        result['dynamic'] = heading_summary([row['dynamic'] for row in rows],heading)
        if rows and 'ideal' in rows[0]:
            result['ideal'] = heading_summary([row['ideal'] for row in rows],heading)
        pairs = {}
        for first,second in (('v1_continuous','v1_sampled_frame'),('v1_sampled_trace','mt_trace'),('mt_frame','mt_trace')):
            errors = [[],[]]
            for a,b in zip(self.direction[first],self.direction[second]):
                common = a['valid'] & b['valid']
                errors[0].extend(a['error'][common]);errors[1].extend(b['error'][common])
            pairs[first+'__'+second] = dict(samples=len(errors[0]),first_mae_deg=float(np.mean(errors[0])) if errors[0] else None,
                                            second_mae_deg=float(np.mean(errors[1])) if errors[1] else None)
        result['paired_direction'] = pairs
        result['switch_tracking'] = []
        for start in self.case.get('switch_frames',[]):
            end = min([value for value in self.case['switch_frames'] if value>start]+[len(self.frame_rows)])
            item = dict(frame=start,delay_ms={})
            for name in STAGES:
                delay = None
                for index in range(start,end-2):
                    stats = [self.frame_rows[i]['stages'][name]['direction'] for i in range(index,index+3)]
                    if all(value['direction_mae_deg'] is not None and value['direction_mae_deg']<=22.5
                           and value['direction_coverage']>=.8 for value in stats):
                        delay = (index-start+1)*self.model.config['frame_ms']
                        break
                item['delay_ms'][name] = delay
            result['switch_tracking'].append(item)
        result['scope'] = 'single-seed developmental localization, frame-end matching, native causal latency retained'
        return result


def heading_summary(states,truth):
    meaningful = [i for i,value in enumerate(truth) if value is not None]
    valid = [i for i in meaningful if states[i]['valid']]
    candidate = [abs(states[i]['candidate_deg']-truth[i]) for i in meaningful]
    formal = [abs(states[i]['formal_deg']-truth[i]) for i in valid]
    return dict(candidate_mae_deg=float(np.mean(candidate)) if candidate else None,
                formal_mae_deg=float(np.mean(formal)) if formal else None,
                formal_valid_fraction=len(valid)/len(meaningful) if meaningful else None,
                accepted_fraction=float(np.mean([state['valid'] for state in states])) if states else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'input/stimuli/selfmotion/layer_localization__mixed__dt50ms__v01/manifest.json')
    parser.add_argument('--phase',type=int,choices=(1,2,3),default=1)
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--backend',choices=('numpy','torch'),default='torch')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--seed',type=int,default=43)
    parser.add_argument('--max-frames',type=int)
    parser.add_argument('--plan-only',action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    cases = [dict(case,bundle=str(args.manifest.resolve().parent)) for case in manifest['cases'] if case['phase']==args.phase]
    if args.phase==3:
        cases = kitti_cases()
    if args.cases:
        unknown = set(args.cases)-{case['name'] for case in cases}
        if unknown:
            parser.error(f'unknown cases {sorted(unknown)}')
        cases = [case for case in cases if case['name'] in args.cases]
    if not cases or (args.max_frames is not None and args.max_frames<=20):
        parser.error('cases and frames after the20-frame warmup required')
    base_settings = load_model_config(ROOT/manifest['frozen_config'])
    for case in cases:
        source = ROOT/case['stimulus'] if case['kind']=='kitti' else Path(case['bundle'])/case['stimulus']
        truth = ROOT/case['truth'] if case['kind']=='kitti' else Path(case['bundle'])/case['truth']
        inspect_stimulus(source)
        if file_sha256(source)!=case['stimulus_sha256'] or not truth.is_file():
            raise ValueError('stimulus provenance or external truth missing')
        if case.get('v1_recording'):
            from mstd.v1_recording import raw_info
            raw_info(ROOT/case['v1_recording'])
    plan = dict(phase=args.phase,cases=cases,backend=args.backend,device=args.device,seed=args.seed,
                substeps=32,spatial=False,competition=False,feedback=False,max_frames=args.max_frames,
                fixed_direction_thresholds=dict(evidence=.02,coherence=.2,minimum_displacement_px=.05,border_px=6),
                frozen_config_sha256=file_sha256(ROOT/manifest['frozen_config']),
                command=[sys.executable,*sys.argv])
    if args.plan_only:
        print(json.dumps(plan,indent=2));return
    if args.backend=='torch':
        import torch
        torch.set_num_threads(1)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    device_token = 'cuda' if args.device.startswith('cuda') else 'cpu'
    rid = f'{stamp}__layer_localization_r{args.phase}__py_spike_{device_token}__s{args.seed:04d}__r01'
    output = ROOT/'experiments/validation'/rid
    output.mkdir(parents=True,exist_ok=False)
    dump_json(output/'plan.json',plan)
    artifact = dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='running',
                    parent_run_ids=[case['parent_run_id'] for case in cases if case.get('parent_run_id')],
                    stimulus_ids=[manifest['id']],input_paths=[str(args.manifest)],
                    notes='Frozen baseline with passive sampled-input, frame-rate, trace, ideal-MSTd and tick diagnostics.',
                    source_hashes={name:file_sha256(ROOT/name) for name in ('tools/run_layer_localization.py',
                        'src/mstd/localization.py','src/mstd/simulation.py','src/mstd/model.py','src/mstd/spiking_mt.py',
                        'src/mstd/neural.py','src/mstd/tensor_pipeline.py','src/mstd/v1.py','src/mstd/readout.py',
                        'src/mstd/validity.py','configs/v1_projection.json')})
    summaries = {}
    dump_json(output/'artifact.json',artifact)
    try:
        for case in cases:
            destination = output/case['name']
            source = ROOT/case['stimulus'] if case['kind']=='kitti' else Path(case['bundle'])/case['stimulus']
            truth_path = ROOT/case['truth'] if case['kind']=='kitti' else Path(case['bundle'])/case['truth']
            truth = [json.loads(line) for line in truth_path.read_text(encoding='utf-8-sig').splitlines()]
            assert file_sha256(source)==case['stimulus_sha256']
            if case.get('truth_sha256'):
                assert file_sha256(truth_path)==case['truth_sha256']
            settings = deepcopy(base_settings)
            settings.update(backend=args.backend,device=args.device,output=str(destination),intrinsics=case['intrinsics'],
                            frame_ms=case['frame_ms'],max_frames=args.max_frames)
            replay = case.get('v1_recording')
            settings['input'] = dict(kind='v1_recording' if replay else 'stimulus_dat',path=str(ROOT/replay if replay else source))
            settings['projection_config'] = str(ROOT/'configs/v1_projection.json')
            settings['layers']['v1'] = not bool(replay)
            settings['spiking'].update(seed=args.seed,substeps=32)
            for key in ('mt_spatial','mt_competition','heading_feedback'):
                settings[key]['enabled'] = False
            settings['monitors'].update(v1=not bool(replay),spikes=False,neural_state=False,heading_feedback=False,every_n_frames=1)
            holder = []
            def factory(model):
                observer = LayerObserver(model,case,truth,destination/'diagnostics')
                holder.append(observer)
                return observer
            success = False
            try:
                report = simulate(settings,spike_observer_factory=factory)
                native = [json.loads(line) for line in (destination/'estimates.jsonl').read_text(encoding='utf-8-sig').splitlines()]
                for row,state in zip(holder[0].frame_rows,native):
                    assert row['dynamic']['valid']==state['bearing_valid']
                    if state['bearing_valid']:
                        assert abs(row['dynamic']['formal_deg']-state['alpha_x_deg'])<1e-5
                summaries[case['name']] = dict(frames=report['frames'],**holder[0].summarize())
                dump_json(destination/'localization.json',summaries[case['name']])
                success = True
            finally:
                if holder:
                    holder[0].close(success)
            register_run(destination,{**artifact,'id':rid+'__'+case['name'],'status':'completed','parent_run_ids':[rid],
                                     'input_paths':[str(source),str(truth_path)],'input_sha256':case['stimulus_sha256']})
            dump_json(output/'summary.json',summaries)
            write_table(output,summaries)
            print('COMPLETE',case['name'],flush=True)
        artifact['status']='completed'
    except BaseException:
        artifact['status']='failed'
        raise
    finally:
        register_run(output,artifact)
    print('OUTPUT',output.relative_to(ROOT).as_posix(),flush=True)


def kitti_cases():
    result = []
    for name,parent,sid in (
        ('kitti00_320','20261118_165528__heading_feedback_image_320x96_f000078__py_spike_cuda__s0043__r01','kitti00_f001453_f001530__320x96__f000078__dt104ms__gray_resize__v01'),
        ('kitti04_320','20261118_170733__heading_feedback_image_320x96_f000080__py_spike_cuda__s0043__r01','kitti04_f000153_f000232__320x96__f000080__dt104ms__gray_resize__v01'),
    ):
        folder = ROOT/'input/stimuli/natural/kitti'/sid
        metadata = json.loads((folder/(sid+'.dat.json')).read_text(encoding='utf-8-sig'))
        result.append(dict(name=name,kind='kitti',phase=3,heading_deg=None,frame_ms=104,warmup_frames=20,
            stimulus=(folder/(sid+'.dat')).relative_to(ROOT).as_posix(),stimulus_sha256=metadata['stimulus_sha256'],
            truth=(folder/metadata['truth_file']).relative_to(ROOT).as_posix(),intrinsics=metadata['intrinsics_px'],
            width=metadata['width'],height=metadata['height'],parent_run_id=parent,
            v1_recording=f'experiments/validation/{parent}/baseline/off/monitors/v1'))
    return result


def write_table(output,summaries):
    fields = ['case','stage','direction_mae_deg','direction_coverage','correct_and_valid_fraction',
              'static_false_motion_fraction','instant_candidate_mae_deg','dynamic_candidate_mae_deg','formal_valid_fraction','heading_acceptance_fraction']
    with (output/'localization.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for case,summary in summaries.items():
            for stage in STAGES:
                stats = summary[stage]
                writer.writerow(dict(case=case,stage=stage,**{name:stats.get(name) for name in fields[2:6]},
                    instant_candidate_mae_deg=stats['instant_heading']['candidate_mae_deg'],
                    dynamic_candidate_mae_deg=summary['dynamic']['candidate_mae_deg'],
                    formal_valid_fraction=summary['dynamic']['formal_valid_fraction'],
                    heading_acceptance_fraction=summary['dynamic']['accepted_fraction']))


if __name__=='__main__':
    main()
