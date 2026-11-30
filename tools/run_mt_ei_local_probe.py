"""Replay one saved V1 sequence and passively record local MT E/I pathways."""
import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():
    ROOT = Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from mstd.calibration import file_sha256
from mstd.monitors import ArrayMonitor
from mstd.simulation import simulate
from mstd.v1_recording import raw_info, dump_json
from run_mt_spatial_controls import register_run
from run_mt_readout_pooling_controls import prefix_hash

DEFAULT = 'experiments/validation/20261118_205709__layer_localization_r1__py_spike_cuda__s0043__r01/r1_cloud_zero'
FIELDS = ['positive_v1_events', 'negative_v1_events', 'exc_conductance',
          'inh_conductance', 'inh_drive_conductance', 'exc_v_post', 'inh_v_post',
          'exc_spikes', 'inh_spikes', 'exc_trace_hz']
UNITS = ['weighted events', 'weighted events', 'effective conductance',
         'effective conductance', 'effective conductance', 'mV', 'mV', 'counts', 'counts', 'Hz']

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def select_positions(source, info):
    """Sixteen grid sites and up to sixteen separated high-V1-response sites."""
    w,h=info['width'],info['height']
    positions=[(int(x),int(y)) for y in np.linspace(6,h-7,4) for x in np.linspace(6,w-7,4)]
    raw=np.memmap(source/'monitors/v1/rates.f32',mode='r',dtype='<f4',shape=(info['frames'],3,28,h,w))
    mean=np.zeros((h,w),np.float64)
    for frame in raw:
        mean+=frame.mean(axis=(0,1))
    mask=np.zeros((h,w),bool);mask[6:h-6,6:w-6]=True
    ranked=np.argsort(np.where(mask,mean,-np.inf).ravel())[::-1]
    for index in ranked:
        y,x=divmod(int(index),w)
        if not mask[y,x]:break
        if all((x-a)**2+(y-b)**2>=16 for a,b in positions):positions.append((x,y))
        if len(positions)==32:break
    raw._mmap.close()
    return positions

class LocalObserver:
    def __init__(self,model,positions,path):
        self.model=model;self.op=model.ops;self.positions=positions
        self.x=np.array([p[0] for p in positions]);self.y=np.array([p[1] for p in positions])
        if self.op.torch:
            self.x=self.op.torch.as_tensor(self.x,device=self.op.device,dtype=self.op.torch.long)
            self.y=self.op.torch.as_tensor(self.y,device=self.op.device,dtype=self.op.torch.long)
        self.scales=self.op.array(model.projection.scale_weights)[:,None,None]
        self.frame_ticks=round(model.interval*1000/model.mt.config.dt_ms)
        self.buffer=[];self.indices=[];self.timestamps=[]
        self.monitor=ArrayMonitor(path,(len(FIELDS),8,len(positions)),'FDP','mixed',dict(
            fields=FIELDS,field_units=UNITS,positions_xy=positions,directions_rad=list(model.projection.directions_rad),
            dt_ms=model.mt.config.dt_ms,timestamp_reference='tick_end',
            semantics='V1 weighted events emitted this tick; conductances used this tick; voltage after spike reset; input delay retained.'))

    def __call__(self,tick,timestamp,events):
        mt,op=self.model.mt,self.op
        weighted=events['v1'][:,:,self.y,self.x]*self.scales
        scaled=weighted.sum(dim=0) if op.torch else weighted.sum(axis=0)
        einsum=op.torch.einsum if op.torch else np.einsum
        positive=einsum('fp,fd->dp',scaled,mt.positive)
        negative=einsum('fp,fd->dp',scaled,mt.negative)
        values=[positive,negative,mt.ge.g[:,self.y,self.x],mt.gi.g[:,self.y,self.x],
                mt.drive_i.g[:,self.y,self.x],mt.exc.v[:,self.y,self.x],mt.inh.v[:,self.y,self.x],
                events['exc'][:,self.y,self.x],events['inh'][:,self.y,self.x],mt.trace[:,self.y,self.x]]
        self.buffer.append(op.stack(values));self.indices.append(tick);self.timestamps.append(timestamp)
        if len(self.buffer)>=self.frame_ticks:self.flush()

    def flush(self):
        if self.buffer:
            self.monitor.append_batch(self.op.host(self.op.stack(self.buffer)),self.indices,self.timestamps)
            self.buffer=[];self.indices=[];self.timestamps=[]

    def close(self,success):
        self.flush();self.monitor.close(success)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,default=ROOT/DEFAULT)
    parser.add_argument('--backend',choices=['numpy','torch'],default='torch')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--max-frames',type=int)
    parser.add_argument('--verify-passivity',action='store_true',help='Repeat once without observer and compare exact arrays.')
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args();source=args.source_run.resolve()
    config=load(source/'model_config.json');report=load(source/'model_report.json');info=raw_info(source/'monitors/v1')
    if not report['complete'] or config['mt_backend']!='python_spiking':raise ValueError('complete Python spiking source required')
    if config.get('mt_readout_radius',0)!=0:raise ValueError('use the original radius-zero source')
    for name in ['mt_spatial','mt_competition','heading_feedback']:
        if config[name]['enabled']:raise ValueError(f'{name} must be disabled in source')
    if args.max_frames is not None and args.max_frames<=0:parser.error('positive max-frames required')
    count=min(info['frames'],args.max_frames) if args.max_frames else info['frames']
    positions=select_positions(source,info)
    plan=dict(source=str(source.relative_to(ROOT)),frames=count,positions_xy=positions,
              backend=args.backend,device=args.device,spiking=config['spiking'],frame_ms=config['frame_ms'],
              frozen_neural_parameters=True,passive_recording=True,verify_passivity=args.verify_passivity,
              fields=FIELDS,field_units=UNITS,estimated_local_bytes=count*round(config['frame_ms']/config['spiking']['dt_ms'])*len(FIELDS)*8*len(positions)*4,
              input_sha256=file_sha256(source/'monitors/v1/rates.f32'))
    if args.plan_only:print(json.dumps(plan,indent=2));return
    if args.backend=='torch':
        import torch
        torch.set_num_threads(1)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    device='cuda' if args.device.startswith('cuda') else 'cpu'
    rid=f'{stamp}__mt_ei_local_probe_{info["width"]}x{info["height"]}_f{count:06d}__py_spike_{device}__s{config["spiking"]["seed"]:04d}__r01'
    out=ROOT/'experiments'/('scratch' if count<21 else 'validation')/rid;out.mkdir(parents=True,exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='running',parent_run_ids=[source.parent.name],
        stimulus_ids=['r1_cloud_zero'],input_paths=[plan['source']+'/monitors/v1'],input_sha256=plan['input_sha256'],
        source_hashes={str(p.relative_to(ROOT)):file_sha256(p) for p in [ROOT/'src/mstd/spiking_mt.py',ROOT/'src/mstd/neural.py',ROOT/'src/mstd/model.py',ROOT/'configs/v1_projection.json']},
        observer_sha256=file_sha256(Path(__file__)),notes='Single frozen V1 replay; passive local E/I tick diagnostics, no optimization.')
    dump_json(out/'plan.json',plan);dump_json(out/'artifact.json',artifact)
    settings=deepcopy(config);settings.update(backend=args.backend,device=args.device,max_frames=count,
        output=str(out/'model'),projection_config=str(ROOT/'configs/v1_projection.json'))
    settings['input']=dict(kind='v1_recording',path=str(source/'monitors/v1'));settings['layers']['v1']=False
    settings['monitors'].update(v1=False,spikes=False,neural_state=False,every_n_frames=1)
    observers=[]
    def factory(model):
        observer=LocalObserver(model,positions,out/'diagnostics/ei_ticks');observers.append(observer);return observer
    success=False
    try:
        try:
            simulate(settings,spike_observer_factory=factory);success=True
        finally:
            for observer in observers:observer.close(success)
        summary=dict(source_recording_identity={},passivity_identity=None,
          scope='A replay on a different backend/RNG may differ from source. Only shared-backend observer-on/off equality proves recording is passive.')
        layers=['mt_exc_rates','mt_inh_rates','mt_filtered_rates','mt_readout_activity','mstd_scores','mstd_activity']
        for layer in layers:
            f=out/'model/monitors'/layer/'values.f32'
            summary['source_recording_identity'][layer]=prefix_hash(source/'monitors'/layer/'values.f32',f.stat().st_size)==file_sha256(f)
        if args.verify_passivity:
            settings['output']=str(out/'without_observer');simulate(settings)
            summary['passivity_identity']={layer:file_sha256(out/'model/monitors'/layer/'values.f32')==file_sha256(out/'without_observer/monitors'/layer/'values.f32') for layer in layers}
            summary['passivity_identity']['estimates']=file_sha256(out/'model/estimates.jsonl')==file_sha256(out/'without_observer/estimates.jsonl')
            if not all(summary['passivity_identity'].values()):raise RuntimeError('passive observer changed outputs')
        dump_json(out/'summary.json',summary);artifact['status']='completed'
    except BaseException as error:
        artifact.update(status='failed',error=repr(error));raise
    finally:register_run(out,artifact)
    print(json.dumps(dict(output=str(out),summary=summary),indent=2))

if __name__=='__main__':main()
