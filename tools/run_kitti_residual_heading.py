"""Recompute KITTI V1, compare frozen old/new direction heads and identical MSTd.

V1 may run on CUDA; the frozen NumPy/OpenCV direction solver and MSTd run on CPU.
This is continuous evidence, not the spiking E/I circuit or metric odometry.
"""
import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from mstd.calibration import file_sha256, inspect_stimulus
from mstd.constraint_direction_readout import RateConstraints, combine, predict_encoded
from mstd.spatial_direction_readout import v1_features
from mstd.learned_readout import predict, eight_activity, UNITS, DIRECTIONS
from mstd.motion_validity import scores
from mstd.v1 import MotionEnergyV1, ArrayOps, V1Config
from mstd.v1_recording import iter_stimulus, dump_json, RawWriter
from mstd.data import V1Spec
from mstd.mstd import DynamicsConfig, horizontal_centers
from mstd.tensor_pipeline import TensorMSTd
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig
from mstd.reliability_replay import reduce_fields, replay
from run_mt_spatial_controls import register_run

PACKAGE = 'configs/learned/kitti_residual_v01'
BRANCHES = ['baseline', 'candidate']
CLIPS = {
    'kitti04_320': ('04',153,232,320,96),
    'kitti04_160': ('04',153,232,160,48),
    'kitti01_160': ('01',665,744,160,48),
    'kitti08_160': ('08',2681,2760,160,48),
    'kitti00_320': ('00',1453,1530,320,96),
}
load = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))


def stimulus_path(case):
    seq,start,end,w,h=CLIPS[case]
    sid=f'kitti{seq}_f{start:06d}_f{end:06d}__{w}x{h}__f{end-start+1:06d}__dt104ms__gray_resize__v01'
    return ROOT/'input/stimuli/natural/kitti'/sid/(sid+'.dat')


def fields_from_v1(raw, candidate, gate, solver):
    """Exactly the evaluated frozen amplitude/gate; no truth argument."""
    h,w=raw.shape[-2:]
    encoded,old=combine(raw,candidate['base'],solver)
    new=predict_encoded(candidate,encoded,old)
    x=v1_features(raw).reshape(-1,420)
    x28=x[:,:84].reshape(-1,3,28).sum(1)
    v=predict(gate['direction_readout'],x28)
    a=eight_activity(v);a/=1+a.sum(1,keepdims=True)
    gate_score=scores(gate,x28)
    keep=(gate_score>gate['threshold'])&(np.linalg.norm(v,axis=1)>1e-12)
    support=np.moveaxis(((a@UNITS)*keep[:,None]).reshape(h,w,2),-1,0)
    amp=np.linalg.norm(support,axis=0)
    fields=np.stack([np.moveaxis(v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12),-1,0)*amp[None] for v in [old,new]])
    return fields,support,gate_score.reshape(h,w),keep.reshape(h,w)


def summarize(rows, branch, start, target='gt_heading_deg'):
    selected=rows[start:];truth=[r for r in selected if r[target] is not None]
    valid=[r for r in selected if r['branches'][branch]['valid']]
    scored=[r for r in valid if r[target] is not None]
    avg=lambda v:float(np.mean(v)) if v else None
    return dict(frames=len(selected),valid_frames=len(valid),coverage=len(valid)/len(selected),
        gt_frames=len(truth),candidate_mae_deg=avg([abs(r['branches'][branch]['candidate_deg']-r[target]) for r in truth]),
        formal_mae_deg=avg([abs(r['branches'][branch]['alpha_x_deg']-r[target]) for r in scored]),
        constant_zero_mae_deg=avg([abs(r[target]) for r in truth]),
        rejected_by={k:sum(k in r['branches'][branch]['validity'].get('rejected_by',[]) for r in selected) for k in ['evidence','active_fraction','template_score','geometry_excess']})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case',choices=CLIPS,default='kitti04_320')
    ap.add_argument('--backend',choices=['numpy','torch'],default='torch')
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--max-frames',type=int)
    ap.add_argument('--warmup-frames',type=int,default=20)
    ap.add_argument('--record-v1',action='store_true')
    ap.add_argument('--progress-every',type=int,default=5)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--plan-only',action='store_true')
    args=ap.parse_args()
    if args.progress_every<1:ap.error('progress-every must be positive')
    if args.backend=='numpy' and args.device!='cpu':ap.error('numpy requires --device cpu')
    pkg=ROOT/PACKAGE;freeze=load(pkg/'freeze.json')
    for name,digest in freeze['files_sha256'].items():
        if file_sha256(pkg/name)!=digest:raise ValueError(f'frozen parameter changed: {name}')
    for name,digest in freeze['source_sha256'].items():
        if file_sha256(ROOT/name)!=digest:raise ValueError(f'frozen implementation changed: {name}; sync matching src/')
    candidate=load(pkg/'candidate_model.json');gate=load(pkg/'gate.json');cfg=load(pkg/'mstd_config.json')
    dat=stimulus_path(args.case);info=inspect_stimulus(dat);meta=load(dat.with_suffix('.dat.json'));digest=file_sha256(dat)
    for key in ['width','height','frames','channels']:
        if info[key]!=meta[key]:raise ValueError(f'input metadata mismatch: {key}')
    if digest!=meta['stimulus_sha256']:raise ValueError('stimulus checksum mismatch')
    if meta['frame_ms']!=104:raise ValueError('expected native prepared104ms input')
    if load(dat.parent/meta['intrinsics_file'])!=meta['intrinsics_px']:raise ValueError('intrinsics mismatch')
    truth=[json.loads(s) for s in (dat.parent/meta['truth_file']).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if len(truth)!=info['frames'] or any(t['frame']!=i or abs(t['input_time_s']-i*.104)>1e-8 for i,t in enumerate(truth)):raise ValueError('truth/frame mapping mismatch')
    if not (dat.parent/meta['frame_map']).is_file():raise FileNotFoundError(meta['frame_map'])
    frames=info['frames'] if args.max_frames is None else args.max_frames
    if not 0<frames<=info['frames'] or not 0<=args.warmup_frames<frames:ap.error('need 0 <= warmup < processed frames <= input frames')
    w,h=info['width'],info['height'];dt=meta['frame_ms']/1000
    cfg['intrinsics']=meta['intrinsics_px'] # geometric calibration only, not pose truth
    cfg['mstd_dynamics']['max_step_s']=.001
    plan=dict(case=args.case,stimulus=dat.relative_to(ROOT).as_posix(),stimulus_sha256=digest,
        stimulus_id=meta['stimulus_id'],frames=frames,input_frames=info['frames'],width=w,height=h,frame_ms=meta['frame_ms'],warmup_frames=args.warmup_frames,
        branches=BRANCHES,v1_backend=args.backend,v1_device=args.device,readout_device='cpu',mstd_device='cpu',spiking=False,
        parameter_package=PACKAGE,parameter_hashes=freeze['files_sha256'],training=False,feedback=False,extra_competition=False,
        v1_center_delay_frames=4,domain_shift='trained80x80/50ms; KITTI resolution, FOV, pixel displacement and104ms cadence differ',
        timing='Primary GT original frame; also fixed delay4 centered reference and forward/short GT sensitivity; no optimized shift',
        gt_use='offline scoring only; no dense local optical flow GT; no oracle direction branch',
        scope='Full prepared clip, frozen continuous research branch; not full KITTI drive, spiking MT EI, speed or SLAM pose',
        record_v1=args.record_v1,estimated_monitor_bytes=frames*w*h*(2*2+2*8+2)*4+(frames*w*h*84*4 if args.record_v1 else 0))
    if args.plan_only:print(json.dumps(plan,ensure_ascii=False,indent=2));return
    # Validate requested execution device before creating an output directory.
    v1=MotionEnergyV1(w,h,dt,args.backend,args.device,V1Config(**gate['feature_signature']['v1_config']))
    spec=V1Spec(w,h,tuple(DIRECTIONS),**cfg['intrinsics'])
    net=TensorMSTd(ArrayOps(),spec,horizontal_centers(spec,np.linspace(-20,20,cfg['mstd_template_count'])),DynamicsConfig(**cfg['mstd_dynamics']),ValidityConfig(**cfg['mstd_validity']),ReadoutConfig(**cfg['mstd_readout']))
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:22]
    mode='py_rate_hybrid_cuda' if args.device.startswith('cuda') else 'py_rate_cpu'
    out=args.output or ROOT/'experiments/validation'/f'{stamp}__{args.case}_residual_{w}x{h}_f{frames:06d}__{mode}__r01'
    if not out.is_absolute():out=ROOT/out
    out=out.resolve();out.relative_to(ROOT) # registry requires project-relative runs
    out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'plan.json',plan);dump_json(out/'mstd_config.json',cfg);dump_json(out/'v1_config.json',v1.provenance());dump_json(out/'completion.json',dict(complete=False))
    shutil.copy2(__file__,out/'source_snapshot.py');shutil.copytree(pkg,out/'parameters')
    shutil.copy2(dat.with_suffix('.dat.json'),out/'stimulus_metadata.json');shutil.copy2(dat.parent/meta['truth_file'],out/'truth.jsonl');shutil.copy2(dat.parent/meta['frame_map'],out/'frame_map.csv')
    arrays={};layouts={'mt_vectors':([frames,2,2,h,w],'FBCYX'), 'mt_activity':([frames,2,8,h,w],'FBDYX'), 'motion_gate':([frames,2,h,w],'FCYX')}
    for name,(shape,layout) in layouts.items():
        folder=out/'monitors'/name;folder.mkdir(parents=True)
        arrays[name]=np.memmap(folder/'values.f32',mode='w+',dtype='<f4',shape=tuple(shape))
    recorder=RawWriter(out/'monitors/v1',w,h,dt,dict(v1.provenance(),stimulus_sha256=digest)) if args.record_v1 else None
    solver=RateConstraints();reduced=[];started=time.monotonic();delta=0.;success=False
    try:
        for i,im in iter_stimulus(dat,frames):
            raw=v1.ops.host(v1.step(im,i*dt))
            if recorder:recorder.append(raw)
            fields,support,score,keep=fields_from_v1(raw,candidate,gate,solver)
            amplitude=np.linalg.norm(support,axis=0)
            delta=max(delta,float(abs(np.linalg.norm(fields,axis=1)-amplitude).max()))
            if delta>1e-12:raise ValueError('frozen amplitude changed')
            arrays['mt_vectors'][i]=fields
            # Half-wave synthesis factor1/2 makes sum_d activity_d*unit_d == field.
            arrays['mt_activity'][i]=np.moveaxis(eight_activity(np.moveaxis(fields,1,-1))/2,-1,1)
            arrays['motion_gate'][i]=np.stack([score,keep])
            reduced.append(reduce_fields(net,list(fields),[support,support]))
            if i==0 or (i+1)%args.progress_every==0 or i+1==frames:
                elapsed=time.monotonic()-started
                print(f'[progress] {i+1}/{frames}; elapsed={elapsed:.1f}s; remaining~{elapsed/(i+1)*(frames-i-1):.1f}s',flush=True)
        success=True
    finally:
        for a in arrays.values():a.flush()
        if recorder:recorder.close(success)
    rows=[]
    states=replay(net,reduced,dt)
    def number(value):return float(value) if value is not None and np.isfinite(value) else None
    for i,state in enumerate(states):
        rows.append(dict(frame=i,source_frame=truth[i]['source_frame'],input_time_s=i*dt,available_time_s=(i+1)*dt,
            center_frame=i-4,center_history_complete=i>=4,warmup=i<args.warmup_frames,
            gt_heading_deg=number(truth[i].get('expected_heading_deg')),
            gt_center_delay4_deg=number(truth[max(0,i-4)].get('expected_heading_deg')),
            gt_short_deg=number(truth[i].get('heading_short_window_deg')),
            gt_forward_deg=number(truth[i].get('heading_forward_interval_deg')),branches=dict(zip(BRANCHES,state))))
    with (out/'estimates.jsonl').open('x',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
    summary={window:{b:summarize(rows,b,start) for b in BRANCHES} for window,start in [('stable',args.warmup_frames),('all_frames',0)]}
    summary['reference_sensitivity']={target:{b:summarize(rows,b,args.warmup_frames,target) for b in BRANCHES} for target in ['gt_center_delay4_deg','gt_short_deg','gt_forward_deg']}
    common=[r for r in rows[args.warmup_frames:] if r['gt_heading_deg'] is not None and all(r['branches'][b]['valid'] for b in BRANCHES)]
    summary['common_valid']=dict(frames=len(common),mae_deg={b:float(np.mean([abs(r['branches'][b]['alpha_x_deg']-r['gt_heading_deg']) for r in common])) if common else None for b in BRANCHES})
    for name,(shape,layout) in layouts.items():
        folder=out/'monitors'/name
        dump_json(folder/'metadata.json',dict(dtype='float32-le',shape=shape,layout=layout,frame_ms=meta['frame_ms'],v1_center_delay_frames=4,branch_names=BRANCHES if name!='motion_gate' else None,
            channel_names=(['score','keep'] if name=='motion_gate' else (['image_x_right','image_y_down'] if name=='mt_vectors' else ['right','up_right','up','up_left','left','down_left','down','down_right'])),
            directions_rad=DIRECTIONS.tolist(),units='dimensionless; not Hz or speed',stimulus_sha256=digest,values_sha256=file_sha256(folder/'values.f32')))
    if any(file_sha256(ROOT/p)!=s for p,s in freeze['source_sha256'].items()):raise ValueError('source changed during run')
    dump_json(out/'summary.json',summary);dump_json(out/'verification.json',dict(input_sha256=digest,amplitude_max_delta=delta,frozen_parameters=True,no_gt_actual_selection=True))
    dump_json(out/'completion.json',dict(complete=True,frames=frames,wall_seconds=time.monotonic()-started,full_prepared_clip=frames==info['frames']))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[freeze['fit_id']],stimulus_ids=[meta['stimulus_id']],input_paths=[plan['stimulus']],input_sha256=digest,notes=plan['scope']+'; '+plan['domain_shift']))
    print(json.dumps(dict(output=str(out),summary=summary['stable']),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
