"""V1 on requested device; frozen continuous readout/MSTd on CPU; no training."""
import argparse,json,sys,shutil
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import GATE,load,model,vectors
from run_heading_weight_controls import advance,summarize
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.v1_recording import iter_stimulus,dump_json
from mstd.readout_pooling import SpatialReadoutPool
from mstd.learned_readout import predict,eight_activity
from mstd.motion_validity import scores
from mstd.mstd_weighting import heading_input
from mstd.localization import projected_activity,rate_activity,sample_field
from mstd.projection import load_projection
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig
from mstd.calibration import file_sha256,inspect_stimulus
from run_mt_spatial_controls import register_run

BRANCHES=('old','native_gated','equal_gated','reference_gated')

def point_targets(truth,center,w,h):
    current=truth[center]['sparse_flow_to_next_frame'];previous={p['id']:p for p in truth[center-1]['sparse_flow_to_next_frame']}
    xy=[];flow=[];identities=[]
    for p in current:
        before=previous.get(p['id'])
        if before is None or before['du_px'] is None:continue
        u,v=p['u_px'],p['v_px']
        if not (6<=u<w-6 and 6<=v<h-6):continue
        if max(abs(before['u_px']+before['du_px']-u),abs(before['v_px']+before['dv_px']-v))>1e-6:raise ValueError('point identity truth mismatch')
        xy.append([u,v]);flow.append([before['du_px'],before['dv_px']]);identities.append(p['id'])
    xy=np.asarray(xy).reshape(-1,2);flow=np.asarray(flow).reshape(-1,2)
    allxy=np.array([[p['u_px'],p['v_px']] for p in current]).reshape(-1,2)
    if len(xy) and len(allxy)>1:
        nearest=np.sqrt(np.partition(((xy[:,None]-allxy[None])**2).sum(axis=-1),1,axis=1)[:,1])
    else:nearest=np.full(len(xy),np.inf)
    return xy,flow,np.asarray(identities),nearest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--backend',choices=['numpy','torch'],default='torch');p.add_argument('--device',default='cuda')
    p.add_argument('--smoke',action='store_true');p.add_argument('--plan-only',action='store_true')
    args=p.parse_args();manifest=args.manifest if args.manifest.is_absolute() else ROOT/args.manifest
    suite=load(manifest);gate=load(ROOT/GATE);checkpoint=file_sha256(ROOT/GATE)
    if checkpoint!='98b18322b188680a8da1c2d7a9cba7469098d9b0964324bdec123bafc266e71f':raise ValueError('checkpoint changed')
    for filename,key in [('v1.py','v1_source_hash'),('readout_pooling.py','pool_source_hash')]:
        if file_sha256(ROOT/'src/mstd'/filename)!=gate['feature_signature'][key]:raise ValueError('frozen feature source changed')
    cases=suite['cases'][:1] if args.smoke else suite['cases'];frames=24 if args.smoke else suite['protocol']['frames']
    for c in cases:
        for key in ('stimulus','truth','world'):
            if file_sha256(manifest.parent/c[key])!=c[key+'_sha256']:raise ValueError('input checksum mismatch')
        info=inspect_stimulus(manifest.parent/c['stimulus'])
        if (info['frames'],info['width'],info['height'])!=(c['frames'],c['width'],c['height']):raise ValueError('DAT geometry mismatch')
    plan=dict(manifest=manifest.relative_to(ROOT).as_posix(),manifest_sha256=file_sha256(manifest),gate_sha256=checkpoint,
        case_count=len(cases),frames_per_case=frames,smoke=args.smoke,v1_backend=args.backend,v1_device=args.device,
        readout_backend='numpy/cpu',mstd_backend='numpy/cpu',training=False,frozen_weights=True,branches=list(BRANCHES),
        protocol=suite['protocol'],timing='Local analytic flow previous->center at center coordinates; center=processed_frame-4; no lag optimization',
        samples='Bilinear field samples at persistent point centers; report nearest-neighbor isolation3px and5px; no dense per-pixel GT claim')
    if args.plan_only:print(json.dumps(plan,indent=2));return
    if args.backend=='torch':
        import torch
        torch.set_num_threads(1)
        if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no fallback')
    camera=suite['protocol']['camera'];w,h=camera['width'],camera['height'];dt=suite['protocol']['frame_ms']/1000
    v1=MotionEnergyV1(w,h,dt,args.backend,args.device);op=v1.ops;pool=SpatialReadoutPool(op,w,h,gate['direction_readout']['radius'])
    if v1.provenance()['config']!=gate['feature_signature']['v1_config']:raise ValueError('frozen V1 config mismatch')
    projection=load_projection(ROOT/'configs/v1_projection.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]
    rid=f'{stamp}__heading_reliability'+('_smoke' if args.smoke else '')+f'__py_rate_{"cuda" if args.device.startswith("cuda") else "cpu"}__r01'
    out=ROOT/('experiments/scratch' if args.smoke else 'experiments/validation')/rid;out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'protocol.json',plan);dump_json(out/'gate.json',gate);shutil.copy2(__file__,out/'tool_snapshot.py')
    summary={};ops=ArrayOps()
    for c in cases:
        folder=out/c['name'];folder.mkdir();truth=[json.loads(s) for s in (manifest.parent/c['truth']).read_text().splitlines()]
        cfg=dict(intrinsics=c['intrinsics'],mstd_template_count=9,mstd_dynamics=vars(DynamicsConfig()),
            mstd_validity=vars(ValidityConfig(mode='geometry_support')),mstd_readout=vars(ReadoutConfig(mode='local_quadratic')))
        dump_json(folder/'model_config.json',cfg);nets={b:model(ops,cfg,w,h) for b in BRANCHES};v1.reset();rows=[];local=[]
        with (folder/'estimates.jsonl').open('x',encoding='utf-8') as stream:
            for i,pixels in iter_stimulus(manifest.parent/c['stimulus'],max_frames=frames):
                rates=v1.step(pixels,i*dt);raw=op.host(rates)
                pooled=op.host(pool(rates.sum(dim=0) if op.torch else rates.sum(axis=0)))
                features=pooled.reshape(28,-1).T;head=predict(gate['direction_readout'],features)
                probability=scores(gate,features).reshape(h,w);mask=(probability>gate['threshold'])&(np.linalg.norm(head,axis=1).reshape(h,w)>1e-12)
                activity=rate_activity(eight_activity(head).T.reshape(8,h,w));new=vectors(activity)
                _,old_activity=projected_activity(raw,projection,1.5);old=vectors(old_activity)
                inputs=dict(old=heading_input(old,np.ones((h,w),bool)),native_gated=heading_input(new,mask),
                    equal_gated=heading_input(new,mask,'equal'),reference_gated=heading_input(new,mask,'reference',old))
                states={b:advance(nets[b],inputs[b],dt) for b in BRANCHES}
                row=dict(frame=i,gt_heading_deg=c['heading_deg'],input_time_s=i*dt,available_time_s=(i+1)*dt,branches=states)
                stream.write(json.dumps(row,allow_nan=False)+'\n');rows.append(row)
                if i>=20:
                    center=i-4;xy,flow,ids,nearest=point_targets(truth,center,w,h)
                    if len(xy):
                        field=sample_field(np.moveaxis(new,0,-1),xy);strength=np.linalg.norm(field,axis=1);displacement=np.linalg.norm(flow,axis=1)
                        cosine=np.sum(field*flow,axis=1)/np.maximum(strength*displacement,1e-12)
                        error=np.degrees(np.arccos(np.clip(cosine,-1,1)));error[(displacement<.05)|(strength<1e-12)]=np.nan
                        norm=sample_field(np.linalg.norm(head,axis=1).reshape(h,w),xy)
                        local.append(np.column_stack([np.full(len(xy),i),np.full(len(xy),center),ids,xy,nearest,displacement,norm,strength,
                            sample_field(probability,xy),sample_field(mask.astype(float),xy),error]))
                if (i+1)%20==0:print(f'[progress] {c["name"]}: {i+1}/{frames}',flush=True)
        values=np.concatenate(local) if local else np.empty((0,12))
        np.savez_compressed(folder/'local_samples.npz',values=values)
        columns=['processed_frame','center_frame','point_id','x','y','nearest_other_point_px','displacement_px','head_norm',
                 'mt_strength','motion_gate_score','bilinear_gate_retention','direction_error_deg']
        dump_json(folder/'local_metadata.json',dict(columns=columns,rows=len(values),direction_error_nan='Static/very-small displacement or undefined prediction',
            primary_mask='nearest_other_point_px>=3 and displacement_px>=.05; sensitivity isolation>=5',case=c))
        result={b:summarize(rows,b,c['heading_deg'] is not None) for b in BRANCHES}
        summary[c['name']]=dict(seed=c['seed'],heading_deg=c['heading_deg'],branches=result,local_samples=len(values))
        dump_json(folder/'summary.json',summary[c['name']])
    dump_json(out/'summary.json',summary)
    if file_sha256(ROOT/GATE)!=checkpoint:raise ValueError('frozen model changed')
    register_run(out,dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=[gate['fit_run_id']],
        stimulus_ids=[suite['id']],input_paths=[manifest.relative_to(ROOT).as_posix(),GATE],input_sha256=plan['manifest_sha256'],
        notes='Smoke only, no full-suite claim' if args.smoke else 'Fresh paired headings, sparse analytic local motion, frozen models, no reliability fit.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
