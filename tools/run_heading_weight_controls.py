"""Frozen direction/gate; isolate spatial heading weights on five saved cases."""
import argparse
from collections import Counter
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import shutil,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import SOURCE,GATE,BUNDLE,NAMES,load,model,vectors
from mstd.v1 import ArrayOps
from mstd.v1_recording import raw_info,iter_raw,dump_json
from mstd.readout_pooling import SpatialReadoutPool
from mstd.learned_readout import predict,eight_activity
from mstd.motion_validity import scores
from mstd.localization import projected_activity,rate_activity
from mstd.projection import load_projection
from mstd.mstd_weighting import heading_input
from mstd.readout import heading_readout
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run

CONTROL_REFERENCE='experiments/validation/20261119_155425_862__learned_heading_bridge__py_rate_cpu__r01'
KITTI='experiments/validation/20261119_161212_330__kitti04_learned_replay_160x48__py_rate_cpu__r01'
BRANCHES=('old','new_ungated','new_native_gated','new_equal_gated','new_reference_gated')

def readlines(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def advance(net,mt,dt):
    state=net.step(mt,dt)
    state['candidate_deg']=heading_readout(state['activity'],net.centers,net.spec,state['winner_index'],True,net.readout_config)['alpha_x_deg']
    return state

def summarize(rows,branch,truth_defined):
    evaluated=rows[20:];accepted=[r for r in evaluated if r['branches'][branch]['bearing_valid']]
    average=lambda a:float(np.mean(a)) if a else None
    result=dict(frames=len(evaluated),valid_frames=len(accepted),valid_fraction=len(accepted)/len(evaluated),
        mean_evidence=average([r['branches'][branch]['mt_evidence'] for r in evaluated]),
        mean_active_fraction=average([r['branches'][branch]['validity']['active_fraction'] for r in evaluated]),
        rejection_counts=dict(Counter(reason for r in evaluated for reason in r['branches'][branch]['validity']['rejected_by'])))
    if truth_defined:
        result.update(candidate_mae_deg=average([abs(r['branches'][branch]['candidate_deg']-r['gt_heading_deg']) for r in evaluated]),
            formal_mae_deg=average([abs(r['branches'][branch]['alpha_x_deg']-r['gt_heading_deg']) for r in accepted]),
            zero_baseline_mae_deg=average([abs(r['gt_heading_deg']) for r in evaluated]))
    else:result['static_false_publish_fraction']=len(accepted)/len(evaluated)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan-only',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();gate=load(ROOT/GATE);checkpoint_hash=file_sha256(ROOT/GATE)
    if checkpoint_hash!='98b18322b188680a8da1c2d7a9cba7469098d9b0964324bdec123bafc266e71f':raise ValueError('frozen checkpoint changed')
    for filename,key in [('v1.py','v1_source_hash'),('readout_pooling.py','pool_source_hash')]:
        if file_sha256(ROOT/'src/mstd'/filename)!=gate['feature_signature'][key]:raise ValueError('feature recipe changed')
    cases={c['name']:c for c in load(ROOT/SOURCE/'plan.json')['cases']};descriptions={}
    for name in NAMES:
        folder=ROOT/SOURCE/name;meta=raw_info(folder/'monitors/v1');cfg=load(folder/'model_config.json');case=cases[name]
        if meta['provenance']['config']!=gate['feature_signature']['v1_config']:raise ValueError('V1 profile differs')
        if meta['provenance']['stimulus_sha256']!=case['stimulus_sha256']:raise ValueError('V1/input mismatch')
        if file_sha256(ROOT/BUNDLE/case['truth'])!=case['truth_sha256']:raise ValueError('truth changed')
        descriptions[name]=dict(kind='controlled',folder=folder,meta=meta,cfg=cfg,case=case,
            reference=ROOT/CONTROL_REFERENCE/name/'estimates.jsonl')
    km=load(ROOT/KITTI/'activity_metadata.json');kp=load(ROOT/KITTI/'protocol.json')
    for filename in km['files'].values():
        if (ROOT/KITTI/filename).stat().st_size!=int(np.prod(km['shape']))*4:raise ValueError('KITTI activity size mismatch')
    descriptions['kitti04']=dict(kind='kitti',folder=ROOT/KITTI,meta=km,cfg=load(ROOT/KITTI/'source_config.json'),
        reference=ROOT/KITTI/'estimates.jsonl')
    plan=dict(cases=list(descriptions),branches=list(BRANCHES),gate_path=GATE,gate_sha256=checkpoint_hash,
        training=False,parameter_search=False,backend='numpy',device='cpu',warmup_frames=20,
        weighting='native: original norm; equal: unit norm; reference: old local norm, diagnostic only',
        support='All three gated modes retain IDENTICAL learned gated evidence and active fraction; neither is inferred from unit/reference scoring weights',
        uniform_score='Calculated using the same scoring weights as radial templates',
        timing='Frame-held replay, Euler1ms; original indices; no fitted temporal alignment',
        scope='Development controls, no independent acceptance or spiking-MT claim',
        frozen_mstd='templates, intrinsics, dynamics and validity thresholds copied from source configs')
    if args.plan_only:print(json.dumps(plan,indent=2));return
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]
    out=args.output or ROOT/'experiments/validation'/f'{stamp}__heading_weight_controls__py_rate_cpu__r01'
    if not out.is_absolute():out=ROOT/out
    out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'protocol.json',plan);dump_json(out/'gate.json',gate)
    for filename,path in [('tool_snapshot.py',Path(__file__)),('weighting_snapshot.py',ROOT/'src/mstd/mstd_weighting.py'),
                          ('tensor_pipeline_snapshot.py',ROOT/'src/mstd/tensor_pipeline.py')]:shutil.copy2(path,out/filename)
    ops=ArrayOps();projection=load_projection(ROOT/'configs/v1_projection.json');summary={};source_hashes={}
    for name,description in descriptions.items():
        target=out/name;target.mkdir();cfg=description['cfg'];meta=description['meta'];folder=description['folder']
        dump_json(target/'source_config.json',cfg);dump_json(target/'source_metadata.json',meta)
        previous=readlines(description['reference']);t=len(previous)
        if description['kind']=='controlled':
            w,h=meta['width'],meta['height'];dt=meta['frame_interval_s'];pool=SpatialReadoutPool(ops,w,h,gate['direction_readout']['radius'])
            source_hashes[name]={'v1':file_sha256(folder/'monitors/v1/rates.f32')}
            truth=readlines(ROOT/BUNDLE/description['case']['truth'])
            def frames():
                for i,raw in enumerate(iter_raw(folder/'monitors/v1')):
                    features=pool(raw.sum(axis=0)).reshape(28,-1).T;v=predict(gate['direction_readout'],features)
                    mask=((scores(gate,features)>gate['threshold'])&(np.linalg.norm(v,axis=1)>1e-12)).reshape(h,w)
                    learned=rate_activity(eight_activity(v).T.reshape(8,h,w))
                    _,old=projected_activity(raw,projection,cfg['spiking']['input_weight'])
                    gt=None if description['case']['kind']=='cloud_static' else truth[i]['camera']['heading_camera_deg']
                    yield vectors(old),vectors(learned),mask,gt
            mapping={'old':'legacy_r0','new_ungated':'learned','new_native_gated':'learned_gated'}
        else:
            t,_,h,w=meta['shape'];dt=meta['frame_interval_s']
            arrays={b:np.memmap(folder/f,mode='r',dtype='<f4',shape=tuple(meta['shape'])) for b,f in meta['files'].items()}
            source_hashes[name]={b:file_sha256(folder/f) for b,f in meta['files'].items()}
            def frames():
                for i in range(t):
                    yield vectors(arrays['legacy_continuous'][i]),vectors(arrays['learned'][i]),arrays['learned_gated'][i].sum(axis=0)>1e-12,previous[i]['gt_heading_deg']
            mapping={'old':'legacy_continuous','new_ungated':'learned','new_native_gated':'learned_gated'}
        networks={b:model(ops,cfg,w,h) for b in BRANCHES};rows=[];samples={}
        with (target/'estimates.jsonl').open('x',encoding='utf-8') as stream:
            for i,(old,new,mask,gt) in enumerate(frames()):
                ungated=np.ones((h,w),bool)
                inputs=dict(old=heading_input(old,ungated),new_ungated=heading_input(new,ungated),
                    new_native_gated=heading_input(new,mask),new_equal_gated=heading_input(new,mask,'equal'),
                    new_reference_gated=heading_input(new,mask,'reference',old))
                states={b:advance(networks[b],inputs[b],dt) for b in BRANCHES}
                for b,prior in mapping.items():
                    np.testing.assert_allclose(states[b]['activity'],previous[i]['branches'][prior]['activity'],atol=2e-6,rtol=2e-6)
                    if states[b]['bearing_valid']!=previous[i]['branches'][prior]['bearing_valid']:raise ValueError('baseline validity changed')
                for b in ('new_equal_gated','new_reference_gated'):
                    if states[b]['mt_evidence']!=states['new_native_gated']['mt_evidence']:raise ValueError('evidence changed')
                    if states[b]['validity']['active_fraction']!=states['new_native_gated']['validity']['active_fraction']:raise ValueError('support changed')
                row=dict(frame=i,input_time_s=i*dt,available_time_s=(i+1)*dt,gt_heading_deg=gt,
                         gate_fraction=float(mask.mean()),branches=states)
                stream.write(json.dumps(row,allow_nan=False)+'\n');rows.append(row)
                if i in (25,49,70):
                    for b in ('new_native_gated','new_equal_gated','new_reference_gated'):
                        samples[f'f{i:03d}_{b}']=inputs[b]['vectors'].astype('f4')
                    samples[f'f{i:03d}_support']=inputs['new_native_gated']['support_vectors'].astype('f4')
                if (i+1)%20==0:print(f'[progress] {name} {i+1}/{t}',flush=True)
        if len(rows)!=t:raise ValueError('incomplete replay')
        np.savez_compressed(target/'sample_fields.npz',**samples)
        result={b:summarize(rows,b,rows[20]['gt_heading_deg'] is not None) for b in BRANCHES}
        paired={}
        if rows[20]['gt_heading_deg'] is not None:
            for b in ('new_equal_gated','new_reference_gated'):
                common=[r for r in rows[20:] if r['branches'][b]['bearing_valid'] and r['branches']['new_native_gated']['bearing_valid']]
                paired[b]=dict(frames=len(common),native_mae_deg=float(np.mean([abs(r['branches']['new_native_gated']['alpha_x_deg']-r['gt_heading_deg']) for r in common])) if common else None,
                    alternative_mae_deg=float(np.mean([abs(r['branches'][b]['alpha_x_deg']-r['gt_heading_deg']) for r in common])) if common else None)
        summary[name]=dict(branches=result,paired=paired);dump_json(target/'summary.json',summary[name])
    if file_sha256(ROOT/GATE)!=checkpoint_hash:raise ValueError('checkpoint modified during replay')
    dump_json(out/'source_checksums.json',source_hashes);dump_json(out/'summary.json',summary)
    lines=['# Frozen direction/gate: spatial heading-weight controls','',
        'All gated modes use the same original evidence/support. Equal weights affect scoring only. No training or parameter search.','',
        '| Case | Branch | Candidate MAE deg | Formal MAE deg | Valid | Mean evidence | Active fraction |',
        '|---|---|---:|---:|---:|---:|---:|']
    fmt=lambda x:'--' if x is None else f'{x:.4f}'
    for name,result in summary.items():
        for b,m in result['branches'].items():
            lines.append(f'| {name} | {b} | {fmt(m.get("candidate_mae_deg"))} | {fmt(m.get("formal_mae_deg"))} | {m["valid_frames"]}/{m["frames"]} | {m["mean_evidence"]:.4f} | {m["mean_active_fraction"]:.4f} |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',
        parent_run_ids=[Path(CONTROL_REFERENCE).name,Path(KITTI).name],stimulus_ids=list(NAMES)+['kitti04_f000153_f000232'],
        input_paths=[SOURCE,KITTI,GATE],input_sha256=source_hashes,
        notes='Spatial heading-weight controls with frozen learned direction/gate and identical evidence/support; local CPU saved-V1 replay.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
