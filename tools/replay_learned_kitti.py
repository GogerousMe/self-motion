"""Frozen continuous readout/MSTd on saved KITTI V1; CPU, no V1 recomputation."""
import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import (GATE,load,model,advance,vectors)
from mstd.v1_recording import raw_info,iter_raw,dump_json
from mstd.v1 import ArrayOps
from mstd.readout_pooling import SpatialReadoutPool
from mstd.learned_readout import predict,eight_activity
from mstd.motion_validity import scores
from mstd.localization import projected_activity,rate_activity
from mstd.projection import load_projection
from mstd.mstd import DynamicsConfig
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run

DEFAULT='experiments/validation/20261109_234047__kitti04_f000153_f000232_160x48_f000080__py_spike_cuda__s0043__r01'
BRANCHES=('legacy_continuous','learned','learned_gated')

def resolve(path):
    path=Path(path)
    return path if path.is_absolute() else ROOT/path

def summarize(rows,branch):
    stable=rows[20:];chosen=[r for r in stable if r['branches'][branch]['bearing_valid']]
    mae=lambda a:float(np.mean(a)) if len(a) else None
    return dict(frames=len(stable),valid_frames=len(chosen),valid_fraction=len(chosen)/len(stable),
        candidate_mae_deg=mae([abs(r['branches'][branch]['candidate_deg']-r['gt_heading_deg']) for r in stable]),
        formal_mae_deg=mae([abs(r['branches'][branch]['alpha_x_deg']-r['gt_heading_deg']) for r in chosen]),
        constant_zero_mae_all_deg=mae([abs(r['gt_heading_deg']) for r in stable]),
        constant_zero_mae_accepted_deg=mae([abs(r['gt_heading_deg']) for r in chosen]),
        candidate_mae_delay4_reference_deg=mae([abs(r['branches'][branch]['candidate_deg']-r['gt_center_delay4_deg']) for r in stable]),
        mean_gate_fraction=mae([r['gate_pixel_fraction'] for r in stable]))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default=DEFAULT)
    parser.add_argument('--gate',default=GATE)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    source=resolve(args.source);gatepath=resolve(args.gate)
    cfg=load(source/'model_config.json');meta=raw_info(source/'monitors/v1');gate=load(gatepath)
    # Earlier saved configs omit dynamics; the original entry point used these defaults.
    cfg=dict(cfg,mstd_dynamics=cfg.get('mstd_dynamics',vars(DynamicsConfig())))
    if meta['frames']<=20:raise ValueError('need >20 frames')
    if file_sha256(gatepath)!='98b18322b188680a8da1c2d7a9cba7469098d9b0964324bdec123bafc266e71f':raise ValueError('frozen gate changed')
    if meta['provenance']['config']!=gate['feature_signature']['v1_config']:raise ValueError('V1 profile mismatch')
    if not np.isclose(cfg['frame_ms'],meta['frame_interval_s']*1000):raise ValueError('V1/config frame interval mismatch')
    datname=Path(cfg['input']['path'].replace('\\','/')).name
    matches=list((ROOT/'input/stimuli/natural/kitti').glob('*/'+datname))
    if len(matches)!=1:raise ValueError('unique local KITTI stimulus required')
    dat=matches[0];stim=load(dat.with_suffix('.dat.json'))
    truthpath=dat.parent/stim['truth_file']
    truth=[json.loads(s) for s in truthpath.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if len(truth)!=meta['frames']:raise ValueError('truth/V1 frame count mismatch')
    datsha=file_sha256(dat)
    if datsha!=meta['provenance']['stimulus_sha256'] or datsha!=stim['stimulus_sha256']:raise ValueError('input checksum mismatch')
    if not all(np.isfinite(t['expected_heading_deg']) for t in truth):raise ValueError('missing heading truth')
    geometry=[meta['width'],meta['height']]
    plan=dict(source=str(source.relative_to(ROOT)),frames=meta['frames'],geometry=geometry,frame_ms=meta['frame_interval_s']*1000,
        gate_sha256=file_sha256(gatepath),stimulus=str(dat.relative_to(ROOT)),stimulus_sha256=datsha,
        truth_sha256=file_sha256(truthpath),warmup_frames=20,branches=list(BRANCHES),
        calibration_geometry=gate['feature_signature']['geometry'],calibration_frame_ms=gate['feature_signature']['frame_ms'],
        domain_shift=True,training=False,retiming=False,
        scope='Exploratory frozen continuous readout; frame-held replay; not spiking MT, no dense-flow GT',
        feedback=False,extra_mt_competition=False,
        normalization='activity/(1+sum(activity)); dimensionless, not Hz',
        timing='GT expected_heading_deg at original index; also report fixed f-4 sensitivity, no fitted shift',
        gate_rule='score > frozen threshold and norm(v_hat)>1e-12')
    if args.plan_only:
        print(json.dumps(plan,indent=2,ensure_ascii=False));return
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]
    out=resolve(args.output) if args.output else ROOT/'experiments/validation'/f'{stamp}__kitti04_learned_replay_{geometry[0]}x{geometry[1]}__py_rate_cpu__r01'
    out.mkdir(parents=True,exist_ok=False)
    plan['v1_sha256']=file_sha256(source/'monitors/v1/rates.f32')
    dump_json(out/'protocol.json',plan);dump_json(out/'gate.json',gate)
    dump_json(out/'source_config.json',cfg);dump_json(out/'v1_metadata.json',meta)
    for name,path in [('tool_snapshot.py',Path(__file__)),('bridge_snapshot.py',ROOT/'tools/check_learned_heading.py')]:shutil.copy2(path,out/name)
    ops=ArrayOps();w,h=geometry;pool=SpatialReadoutPool(ops,w,h,gate['direction_readout']['radius'])
    projection=load_projection(ROOT/'configs/v1_projection.json',cfg['projection'])
    networks={b:model(ops,cfg,w,h) for b in BRANCHES};rows=[]
    arrays={b:np.memmap(out/(b+'.f32'),mode='w+',dtype='<f4',shape=(meta['frames'],8,h,w)) for b in BRANCHES}
    with (out/'estimates.jsonl').open('x',encoding='utf-8') as stream:
        for i,raw in enumerate(iter_raw(source/'monitors/v1')):
            features=pool(raw.sum(axis=0)).reshape(28,-1).T
            v=predict(gate['direction_readout'],features);score=scores(gate,features)
            mask=(score>gate['threshold'])&(np.linalg.norm(v,axis=1)>1e-12)
            learned=rate_activity(eight_activity(v).T.reshape(8,h,w))
            _,legacy=projected_activity(raw,projection,cfg['spiking']['input_weight'])
            activity=dict(legacy_continuous=legacy,learned=learned,learned_gated=learned*mask.reshape(1,h,w))
            row=dict(frame=i,source_frame=truth[i]['source_frame'],input_time_s=i*meta['frame_interval_s'],
                available_time_s=(i+1)*meta['frame_interval_s'],gt_heading_deg=truth[i]['expected_heading_deg'],
                gt_center_delay4_deg=truth[max(0,i-4)]['expected_heading_deg'],gate_pixel_fraction=float(mask.mean()),
                branches={b:advance(networks[b],vectors(activity[b]),meta['frame_interval_s']) for b in BRANCHES})
            for b in BRANCHES:arrays[b][i]=activity[b]
            stream.write(json.dumps(row,allow_nan=False)+'\n');rows.append(row)
            if (i+1)%20==0:print(f'[progress] {i+1}/{meta["frames"]}',flush=True)
    for a in arrays.values():a.flush()
    dump_json(out/'activity_metadata.json',dict(layout='TDYX',dtype='float32-le',units='dimensionless normalized direction evidence, not Hz',
        shape=[meta['frames'],8,h,w],frame_interval_s=meta['frame_interval_s'],directions_rad=projection.directions_rad,files={b:b+'.f32' for b in BRANCHES}))
    summary={b:summarize(rows,b) for b in BRANCHES}
    paired={}
    for b in BRANCHES[1:]:
        common=[r for r in rows[20:] if r['branches']['legacy_continuous']['bearing_valid'] and r['branches'][b]['bearing_valid']]
        paired[b]=dict(frames=len(common),old_mae_deg=float(np.mean([abs(r['branches']['legacy_continuous']['alpha_x_deg']-r['gt_heading_deg']) for r in common])) if common else None,
            new_mae_deg=float(np.mean([abs(r['branches'][b]['alpha_x_deg']-r['gt_heading_deg']) for r in common])) if common else None)
    dump_json(out/'summary.json',dict(branches=summary,paired=paired))
    lines=['# KITTI frozen learned readout replay','',plan['scope'],'',
        '| Branch | Candidate MAE deg | Formal MAE deg | Valid | Zero baseline (all frames) deg |',
        '|---|---:|---:|---:|---:|']
    fmt=lambda x:'--' if x is None else f'{x:.4f}'
    for b,m in summary.items():lines.append(f'| {b} | {fmt(m["candidate_mae_deg"])} | {fmt(m["formal_mae_deg"])} | {m["valid_frames"]}/{m["frames"]} | {fmt(m["constant_zero_mae_all_deg"])} |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[source.name,gatepath.parents[1].name],
        stimulus_ids=[stim['stimulus_id']],input_paths=[str(dat.relative_to(ROOT))],input_sha256=datsha,
        notes='Frozen continuous KITTI replay, no V1 recomputation, domain shift explicitly retained; no acceptance threshold tuning.'))
    print(json.dumps(dict(output=str(out),summary=summary),indent=2),flush=True)

if __name__=='__main__':main()
