"""Frozen V1 direction readout to existing MSTd: controlled frame-held replay.

No training, no spiking simulation, no parameter search. Native stored estimates
are historical references; replayed fields are held for each 50 ms frame.
"""
import argparse
from datetime import datetime, timezone, timedelta
import json
import shutil
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():
    ROOT = Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from mstd.v1 import ArrayOps
from mstd.v1_recording import raw_info, iter_raw, dump_json
from mstd.readout_pooling import SpatialReadoutPool
from mstd.learned_readout import predict, eight_activity, UNITS, DIRECTIONS
from mstd.motion_validity import scores
from mstd.projection import load_projection
from mstd.localization import projected_activity, rate_activity
from mstd.data import V1Spec
from mstd.mstd import DynamicsConfig, horizontal_centers
from mstd.tensor_pipeline import TensorMSTd
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig, heading_readout
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run

SOURCE = 'experiments/validation/20261118_205709__layer_localization_r1__py_spike_cuda__s0043__r01'
GATE = 'experiments/validation/20261119_144053_104__v1mt_motion_gate_fit__py_rate_cpu__r01/fit/gate.json'
BUNDLE = 'input/stimuli/selfmotion/layer_localization__mixed__dt50ms__v01'
NAMES = ('r1_cloud_zero','r1_cloud_right7','r1_cloud_left7','r1_cloud_static')
BRANCHES = ('legacy_r0','legacy_r2','learned','learned_gated','direction_swap_r0','direction_swap_r2')

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def vectors(activity):
    return np.einsum('dyx,dc->cyx', activity, UNITS, optimize=True)

def swap_direction(original, learned):
    """Diagnostic only: retain original amplitude, substitute learned direction."""
    norm = np.linalg.norm(learned, axis=0)
    return learned*np.divide(np.linalg.norm(original,axis=0),norm,
                            out=np.zeros_like(norm),where=norm>1e-12)

def model(ops, cfg, width, height):
    spec = V1Spec(width,height,tuple(DIRECTIONS),**cfg['intrinsics'])
    centers = horizontal_centers(spec,np.linspace(-20,20,cfg['mstd_template_count']))
    dynamics = dict(cfg['mstd_dynamics'],max_step_s=.001)
    return TensorMSTd(ops,spec,centers,DynamicsConfig(**dynamics),
                     ValidityConfig(**cfg['mstd_validity']),ReadoutConfig(**cfg['mstd_readout']))

def advance(network, field, dt):
    evidence = float(np.linalg.norm(field,axis=0).mean())
    state = network.step(dict(vectors=field,evidence=evidence),dt)
    candidate = heading_readout(state['activity'],network.centers,network.spec,
                               state['winner_index'],True,network.readout_config)
    state['candidate_deg'] = candidate['alpha_x_deg']
    state['active_fraction'] = float((np.linalg.norm(field,axis=0)>=.02).mean())
    return state

def metrics(rows, branch, expected):
    states = [r['branches'][branch] for r in rows]
    valid = [s for s in states if s['bearing_valid']]
    out = dict(frames=len(states),valid_frames=len(valid),valid_fraction=len(valid)/len(states),
               mean_evidence=float(np.mean([s['mt_evidence'] for s in states])),
               mean_active_fraction=float(np.mean([s['active_fraction'] for s in states])))
    if expected is not None:
        error = [abs(s['candidate_deg']-expected) for s in states]
        out.update(candidate_mae_deg=float(np.mean(error)),candidate_bias_deg=float(np.mean([s['candidate_deg']-expected for s in states])),
                   formal_mae_deg=float(np.mean([abs(s['alpha_x_deg']-expected) for s in valid])) if valid else None,
                   formal_max_error_deg=max([abs(s['alpha_x_deg']-expected) for s in valid],default=None),
                   constant_zero_mae_deg=abs(expected))
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]
    out = args.output or ROOT/'experiments/validation'/f'{stamp}__learned_heading_bridge__py_rate_cpu__r01'
    if not out.is_absolute(): out = ROOT/out
    gate = load(ROOT/GATE); direction = gate['direction_readout']
    if file_sha256(ROOT/GATE) != '98b18322b188680a8da1c2d7a9cba7469098d9b0964324bdec123bafc266e71f':
        raise ValueError('frozen gate changed')
    for filename,key in [('v1.py','v1_source_hash'),('readout_pooling.py','pool_source_hash')]:
        if file_sha256(ROOT/'src/mstd'/filename)!=gate['feature_signature'][key]:
            raise ValueError('calibration feature implementation changed')
    plan = load(ROOT/SOURCE/'plan.json'); cases = {c['name']:c for c in plan['cases']}
    ops = ArrayOps(); projection = load_projection(ROOT/'configs/v1_projection.json')
    if not np.allclose(projection.directions_rad,DIRECTIONS): raise ValueError('direction convention mismatch')
    # Validate every source before creating a result directory.
    sources = {}
    for name in NAMES:
        folder = ROOT/SOURCE/name; case = cases[name]
        meta = raw_info(folder/'monitors/v1'); cfg = load(folder/'model_config.json')
        sig = gate['feature_signature']
        if ([meta['width'],meta['height']]!=sig['geometry'] or
            not np.isclose(meta['frame_interval_s']*1000,sig['frame_ms']) or
            meta['provenance']['config']!=sig['v1_config']):
            raise ValueError('V1 feature domain differs from calibration')
        for key, filename in [('stimulus_sha256',case['stimulus']),('truth_sha256',case['truth'])]:
            if file_sha256(ROOT/BUNDLE/filename)!=case[key]: raise ValueError('input/truth checksum mismatch')
        if meta['provenance']['stimulus_sha256']!=case['stimulus_sha256']: raise ValueError('V1/input mismatch')
        sources[name] = (folder,case,meta,cfg)
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'tool_snapshot.py')
    dump_json(out/'gate.json',gate)
    protocol = dict(schema='learned-heading-bridge-v1',training=False,source_run=SOURCE,
        gate_path=GATE,gate_sha256=file_sha256(ROOT/GATE),radius=direction['radius'],
        normalization='activity/(1+sum(activity)); dimensionless, not Hz',
        gate_rule='score > frozen threshold and norm(v_hat)>1e-12',
        branches=list(BRANCHES),direction_swap='legacy_r0/r2 amplitudes, learned ungated directions; diagnostic only',
        replay='frame held for 50ms; Euler 1ms; no intraframe spiking replay',
        center_delay_frames=4,retiming=False,warmup_frames=20,
        mstd_changed=False,source_hashes={p:file_sha256(ROOT/p) for p in
            ['tools/check_learned_heading.py','src/mstd/learned_readout.py','src/mstd/motion_validity.py','src/mstd/readout_pooling.py','src/mstd/tensor_pipeline.py']})
    dump_json(out/'protocol.json',protocol)
    summary = {}
    for name,(folder,case,meta,cfg) in sources.items():
        target=out/name;target.mkdir();dump_json(target/'source_config.json',cfg);dump_json(target/'v1_metadata.json',meta)
        w,h = meta['width'],meta['height'];pool=SpatialReadoutPool(ops,w,h,direction['radius'])
        networks = {b:model(ops,cfg,w,h) for b in BRANCHES}
        truth=[json.loads(line) for line in (ROOT/BUNDLE/case['truth']).read_text().splitlines() if line.strip()]
        if len(truth)!=meta['frames']:raise ValueError('truth frame count mismatch')
        rows=[]
        with (target/'estimates.jsonl').open('x',encoding='utf-8') as stream:
            for i,raw in enumerate(iter_raw(folder/'monitors/v1')):
                features=pool(raw.sum(axis=0)).reshape(28,-1).T
                v=predict(direction,features);score=scores(gate,features)
                mask=(score>gate['threshold'])&(np.linalg.norm(v,axis=1)>1e-12)
                learned=rate_activity(eight_activity(v).T.reshape(8,h,w))
                _,old0=projected_activity(raw,projection,cfg['spiking']['input_weight'])
                # Identical pooled V1 for the radius-matched old/new comparison.
                pooled_raw=np.stack([pool(scale) for scale in raw])
                _,old2=projected_activity(pooled_raw,projection,cfg['spiking']['input_weight'])
                fields=dict(legacy_r0=vectors(old0),legacy_r2=vectors(old2),learned=vectors(learned),
                            learned_gated=vectors(learned)*mask.reshape(1,h,w))
                fields['direction_swap_r0']=swap_direction(fields['legacy_r0'],fields['learned'])
                fields['direction_swap_r2']=swap_direction(fields['legacy_r2'],fields['learned'])
                gt=None if case['kind']=='cloud_static' else truth[i]['camera']['heading_camera_deg']
                row=dict(frame=i,input_time_s=i*meta['frame_interval_s'],available_time_s=(i+1)*meta['frame_interval_s'],
                         gt_heading_deg=gt,gate_pixel_fraction=float(mask.mean()),
                         branches={b:advance(networks[b],fields[b],meta['frame_interval_s']) for b in BRANCHES})
                stream.write(json.dumps(row,allow_nan=False)+'\n');rows.append(row)
                if (i+1)%20==0:print(f'{name} {i+1}/{meta["frames"]}',flush=True)
        stable=rows[case['warmup_frames']:];expected=stable[0]['gt_heading_deg']
        if expected is not None and any(abs(r['gt_heading_deg']-expected)>1e-8 for r in stable):raise ValueError('nonconstant heading: use per-frame scorer')
        summary[name]=dict(expected_heading_deg=expected,mean_gate_fraction=float(np.mean([r['gate_pixel_fraction'] for r in stable])),
                           branches={b:metrics(stable,b,expected) for b in BRANCHES})
        dump_json(target/'summary.json',summary[name])
    dump_json(out/'summary.json',summary)
    lines=['# Frozen learned readout → MSTd controlled replay','',
        'No training or MSTd threshold tuning. Evaluation frames 20–79. Each field is held for 50 ms; this is not native tick-by-tick spiking replay.','',
        '| Case | Branch | Candidate MAE ° | Formal MAE ° | Valid frames | Mean evidence |',
        '|---|---|---:|---:|---:|---:|']
    for name,result in summary.items():
        for branch,m in result['branches'].items():
            fmt=lambda x:'—' if x is None else f'{x:.3f}'
            lines.append(f'| {name} | {branch} | {fmt(m.get("candidate_mae_deg"))} | {fmt(m.get("formal_mae_deg"))} | {m["valid_frames"]}/{m["frames"]} | {m["mean_evidence"]:.3f} |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(SOURCE).name,Path(GATE).parts[2]],
        stimulus_ids=list(NAMES),input_paths=[f'{BUNDLE}/{cases[n]["stimulus"]}' for n in NAMES],
        input_sha256={n:cases[n]['stimulus_sha256'] for n in NAMES},
        notes='Frozen learned direction and validity to unchanged MSTd; controlled 0,+7,-7 and static; frame-held CPU replay.',
        protocol='protocol.json',summary='summary.json'))
    print(json.dumps(dict(output=str(out),complete=True)),flush=True)

if __name__=='__main__':main()
