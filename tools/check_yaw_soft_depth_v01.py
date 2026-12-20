"""Replay the four fixed methods and two depth controls on cached V1 rates."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
import shutil
from pathlib import Path
from datetime import datetime, timezone, timedelta
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/p) for p in ('cache/time_acceptance_python_deps', 'tools', 'tools/prototypes', 'src')]
import numpy as np
from validate_neural_yaw_analytic_unseen_v01 import world_points, DT, SAMPLE_XY, append_registry
from neural_yaw_analytic_repair_v01 import local_measurement, quality_weights, RateConstraints, enough
from neural_yaw_soft_depth_v01 import solve
from run_neural_relative_yaw_spatial_v01 import load, dump, digest, verify_freeze, statistics

PARENT = ROOT/'experiments/validation/20261217_202701__neural_yaw_unseen_160x48_f001920__py_rate_cpu__r01'
ORACLE = '20261217_212603__yaw_depth_oracle_160x48_f001152__numpy_cpu__r01'
METHODS = ['quality', 'off', 'fixed', 'adaptive', 'uniform', 'permuted']


def depth_blocks(spec, p):
    t = p-4
    a = spec['angles_deg'][t]
    tx = spec['tx']*t*DT
    world = world_points(spec['layout'], a, tx, np.asarray(SAMPLE_XY).reshape(32, 9, 2))
    return 1/(np.sin(np.deg2rad(a))*(world[..., 0]-tx)+np.cos(np.deg2rad(a))*world[..., 2])


def summarize(rows):
    y = np.array([r['gt'] for r in rows])
    valid = np.ones(len(rows), bool)
    result = {}
    for m in METHODS:
        pred = np.array([r[m] for r in rows])
        q = statistics(pred, y, valid, valid)
        q['longest_false_rotation_frames'] = max(
            statistics(pred[i:i+72], y[i:i+72], valid[:72], valid[:72])['longest_false_rotation_frames']
            for i in range(0, len(rows), 72))
        q['gain_nonzero'] = float(pred@y/(y@y)) if y@y > 1e-10 else None
        result[m] = q
    return result


def main():
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    parent = load(PARENT/'artifact.json')
    checks = load(PARENT/'checksums.json')
    inputs = {}

    def checked(path):
        h = digest(path)
        if checks[path.relative_to(PARENT).as_posix()] != h:
            raise ValueError(path)
        inputs[path.relative_to(ROOT).as_posix()] = h
        return path

    specs = load(checked(PARENT/'scene_manifest_before_generation.json'))
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid = stamp+'__yaw_soft_depth_160x48_f001152__numpy_cpu__r01'
    out = PARENT.parent/rid
    out.mkdir(exist_ok=False)
    print(out, flush=True)
    sources = [Path(__file__), ROOT/'tools/prototypes/neural_yaw_soft_depth_v01.py',
               ROOT/'docs/NEURAL_YAW_SOFT_DEPTH_V01.md', ROOT/'tests/test_yaw_soft_depth_v01.py',
               ROOT/'tools/validate_neural_yaw_analytic_unseen_v01.py', ROOT/'tools/run_neural_relative_yaw_spatial_v01.py',
               ROOT/'tools/prototypes/neural_yaw_analytic_repair_v01.py', ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in sources}
    for p in sources:
        shutil.copyfile(p, out/p.name)
    dump(out/'plan.json', dict(methods=METHODS, primary='adaptive', seed=197, numpy=np.__version__,
         protocol='NEURAL_YAW_SOFT_DEPTH_V01.md', sources=hashes, command='python tools/check_yaw_soft_depth_v01.py'))
    solver = RateConstraints()
    perm = np.random.default_rng(197).permutation(32)
    rows = []
    for s in specs:
        if s['loss_frames']:
            continue
        folder = PARENT/'sequences'/s['name']
        original = load(checked(folder/'predictions.json'))
        with np.load(checked(folder/'local_v1_rates.npz'), allow_pickle=False) as f:
            patches = f['rates'][4:]
            np.testing.assert_array_equal(f['positions'], np.asarray(SAMPLE_XY).reshape(32, 9, 2))
            np.testing.assert_array_equal(f['source_frames'][4:], np.arange(24, 96))
        for p, patch in enumerate(patches, 24):
            old = original[p-24]
            flow, mask, q, _, _ = local_measurement(patch, solver)
            if not (old['frame']==p and old['target_visible'] and old['methods']['quality']['valid'] and enough(mask)):
                raise ValueError('unexpected support or alignment')
            w = mask*quality_weights(q)
            inv = depth_blocks(s, p)
            rows.append(dict(seq=s['name'], frame=p, motion=s['motion'], layout=s['layout'], gt=old['gt'],
                 quality=old['methods']['quality']['yaw_rate_deg_s'], off=solve(flow,w), fixed=solve(flow,w,inv),
                 adaptive=solve(flow,w,inv,True), uniform=solve(flow,w,np.ones_like(inv),True),
                 permuted=solve(flow,w,inv[perm],True)))
        print(s['name'], flush=True)
    assert len(rows)==1152
    dump(out/'predictions.json',rows)
    keys = {k for r in rows for k in (r['seq'],r['motion'],r['motion']+'_'+r['layout'])}
    summary = {k:summarize([r for r in rows if k in (r['seq'],r['motion'],r['motion']+'_'+r['layout'])]) for k in sorted(keys)}
    dump(out/'summary.json',summary)
    diff = max(abs(r['quality']-r['off']) for r in rows)
    def pair(group,key):
        return [summary[group][m][key] for m in ('quality','adaptive')]
    b,a = pair('translation_stripes4_10','false_rotation_count')
    gates = dict(parity=diff<1e-7, fewer_false=a<=.8*b)
    for group,key,factor,budget in [('mixed_stripes4_10','mae',.9,0),('mixed_stripes4_10','p95',1,0),
                                    ('translation_plane4p5','false_rotation_count',1,0),('yaw','mae',1,.01)]:
        b,a = pair(group,key)
        gates[group+'_'+key] = a<=factor*b+budget
    gates['sign'] = summary['yaw']['adaptive']['sign_accuracy']>=.95
    gates['coverage'] = all(np.isfinite(r[m]) for r in rows for m in METHODS)
    decision = dict(gates=gates, advance=all(gates.values()), max_parity_error=diff, independent_acceptance=False)
    dump(out/'decision.json',decision)
    lines = ['# 深度软约束离线诊断','','16 段无遮挡已见序列，每段 72 个端点。误差单位为度/秒，误报按端点计数。详见同目录协议和 summary.json。','',
             '|方法|交错纯平移误报 /144|平面纯平移误报 /144|交错混合 MAE|交错混合 P95|纯偏航 MAE|纯偏航方向正确率|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        t,l,z,y = [summary[k][m] for k in ('translation_stripes4_10','translation_plane4p5','mixed_stripes4_10','yaw')]
        lines.append(f"|{m}|{t['false_rotation_count']}|{l['false_rotation_count']}|{z['mae']:.4f}|{z['p95']:.4f}|{y['mae']:.4f}|{y['sign_accuracy']:.2%}|")
    lines += ['', '主候选 adaptive。未满足项为 '+str([k for k,v in gates.items() if not v]),'',
              '数据来自同一合成投影框架。交错纯平移只有两段。真值深度仅用于离线定位，未运行外部深度模型。未评估遮挡恢复。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),decision)
    verify_freeze(freeze)
    assert all(digest(ROOT/p)==h for p,h in {**inputs,**hashes}.items())
    notes='Offline depth soft constraints on saved rates, no fitting or integration.'
    parents=[PARENT.name,ORACLE]
    dump(out/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=parents,
         stimulus_ids=parent['stimulus_ids'],input_paths=list(inputs),input_sha256=inputs,notes=notes,frozen_files_verified=len(freeze)))
    dump(out/'checksums.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),
        legacy_path='',status='completed',parent_run_ids=';'.join(parents),stimulus_ids=';'.join(parent['stimulus_ids']),notes=notes))


if __name__=='__main__':
    main()
