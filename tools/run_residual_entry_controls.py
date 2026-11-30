"""Paired frozen direction heads through simulate()/run_model.py's model.

Old and new consume byte-identical V1, fixed evidence/gate/MSTd settings.
Truth is opened for scoring only after both actual runs have completed.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mstd.calibration import file_sha256, inspect_stimulus
from mstd.learned_mt import read_frozen
from mstd.model import load_model_config, model_config
from mstd.simulation import simulate
from mstd.v1_recording import dump_json, raw_info
from run_mt_spatial_controls import register_run

MODES = dict(baseline='factorized_baseline', candidate='constraint_residual')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def score(rows, truth, warmup, static):
    selected = rows[warmup:]
    good = [row for row in selected if row['bearing_valid']]
    result = dict(frames=len(selected), valid_frames=len(good), valid_fraction=len(good) / len(selected),
                  rejected_by={reason: sum(reason in r['validity'].get('rejected_by', []) for r in selected)
                               for reason in ('evidence', 'active_fraction', 'template_score', 'geometry_excess')})
    if static:
        result.update(static_false_publications=len(good),
                      static_false_publications_including_warmup=sum(r['bearing_valid'] for r in rows),
                      candidate_mae_deg=None, formal_mae_deg=None, constant_zero_mae_deg=None)
    else:
        error = [abs(row['alpha_x_deg'] - truth[row['frame']]) for row in good]
        result.update(candidate_mae_deg=float(np.mean([abs(r['candidate_alpha_x_deg'] - truth[r['frame']]) for r in selected])),
                      formal_mae_deg=float(np.mean(error)) if error else None,
                      formal_p95_deg=float(np.percentile(error, 95)) if error else None,
                      constant_zero_mae_deg=float(np.mean(np.abs(truth[warmup:]))),
                      candidate_mae_center_delay4_deg=float(np.mean([abs(r['candidate_alpha_x_deg'] - truth[max(0, r['frame'] - 4)]) for r in selected])))
    return result


def analyze_case(folder, case):
    rows = {b: read_rows(folder / b / 'estimates.jsonl') for b in MODES}
    for b, values in rows.items():
        if len(values) != case['frames'] or [r['frame'] for r in values] != list(range(case['frames'])):
            raise ValueError('incomplete or mismatched model output frames')
    truth = None
    if not case['static']:
        if 'truth' in case:
            truth_rows = read_rows(resolve(case['truth']))
            if len(truth_rows) != case['frames'] or any(t['frame'] != i for i, t in enumerate(truth_rows)):
                raise ValueError('truth frame correspondence mismatch')
            truth = np.array([r['expected_heading_deg'] for r in truth_rows])
        else:
            truth = np.full(case['frames'], case['expected_heading_deg'], dtype=float)
        if not np.isfinite(truth).all():
            raise ValueError('undefined moving heading truth')
    metrics = {b: score(v, truth, case['warmup_frames'], case['static']) for b, v in rows.items()}
    common = [i for i in range(case['warmup_frames'], case['frames']) if all(rows[b][i]['bearing_valid'] for b in MODES)]
    paired = dict(common_valid_frames=len(common))
    for b in MODES:
        paired[b + '_common_mae_deg'] = (float(np.mean([abs(rows[b][i]['alpha_x_deg'] - truth[i]) for i in common]))
                                        if common and truth is not None else None)
    # Monitor synthesis is checked against its native vector monitor. Equal
    # amplitude is tested on ALL pixels and frames, never a truth-derived mask.
    arrays = {}
    for b in MODES:
        m = load(folder / b / 'monitors/mt_vectors/metadata.json')
        arrays[b] = np.memmap(folder / b / 'monitors/mt_vectors/values.f32', dtype='<f4', mode='r', shape=tuple(m['shape']))
    delta = float(np.max(np.abs(np.linalg.norm(arrays['baseline'], axis=1) - np.linalg.norm(arrays['candidate'], axis=1))))
    for v in arrays.values():
        v._mmap.close()
    if delta > 2e-6:
        raise AssertionError('paired directions changed the frozen evidence norm')
    result = dict(case=case['id'], static=case['static'], branches=metrics, paired=paired, amplitude_max_delta=delta,
                  score_time_reference='same frame index; also report fixed V1 delay4 sensitivity, no fitted shift')
    dump_json(folder / 'heading_metrics.json', result)
    # Scoring/GT is a separate artifact, never added to the runtime input.
    dump_json(folder / 'scoring_truth.json', dict(truth_heading_deg=truth.tolist() if truth is not None else None,
                                               warmup_frames=case['warmup_frames']))
    return result


def write_report(out, summaries):
    lines = ['# 正常模型入口：冻结方向读出的配对航向对照', '',
             '连续方向研究分支；不是脉冲MT替换或官方KITTI位姿评分。输入、V1、门控、幅度和MSTd配对一致。', '',
             '| 条件 | 方向读出 | 稳定窗全部候选MAE/° | 正式MAE/° | 正式有效帧 | 恒0°MAE/° |',
             '| --- | --- | ---: | ---: | --- | ---: |']
    fmt = lambda v: '—' if v is None else f'{v:.3f}'
    for item in summaries:
        for b, m in item['branches'].items():
            lines.append(f'| {item["case"]} | {b} | {fmt(m["candidate_mae_deg"])} | {fmt(m["formal_mae_deg"])} | {m["valid_frames"]}/{m["frames"]} | {fmt(m["constant_zero_mae_deg"])} |')
    lines += ['', '无效正式输出保留null，不当作0°。静态无平移航向真值，统计误发布，不计算角误差。',
              '困难纹理是已知失败回归项；改善不自动等于通过。真实片段没有局部稠密运动真值，不能由航向误差推出每个像素方向正确。',
              '训练80×80/50ms到KITTI的104ms及其他尺寸是输入域变化，单独报告，不作参数校准。',
              '三张曲线只用于展示：正式输出/全部候选/误差与有效覆盖必须分开；评分沿用原帧GT，并保留固定延迟4帧敏感性结果。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol', default='configs/residual_heading_controls_v01.json')
    ap.add_argument('--cases', nargs='+', default=['ground_original', 'ground_hard', 'ground_static', 'kitti04_160', 'kitti04_static'])
    ap.add_argument('--backend', choices=['numpy', 'torch'], default='torch')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--v1-recording', help='one selected case only; local same-V1 replay, not a fresh image/GPU run')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--plan-only', action='store_true')
    args = ap.parse_args()
    protocol = load(resolve(args.protocol))
    available = {c['id']: c for c in protocol['cases']}
    if len(set(args.cases)) != len(args.cases) or set(args.cases) - set(available):
        ap.error('unknown or duplicate cases')
    if args.v1_recording and len(args.cases) != 1:
        ap.error('--v1-recording requires exactly one case')
    selected = [deepcopy(available[name]) for name in args.cases]
    base = load_model_config(resolve(protocol['model_config']))
    base.update(backend=args.backend, device=args.device)
    for key in ('model', 'gate'):
        p = resolve(base['mt_direction_readout'][key + '_path'])
        read_frozen(str(p), base['mt_direction_readout'][key + '_sha256'])
        base['mt_direction_readout'][key + '_path'] = str(p)
    for c in selected:
        p = resolve(c['stimulus'])
        info = inspect_stimulus(p)
        if file_sha256(p) != c['sha256'] or any(info[k] != c[k] for k in ('frames', 'width', 'height')):
            raise ValueError('stimulus header/hash differs from frozen protocol')
        if 'truth' in c and file_sha256(resolve(c['truth'])) != c['truth_sha256']:
            raise ValueError('scoring truth changed')
        if not 0 <= c['warmup_frames'] < c['frames']:
            raise ValueError('warmup must leave evaluation frames')
    replay = resolve(args.v1_recording) if args.v1_recording else None
    if replay:
        m = raw_info(replay)
        c = selected[0]
        if (any(m[k] != c[k] for k in ('frames', 'width', 'height')) or
            abs(m['frame_interval_s'] * 1000 - c['frame_ms']) > 1e-9 or
            m['provenance'].get('stimulus_sha256') != c['sha256']):
            raise ValueError('saved V1 must match the exact full stimulus and cadence')
    # Resolve/validate execution arguments before reserving a run directory.
    model_config(base)
    plan = dict(cases=selected, model_config=protocol['model_config'], branches=MODES,
                backend=args.backend, device=args.device, direction_device='CPU NumPy; explicit host transfer',
                saved_v1=str(replay) if replay else None, training=False, feedback=False, extra_competition=False,
                v1_policy='one image computation per case, then byte-identical replay for the other direction head',
                truth='offline scoring only; not passed to simulate or direction adapter',
                time='original cadence; original-index GT plus fixed delay4 sensitivity',
                scope='normal model entry continuous direction branch, not spiking E/I integration')
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]
    device = 'cuda' if args.device.startswith('cuda') else 'cpu'
    count = sum(c['frames'] for c in selected)
    out = resolve(args.output) if args.output else ROOT / 'experiments/validation' / f'{stamp}__residual_entry_mixed_f{count:06d}__py_rate_{device}__r01'
    out.relative_to(ROOT)
    out.mkdir(parents=True, exist_ok=False)
    dump_json(out / 'plan.json', plan)
    dump_json(out / 'protocol_snapshot.json', protocol)
    shutil.copy2(__file__, out / 'runner_snapshot.py')
    artifact = dict(schema='mstd-artifact-v1', id=out.name, kind='validation', status='running',
                    parent_run_ids=protocol['parent_run_ids'], stimulus_ids=[Path(c['stimulus']).parent.name for c in selected],
                    input_paths=[c['stimulus'] for c in selected], input_sha256={c['id']: c['sha256'] for c in selected},
                    notes='Normal model frozen direction heads, same V1/amplitude/gate/MSTd; continuous CPU head with explicit selected V1/MSTd device; hard texture remains a failure regression.')
    paths = ['src/mstd/model.py', 'src/mstd/monitors.py', 'src/mstd/simulation.py', 'src/mstd/learned_mt.py',
             'src/mstd/constraint_direction_readout.py', 'src/mstd/v1.py', 'src/mstd/tensor_pipeline.py',
             'src/mstd/validity.py', 'src/mstd/motion_validity.py']
    artifact['source_hashes'] = {p: file_sha256(ROOT / p) for p in paths}
    summaries = []
    try:
        for c in selected:
            folder = out / c['id']
            folder.mkdir()
            dump_json(folder / 'case.json', c)
            source = replay
            reference_hash = file_sha256(source / 'rates.f32') if source else None
            for b, mode in MODES.items():
                cfg = deepcopy(base)
                first = source is None
                cfg.update(input=dict(kind='stimulus_dat' if first else 'v1_recording', path=str(resolve(c['stimulus']) if first else source)),
                           output=str(folder / b), intrinsics=c['intrinsics'], frame_ms=c['frame_ms'])
                cfg['layers']['v1'] = first
                cfg['monitors']['v1'] = first
                cfg['mt_direction_readout']['mode'] = mode
                print(f'[case] {c["id"]} {b}: {cfg["input"]["kind"]}', flush=True)
                report = simulate(cfg)
                if not report['complete'] or report['frames'] != c['frames']:
                    raise AssertionError('incomplete normal model run')
                if first:
                    source = folder / b / 'monitors/v1'
                current = file_sha256(source / 'rates.f32')
                if reference_hash is None:
                    reference_hash = current
                if current != reference_hash or (not first and report['input']['input_sha256'] != current):
                    raise AssertionError('paired runs did not consume the same V1')
                child = {**artifact, 'id': out.name + '__' + c['id'] + '__' + b, 'status': 'completed',
                         'parent_run_ids': [out.name], 'input_paths': [c['stimulus']],
                         'input_sha256': c['sha256'], 'v1_recording_sha256': current}
                register_run(folder / b, child)
            metrics = analyze_case(folder, c)
            metrics['v1_recording_sha256'] = reference_hash
            summaries.append(metrics)
            dump_json(out / 'summary.json', summaries)
            write_report(out, summaries)
            print('[complete]', c['id'], json.dumps(metrics['branches']), flush=True)
        artifact['status'] = 'completed'
        dump_json(out / 'completion.json', dict(complete=True, cases=len(selected), frames_per_branch=count, trained=False))
    except BaseException:
        artifact['status'] = 'failed'
        raise
    finally:
        register_run(out, artifact)
    print('OUTPUT', out.relative_to(ROOT).as_posix(), flush=True)


if __name__ == '__main__':
    main()
