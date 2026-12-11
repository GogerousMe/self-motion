"""Finite fixed-rule replay and offline error attribution; no V1 run or fitting."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
import json
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'cache/time_acceptance_python_deps'), str(ROOT/'src'), str(ROOT/'tools/prototypes'), str(ROOT/'tools')]
import numpy as np
from neural_yaw_analytic_repair_v01 import AnalyticRepair, CONFIG, local_measurement, weighted_solve
from neural_relative_yaw_spatial_v01 import read_config, input_signature, digest
from neural_yaw_depth_time_check_v01 import world_points
from neural_yaw_local_field_check_v01 import POSITIONS
from neural_yaw_texture_check_v01 import FX, append_registry
from run_neural_relative_yaw_spatial_v01 import load, dump, statistics, read_sequence, verify_freeze


def source_class(spec, frame):
    loss = spec['loss_frames']
    def visible(p):
        return loss is None or not loss[0] <= p <= loss[1]
    if not all(visible(p) for p in range(frame-5, frame-2)):
        return 'unobservable_target'
    if not all(visible(p) for p in range(frame-8, frame+1)):
        return 'visible_mixed_history'
    rates = np.asarray(spec['rate_intervals'])[frame-8:frame]
    return 'visible_rich_steady' if np.ptp(rates) < 1e-10 else 'visible_rich_transition'


def oracle_field(spec, frame, dt=.104):
    """Offline only: fixed scene points at p-4, reproject at p-5 and p-3.

    Uses exact synthetic geometry/poses. This is a stage reference, not an
    inference method or an upper bound attainable at disoccluded pixels.
    """
    center = frame-4
    angles = spec['angles_deg']
    world = world_points(spec['layout'], angles[center], spec['tx']*center*dt, POSITIONS)
    def project(index):
        a = np.deg2rad(angles[index])
        x = world[:, 0]-spec['tx']*index*dt
        z = world[:, 2]
        xc = np.cos(a)*x-np.sin(a)*z
        zc = np.sin(a)*x+np.cos(a)*z
        return np.stack([FX*xc/zc, FX*world[:, 1]/zc], -1)
    return (project(frame-3)-project(frame-5))/2


def metrics(rows, method, subset=lambda r: True):
    selected = [r for r in rows if subset(r)]
    if not selected:
        return None
    pred = np.array([r['methods'][method]['yaw_rate_deg_s'] if r['methods'][method]['valid'] else np.nan for r in selected])
    target = np.array([r['gt'] for r in selected])
    valid = np.array([r['methods'][method]['valid'] for r in selected])
    result = statistics(pred, target, valid, np.ones(len(selected), dtype=bool))
    # Run lengths are per original sequence and original frame order, not concatenated subsets.
    longest = 0
    for name in {r['sequence'] for r in rows}:
        seq = sorted([r for r in rows if r['sequence'] == name], key=lambda r: r['frame'])
        run = 0
        for r in seq:
            q = r['methods'][method]
            false = subset(r) and q['valid'] and abs(r['gt']) < 1e-5 and abs(q['yaw_rate_deg_s']) >= .3
            run = run+1 if false else 0
            longest = max(longest, run)
    result['longest_false_rotation_frames'] = longest
    return result


def recovery(spec, rows, method):
    loss = spec['loss_frames']
    if loss is None:
        return None
    begin = loss[1]+6
    changes = np.flatnonzero(np.abs(np.diff(spec['rate_intervals'])) > 1e-10)+1
    stop = min([int(e)+4 for e in changes if e+4 > begin]+[96])
    byframe = {r['frame']: r for r in rows}
    result = dict(begin_endpoint=begin, stop_exclusive=stop, censored_by_next_motion_event=stop < 96)
    for key, require_accuracy in [('supported', False), ('accurate', True)]:
        found = None
        for frame in range(begin, stop-2):
            window = [byframe.get(p) for p in range(frame, frame+3)]
            if all(r is not None and r['methods'][method]['valid'] and
                   (not require_accuracy or abs(r['methods'][method]['yaw_rate_deg_s']-r['gt']) <= .2) for r in window):
                found = frame-begin
                break
        result[key+'_delay_frames'] = found
    return result


def main():
    started = time.perf_counter()
    cfg = read_config(CONFIG)
    parent = ROOT/'experiments/validation'/cfg['comparison_run']
    previous = ROOT/'experiments/validation/20261203_202134__neural_relative_yaw_spatial_v01__numpy_cpu__r01'
    registry = (ROOT/'experiments/registry.csv').read_bytes()
    input_registry = (ROOT/'input/registry.csv').read_bytes()
    art = load(parent/'artifact.json')
    bundle = ROOT/art['input_paths'][0]
    assert parent.name.encode() in registry and bundle.name.encode() in input_registry
    settings_file = ROOT/cfg['guard_settings_source']
    old_settings = load(settings_file)['old']
    assert all(cfg['guard_settings'][k] == old_settings[k] for k in cfg['guard_settings'])
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    rid = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__neural_yaw_analytic_repair__numpy_cpu__r01'
    out = ROOT/'experiments/validation'/rid
    out.mkdir(exist_ok=False)
    source_paths = [Path(__file__), CONFIG, ROOT/'tests/test_neural_yaw_analytic_repair_v01.py',
                    ROOT/'tools/run_neural_relative_yaw_spatial_v01.py', *sorted((ROOT/'tools/prototypes').glob('*.py'))]
    sources = {p.relative_to(ROOT).as_posix(): digest(p) for p in source_paths}
    for path in source_paths:
        target = out/'source_snapshot'/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    dump(out/'config.json', cfg)
    dump(out/'source_hashes.json', sources)
    plan = dict(id=rid, backend='numpy_cpu', numpy=np.__version__, python=sys.version,
        parent_run_ids=[parent.name, previous.name, settings_file.parent.name],
        methods=cfg['methods'], primary_candidate=cfg['primary_candidate'], fitting=False,
        fixed_rules='reuse existing quality weights and old instantaneous guard; no threshold changes or held-test selection',
        inference='V1 rates, original frame and input signature only; no GT, scene, depth, pose or visibility labels',
        oracle='GT geometry used ONLY for offline stage comparison; never a candidate input',
        source_classes='exclusive scoring tags: target invisible / mixed texture history / rich changing motion / rich constant motion over p-8..p',
        target='same p-5..p-3 mean yaw, endpoints24..95; process20..23 as guard warm-in',
        validity='support/transition screening, trusted=null; not calibrated confidence',
        independence=False, comparison='previously seen fixed development replay',
        post_comparison_tuning=False, promotion_to_live_entry=False,
        thresholds={k: cfg[k] for k in ('minimum_relative_mae_improvement', 'per_sequence_mae_regression_budget_deg_s', 'coverage_regression_budget')})
    dump(out/'plan.json', plan)
    artifact = dict(schema='mstd-artifact-v1', id=rid, kind='validation', status='running',
        parent_run_ids=plan['parent_run_ids'], stimulus_ids=art['stimulus_ids'],
        input_paths=[parent.relative_to(ROOT).as_posix(), previous.relative_to(ROOT).as_posix()], input_sha256={},
        notes='Fixed existing quality/instant rules and offline pure-translation failure attribution; no V1 run, no fitting or live promotion.')
    dump(out/'artifact.json', artifact)
    append_registry(ROOT/'experiments/registry.csv', dict(id=rid, kind='validation', path=out.relative_to(ROOT).as_posix(),
        legacy_path='', status='running', parent_run_ids=';'.join(plan['parent_run_ids']), stimulus_ids=';'.join(art['stimulus_ids']), notes=artifact['notes']))
    print('OUTPUT', out.relative_to(ROOT).as_posix(), flush=True)
    consumed = {p.relative_to(ROOT).as_posix(): digest(p) for p in
        (settings_file, parent/'fresh_test_manifest.json', parent/'fresh_input_hashes.json', previous/'predictions.json',
         ROOT/'configs/prototypes/neural_relative_yaw_spatial_v01.json')}
    original = {(r['sequence'], r['frame']): r for r in load(previous/'predictions.json')}
    specs = load(parent/'fresh_test_manifest.json')
    expected = load(parent/'fresh_input_hashes.json')
    records, stages, per_sequence = [], [], []
    max_base_difference = 0.
    for spec in specs:
        print('REPLAY', spec['name'], flush=True)
        d = read_sequence(parent, spec, expected[spec['name']], bundle, consumed)
        model = AnalyticRepair(cfg)
        with np.load(d['folder']/'local_v1_rates.npz', allow_pickle=False) as f:
            patches, frames = f['rates'], f['source_frames']
        seq = []
        for patch, frame in zip(patches, frames):
            output = model.step(patch, int(frame), .104, input_signature(cfg))
            if frame < 24:
                continue
            frame = int(frame)
            prior = original[(spec['name'], frame)]
            old = prior['methods']['fixed_analytic']
            base = output['methods']['base']
            assert base['valid'] == old['valid']
            if base['valid']:
                difference = abs(base['yaw_rate_deg_s']-old['prediction_deg_s'])
                max_base_difference = max(max_base_difference, difference)
                assert difference < 1e-9
            tag = source_class(spec, frame)
            row = dict(sequence=spec['name'], frame=frame, gt=prior['gt'], target_visible=prior['target_visible'],
                history_rich=prior['history_rich'], source_class=tag, family=spec['family'], layout=spec['layout'],
                translation_m_s=spec['tx'], **output)
            seq.append(row)
            # A diagnostic stage comparison, isolated from the model.step call above.
            if base['valid'] and tag == 'visible_rich_steady':
                field, mask, _, _, _ = local_measurement(patch, model.solver)
                truth = oracle_field(spec, frame)
                ideal_rate = weighted_solve(truth, mask.astype(float))
                error = np.linalg.norm(field-truth, axis=1)
                stages.append(dict(sequence=spec['name'], frame=frame, layout=spec['layout'],
                    gt=prior['gt'], translation_m_s=spec['tx'], predicted=base['yaw_rate_deg_s'],
                    oracle_rate_deg_s=ideal_rate, valid_positions=int(mask.sum()),
                    local_velocity_mae_px_frame=float(np.mean(error[mask])),
                    vertical_velocity_mae_px_frame=float(np.mean(abs(field[mask, 1]-truth[mask, 1])))))
        records.extend(seq)
        common = lambda r: all(r['methods'][m]['valid'] for m in cfg['methods']) and r['target_visible']
        item = dict(sequence=spec['name'], methods={})
        for method in cfg['methods']:
            byclass = {tag: metrics(seq, method, lambda r, t=tag: r['source_class'] == t) for tag in
                ('unobservable_target', 'visible_mixed_history', 'visible_rich_transition', 'visible_rich_steady')}
            item['methods'][method] = dict(all=metrics(seq, method), visible=metrics(seq, method, lambda r: r['target_visible']),
                common_visible=metrics(seq, method, common), source_classes=byclass,
                recovery=recovery(spec, seq, method))
        per_sequence.append(item)
    common = lambda r: all(r['methods'][m]['valid'] for m in cfg['methods']) and r['target_visible']
    summary = {}
    for method in cfg['methods']:
        summary[method] = {label: metrics(records, method, subset) for label, subset in
            [('all', lambda r: True), ('visible', lambda r: r['target_visible']), ('common_visible', common),
             ('static_visible', lambda r: r['target_visible'] and abs(r['gt']) < 1e-5 and r['translation_m_s'] == 0),
             ('translation_visible', lambda r: r['target_visible'] and abs(r['gt']) < 1e-5 and r['translation_m_s'] != 0),
             ('steady_translation', lambda r: r['source_class'] == 'visible_rich_steady' and abs(r['gt']) < 1e-5 and r['translation_m_s'] != 0)]}
        summary[method]['classes'] = {tag: metrics(records, method, lambda r, t=tag: r['source_class'] == t) for tag in
            ('unobservable_target', 'visible_mixed_history', 'visible_rich_transition', 'visible_rich_steady')}
    primary = cfg['primary_candidate']
    base, cand = summary['base']['common_visible'], summary[primary]['common_visible']
    improvement = (base['mae']-cand['mae'])/base['mae']
    regressions = [s['sequence'] for s in per_sequence if s['methods'][primary]['common_visible']['mae'] >
        s['methods']['base']['common_visible']['mae']+cfg['per_sequence_mae_regression_budget_deg_s']]
    checks = dict(mae_improves_10pct=improvement >= cfg['minimum_relative_mae_improvement'],
        p95_nonincrease=cand['p95'] <= base['p95'], false_rotation_nonincrease=cand['false_rotation_count'] <= base['false_rotation_count'],
        per_sequence_nonregression=not regressions,
        coverage_nonregression=summary['base']['all']['coverage']-summary[primary]['all']['coverage'] <= cfg['coverage_regression_budget'])
    decision = dict(primary_candidate=primary, checks=checks, meets_development_comparison=all(checks.values()),
        relative_mae_improvement=improvement, regression_sequences=regressions,
        independent_acceptance=False, promotion=False, further_tuning_on_this_set=False)
    attribution = {}
    for layout in ('plane6', 'near_stripes'):
        ss = [s for s in stages if s['layout'] == layout and abs(s['gt']) < 1e-5 and s['translation_m_s'] != 0]
        attribution[layout] = dict(count=len(ss), baseline_false=sum(abs(s['predicted']) >= .3 for s in ss),
            oracle_false=sum(abs(s['oracle_rate_deg_s']) >= .3 for s in ss),
            oracle_mae=None if not ss else float(np.mean([abs(s['oracle_rate_deg_s']) for s in ss])),
            mean_local_velocity_error_px_frame=None if not ss else float(np.mean([s['local_velocity_mae_px_frame'] for s in ss])),
            mean_vertical_velocity_error_px_frame=None if not ss else float(np.mean([s['vertical_velocity_mae_px_frame'] for s in ss])))
    dump(out/'summary.json', summary)
    dump(out/'predictions.json', records)
    dump(out/'per_sequence.json', per_sequence)
    dump(out/'offline_stage_reference.json', dict(records=stages, steady_translation_by_layout=attribution,
        warning='offline GT-assisted stage attribution only; no inference, confidence calibration or front-end fault proof'))
    dump(out/'decision.json', decision)
    dump(out/'consumed_input_hashes.json', consumed)
    for hashes, root in ((sources, ROOT), (consumed, ROOT)):
        assert all(digest(root/p) == h for p, h in hashes.items())
    verify_freeze(freeze)
    dump(out/'verification.json', dict(baseline_replay_max_difference=max_base_difference, input_hashes_verified=len(consumed),
        frozen_files_unchanged=len(freeze), no_new_stimuli=True, no_v1_execution=True, no_gt_in_inference=True,
        existing_thresholds_exact=True, no_model_fitting=True))
    lines = ['# 低速解析分支：误报定位与固定修正规则回放', '',
        '12段已查看的开发轨迹；没有生成刺激、运行V1或拟合新参数。四种规则事先固定，主候选为质量加权+旧瞬时保护。',
        '本次是既有规则迁移回放，不是独立验收。基础支持/过渡筛查不能等同可信度；所有输出trusted=null。', '',
        '| 方法 | 可见MAE °/s | P95 °/s | 零旋转误报 | 全端点支持/筛查覆盖 |', '|---|---:|---:|---:|---:|']
    for method in cfg['methods']:
        m = summary[method]['visible']
        lines.append(f"| {method} | {m['mae']:.4f} | {m['p95']:.4f} | {m['false_rotation_count']}/{m['zero_count']} | {summary[method]['all']['coverage']:.2%} |")
    lines += ['', '## 基线误报来自哪里', '', '| 分类 | 可见性/运动支持端点数 | 零旋转端点数 | 误报数 |', '|---|---:|---:|---:|']
    for tag, m in summary['base']['classes'].items():
        lines.append(f"| {tag} | {m['eligible']} | {m['zero_count']} | {m['false_rotation_count']} |")
    lines += ['', '类别只用于离线评分：稳定指整个九帧支持内角速度不变；过渡不是从预测错误事后划窗。',
        'GT几何运动场只在模型输出之后进入独立阶段参照，不能用于运行时修正。',
        '## 稳定纯平移的阶段定位', '', '```json', json.dumps(attribution, ensure_ascii=False, indent=2), '```', '',
        '理想场仍使用原空间分解及相同位置支持；可检查分解本身在这些已知理想条件下的表现。真实局部误差还混合深度边界、时空支持、离散和常流近似，不能仅据此归罪V1滤波器。',
        '## 固定决定', '', '```json', json.dumps(decision, ensure_ascii=False, indent=2), '```', '',
        '误差改善和拒绝输出分别记录。共同可见子集用于配对比较，全部端点保留缺失，恢复限定下一真实运动变化之前；不补零，不搜索GT时延。',
        '本批之后不调权重、阈值或等待帧数，不因某个消融更好而事后换主候选。共享V1/MT/平移入口保持不变。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    dump(out/'completion.json', dict(complete=True, sequences=12, scored_endpoints=len(records),
        elapsed_s=time.perf_counter()-started, decision=decision))
    artifact.update(status='completed', input_sha256=consumed)
    dump(out/'artifact.json', artifact)
    registry_path = ROOT/'experiments/registry.csv'
    text = registry_path.read_bytes().decode('utf-8')
    lines = text.splitlines(keepends=True)
    ix = [i for i, line in enumerate(lines) if line.startswith(rid+',')]
    assert len(ix) == 1
    lines[ix[0]] = lines[ix[0]].replace(',running,', ',completed,', 1)
    registry_path.write_bytes(''.join(lines).encode('utf-8'))
    dump(out/'checksums.json', {p.relative_to(out).as_posix(): digest(p) for p in out.rglob('*') if p.is_file()})
    print(json.dumps(dict(output=out.relative_to(ROOT).as_posix(), decision=decision, attribution=attribution,
        visible={k: v['visible'] for k, v in summary.items()}), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
