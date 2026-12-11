"""One preregistered development replay for the frozen-V1 spatial candidate."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'cache/time_acceptance_python_deps'), str(ROOT/'src'), str(ROOT/'tools/prototypes')]
import numpy as np
from neural_relative_yaw_spatial_v01 import (SpatialYaw, DEFAULT_CONFIG, read_config, population,
    random_dictionary, learn_dictionary, encode, fit_readout, input_signature, digest)
from neural_yaw_texture_check_v01 import append_registry


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def longest_run(mask):
    best = current = 0
    for value in mask:
        current = current+1 if value else 0
        best = max(best, current)
    return best


def statistics(prediction, target, valid, subset):
    selected = valid & subset
    n = int(subset.sum())
    count = int(selected.sum())
    result = dict(eligible=n, valid=count, missing=n-count, coverage=None if not n else count/n)
    if not count:
        return dict(**result, mae=None, p95=None, maximum=None, bias=None,
                    sign_accuracy=None, sign_count=0, zero_count=0, false_rotation_count=0,
                    false_rotation_fraction=None, longest_false_rotation_frames=0)
    error = prediction[selected]-target[selected]
    sign = selected & (abs(target) >= .3)
    zero = selected & (abs(target) < 1e-5)
    false = zero & (abs(prediction) >= .3)
    return dict(**result, mae=float(np.mean(abs(error))), p95=float(np.percentile(abs(error), 95)),
                maximum=float(np.max(abs(error))), bias=float(np.mean(error)),
                sign_accuracy=None if not sign.any() else float(np.mean(np.sign(prediction[sign]) == np.sign(target[sign]))),
                sign_count=int(sign.sum()), zero_count=int(zero.sum()), false_rotation_count=int(false.sum()),
                false_rotation_fraction=None if not zero.any() else float(false.sum()/zero.sum()),
                longest_false_rotation_frames=longest_run(false))


def sequence_diagnostics(s, frames, target, visible, pred, valid, dt):
    events = []
    for event in s['events']:
        window = abs((frames-4)-event['frame']) <= 4
        events.append(dict(event=event, endpoint_frames=frames[window].tolist(),
                           metrics=statistics(pred, target, valid, window & visible)))
    recovery = None
    if s['loss_frames'] is not None:
        end = s['loss_frames'][1]
        eligible = frames >= end+6  # interval p-5..p-3 contains no blackout image
        ids = np.flatnonzero(eligible)
        first = next((int(i) for i in ids if valid[i]), None)
        accurate = valid & visible & (abs(pred-target) <= .2)
        stable = next((int(i) for i in ids if i+2 < len(frames) and accurate[i:i+3].all()), None)
        recovery = dict(blackout_frames=s['loss_frames'], first_fully_visible_endpoint=end+6,
            first_fully_rich_history_endpoint=end+9,
            first_supported_endpoint=None if first is None else int(frames[first]),
            first_three_accurate_endpoint=None if stable is None else int(frames[stable]),
            accurate_delay_s=None if stable is None else float((frames[stable]-(end+6))*dt),
            definition='first three consecutive visible, valid errors <=0.2 deg/s; descriptive, not calibrated detection')
    nonoverlap = (frames-24) % 2 == 0
    covered = nonoverlap & valid & visible
    duration = 2*dt
    cumulative = dict(interval_count=int(nonoverlap.sum()), covered_visible_intervals=int(covered.sum()),
        missing_intervals=int((nonoverlap & ~valid).sum()),
        unobservable_intervals=int((nonoverlap & ~visible).sum()),
        covered_signed_error_deg=float(np.sum(pred[covered]-target[covered])*duration),
        covered_absolute_increment_error_deg=float(np.sum(abs(pred[covered]-target[covered]))*duration),
        gt_delta_on_missing_intervals_deg=float(np.sum(target[nonoverlap & ~valid])*duration),
        complete_trajectory=False, note='nonoverlapping two-frame intervals; gaps retained, no zero-fill or full trajectory claim')
    return dict(events=events, recovery=recovery, cumulative=cumulative,
                zero_rotation_control='static' if s['tx'] == 0 else 'pure_translation')


def verify_freeze(freeze):
    failed = [p for p, h in freeze.items() if digest(ROOT/p) != h]
    if failed:
        raise RuntimeError('frozen files changed: '+', '.join(failed))


def read_sequence(parent, spec, expected, bundle, consumed):
    name = spec['name']
    folder = parent/'sequences'/name
    paths = dict(features=folder/'features_labels.npz', rates=folder/'local_v1_rates.npz', input=bundle/(name+'.dat'))
    for key, path in paths.items():
        known = expected['local_rates' if key == 'rates' and 'local_rates' in expected else key]
        actual = digest(path)
        if actual != known:
            raise RuntimeError(f'parent data checksum mismatch: {path}')
        consumed[path.relative_to(ROOT).as_posix()] = actual
    with np.load(paths['features'], allow_pickle=False) as f:
        data = {k: f[k].copy()[4:] for k in ('x', 'y', 'visible', 'rich9', 'analytic')}
    with np.load(paths['rates'], allow_pickle=False) as f:
        frames = f['source_frames'].copy()[4:]
        positions = f['positions'].copy()
    metadata = load(folder/'recording_metadata.json')
    consumed[(folder/'recording_metadata.json').relative_to(ROOT).as_posix()] = digest(folder/'recording_metadata.json')
    if not np.array_equal(frames, np.arange(24, 96)) or data['x'].shape != (72, 1408):
        raise RuntimeError('unexpected response endpoints or shape')
    cfg = read_config()
    if positions.tolist() != input_signature(cfg)['sampling_positions'] or metadata['scale_index'] != 0 or metadata['units'] != 'Hz':
        raise RuntimeError('sampling metadata mismatch')
    if not np.allclose(np.asarray(metadata['timestamps_s'])[4:], frames*cfg['frame_interval_s'], atol=1e-12, rtol=0):
        raise RuntimeError('response timestamp mismatch')
    truth = (np.asarray(spec['angles_deg'])[frames-3]-np.asarray(spec['angles_deg'])[frames-5])/(2*cfg['frame_interval_s'])
    np.testing.assert_allclose(data['y'], truth, rtol=0, atol=1e-10)
    if not np.isfinite(data['x']).all() or not np.isfinite(data['y']).all():
        raise RuntimeError('nonfinite response/labels')
    data.update(spec=spec, frames=frames, folder=folder)
    return data


def main():
    started = time.perf_counter()
    cfg = read_config()
    comparison = cfg['comparison']
    train_parent = ROOT/'experiments/validation'/comparison['training_run']
    test_parent = ROOT/'experiments/validation'/comparison['test_run']
    # Both registries are consulted; this run reuses registered stimuli without writing new input rows.
    input_registry = (ROOT/'input/registry.csv').read_text(encoding='utf-8-sig')
    experiment_registry = (ROOT/'experiments/registry.csv').read_text(encoding='utf-8-sig')
    if any(p.name not in experiment_registry for p in (train_parent, test_parent)):
        raise RuntimeError('unregistered parent run')
    parents = [load(p/'artifact.json') for p in (train_parent, test_parent)]
    bundles = [ROOT/a['input_paths'][0] for a in parents]
    if any(b.name not in input_registry for b in bundles):
        raise RuntimeError('unregistered parent stimulus')
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid = f'{stamp}__neural_relative_yaw_spatial_v01__numpy_cpu__r01'
    out = ROOT/'experiments/validation'/rid
    out.mkdir(exist_ok=False)
    artifact = dict(schema='mstd-artifact-v1', id=rid, kind='validation', status='running',
        input_paths=[p.relative_to(ROOT).as_posix() for p in (train_parent, test_parent)], input_sha256={},
        parent_run_ids=[p.name for p in (train_parent, test_parent)],
        stimulus_ids=[sid for a in parents for sid in a['stimulus_ids']],
        notes='One fixed spatial candidate; previously viewed comparison data, development replay only. Frozen frontend unchanged.')
    dump(out/'artifact.json', artifact)
    row = dict(id=rid, kind='validation', path=out.relative_to(ROOT).as_posix(), legacy_path='', status='running',
               parent_run_ids=';'.join(artifact['parent_run_ids']), stimulus_ids=';'.join(artifact['stimulus_ids']), notes=artifact['notes'])
    append_registry(ROOT/'experiments/registry.csv', row)
    source_paths = [Path(__file__), *sorted((ROOT/'tools/prototypes').glob('*.py')), DEFAULT_CONFIG,
                    ROOT/'docs/NEURAL_RELATIVE_YAW_SPATIAL_V01.md', ROOT/'tests/test_neural_relative_yaw_spatial_v01.py']
    source_hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in source_paths}
    for path in source_paths:
        dest = out/'source_snapshot'/path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    dump(out/'source_hashes.json', source_hashes)
    dump(out/'config.json', cfg)
    dump(out/'plan.json', dict(id=rid, backend='numpy_cpu', numpy=np.__version__, python=sys.version,
        independent_acceptance=False, comparison='previously viewed developmental replay; no post-comparison tuning',
        input_signature=input_signature(cfg), config_sha256=digest(DEFAULT_CONFIG),
        training='12 train / 6 dev complete sequences; old parent test12 excluded; dictionary uses all train inputs only',
        selection='readout labels restricted to visible and response-supported endpoints; dev macro MAE selects five fixed alphas',
        ridge_objective='mean squared error + alpha*sum(squared standardized-feature weights)',
        validity='basic spatial support only; not calibrated reliability or blackout detection',
        protocol='docs/NEURAL_RELATIVE_YAW_SPATIAL_V01.md', frozen_files=freeze))
    print('OUTPUT', out.relative_to(ROOT).as_posix(), flush=True)
    consumed = {}
    specs = [s for s in load(train_parent/'split_manifest.json') if s['split'] in ('train', 'dev')]
    expected = load(train_parent/'data_hashes.json')
    data = [read_sequence(train_parent, s, expected[s['name']], bundles[0], consumed) for s in specs]
    for d in data:
        d['population'], d['support'], _ = population(d['x'], cfg)
    def collect(split, representation, label_only=False):
        xx, yy, gg = [], [], []
        for group, d in enumerate(data):
            if d['spec']['split'] != split:
                continue
            mask = (d['visible'] & d['support']) if label_only else np.ones(len(d['y']), dtype=bool)
            xx.append(d[representation][mask]); yy.append(d['y'][mask]); gg.extend([group]*int(mask.sum()))
        return np.concatenate(xx), np.concatenate(yy), np.asarray(gg)
    x, _, _ = collect('train', 'population')
    print('FIT fixed 16-unit dictionary', x.shape, flush=True)
    learned, learning = learn_dictionary(x, cfg)
    random = random_dictionary(x.shape[1], cfg)
    dump(out/'dictionary_learning.json', dict(objective_history=learning, no_labels=True,
        train_rows=len(x), iterations=cfg['spatial']['learning_iterations'],
        note='fixed iteration budget, no convergence claim; train readout re-encodes with frozen dictionary'))
    models = {}
    selections = {}
    for method, basis in [('direct_population', np.empty((0, x.shape[1]))), ('random_spatial', random), ('learned_spatial', learned)]:
        print('FIT readout', method, flush=True)
        for d in data:
            d['design'] = d['population'] if method == 'direct_population' else encode(d['population'], basis, cfg)
        tx, ty, _ = collect('train', 'design', True)
        dx, dy, dg = collect('dev', 'design', True)
        readout, selections[method] = fit_readout(tx, ty, dx, dy, dg, cfg)
        model = SpatialYaw(cfg, method, basis, readout, dict(training_run=train_parent.name,
            training_names=[s['name'] for s in specs if s['split'] == 'train'], source_hashes=source_hashes,
            label_interval='p-5..p-3', supervised_readout=True, input_only_dictionary=True))
        model.save(out/'models'/method)
        restored = SpatialYaw.load(out/'models'/method)
        np.testing.assert_array_equal(model.predict_features(data[0]['x'])[0], restored.predict_features(data[0]['x'])[0])
        models[method] = restored
    dump(out/'model_selection.json', selections)
    frozen_models = {p.relative_to(out).as_posix(): digest(p) for p in (out/'models').rglob('*') if p.is_file()}
    dump(out/'models_frozen_before_comparison.json', frozen_models)
    # Only now load the fixed comparison set. It has been seen in prior research.
    test_specs = load(test_parent/'fresh_test_manifest.json')
    expected = load(test_parent/'fresh_input_hashes.json')
    records = []
    per_sequence = []
    step_verification = []
    for s in test_specs:
        d = read_sequence(test_parent, s, expected[s['name']], bundles[1], consumed)
        support = population(d['x'], cfg)[1]
        pred = {'fixed_analytic': d['analytic']}
        valid = {'fixed_analytic': np.isfinite(d['analytic']) & support}
        for method, model in models.items():
            pred[method], valid[method], _ = model.predict_features(d['x'])
        common = np.logical_and.reduce(list(valid.values()))
        item = dict(sequence=s['name'], tx_m_s=s['tx'], loss_frames=s['loss_frames'], methods={})
        for method in comparison['methods']:
            item['methods'][method] = dict(visible=statistics(pred[method], d['y'], valid[method], d['visible']),
                common_visible=statistics(pred[method], d['y'], valid[method], d['visible'] & common),
                all=statistics(pred[method], d['y'], valid[method], np.ones(72, dtype=bool)),
                mixed_history=statistics(pred[method], d['y'], valid[method], d['visible'] & ~d['rich9']),
                unobservable=statistics(pred[method], d['y'], valid[method], ~d['visible']),
                diagnostics=sequence_diagnostics(s, d['frames'], d['y'], d['visible'], pred[method], valid[method], cfg['frame_interval_s']))
        per_sequence.append(item)
        for i, frame in enumerate(d['frames']):
            records.append(dict(sequence=s['name'], frame=int(frame), interval_start_frame=int(frame-5), interval_end_frame=int(frame-3),
                gt=float(d['y'][i]), target_visible=bool(d['visible'][i]), history_rich=bool(d['rich9'][i]),
                common=bool(common[i]), tx_m_s=s['tx'], methods={method:dict(valid=bool(valid[method][i]),
                    prediction_deg_s=float(pred[method][i]) if valid[method][i] else None,
                    raw_diagnostic_prediction_deg_s=float(pred[method][i]) if np.isfinite(pred[method][i]) else None)
                    for method in comparison['methods']}))
        with np.load(d['folder']/'local_v1_rates.npz', allow_pickle=False) as f:
            patch = f['rates'][4]
        for method, model in models.items():
            output = model.step(patch, 24, cfg['frame_interval_s'], input_signature(cfg))
            # Stored features are float32; native recovery runs float64. Record numerical replay tolerance.
            feature_prediction = pred[method][0]
            if output['valid'] != bool(valid[method][0]):
                raise RuntimeError('native interface validity differs from cached features')
            difference = None if not output['valid'] else abs(output['yaw_rate_deg_s']-float(feature_prediction))
            if difference is not None and difference > 1e-3:
                raise RuntimeError('native interface differs from cached feature inference')
            step_verification.append(dict(sequence=s['name'], method=method, feature_prediction_difference=difference, output=output))
    summary = {}
    target = np.array([r['gt'] for r in records])
    visible = np.array([r['target_visible'] for r in records])
    common = np.array([r['common'] for r in records])
    rich = np.array([r['history_rich'] for r in records])
    for method in comparison['methods']:
        prediction = np.array([r['methods'][method]['prediction_deg_s'] if r['methods'][method]['valid'] else np.nan for r in records])
        valid = np.array([r['methods'][method]['valid'] for r in records])
        summary[method] = {label: statistics(prediction, target, valid, subset) for label, subset in
            [('visible', visible), ('common_visible', visible & common), ('all', np.ones(len(records), dtype=bool)),
             ('mixed_history', visible & ~rich), ('unobservable', ~visible)]}
        summary[method]['visible_macro_mae'] = float(np.mean([s['methods'][method]['visible']['mae'] for s in per_sequence]))
        # Concatenating sequences must not join independent false-rotation runs.
        for label in ('visible', 'common_visible', 'all', 'mixed_history', 'unobservable'):
            summary[method][label]['longest_false_rotation_frames'] = max(s['methods'][method][label]['longest_false_rotation_frames'] for s in per_sequence)
    base = summary['fixed_analytic']['common_visible']
    candidate = summary['learned_spatial']['common_visible']
    relative = (base['mae']-candidate['mae'])/base['mae']
    regressions = [s['sequence'] for s in per_sequence if
        s['methods']['learned_spatial']['common_visible']['mae'] > s['methods']['fixed_analytic']['common_visible']['mae']+comparison['per_sequence_mae_regression_budget_deg_s']]
    coverage_drop = summary['fixed_analytic']['all']['coverage']-summary['learned_spatial']['all']['coverage']
    checks = dict(mae_improvement=relative >= comparison['minimum_relative_mae_improvement'],
        p95_nonincrease=candidate['p95'] <= base['p95'],
        false_rotation_nonincrease=candidate['false_rotation_count'] <= base['false_rotation_count'],
        per_sequence_nonregression=not regressions, coverage_nonregression=coverage_drop <= comparison['coverage_regression_budget'])
    decision = dict(advance=all(checks.values()), checks=checks, relative_mae_improvement=relative,
        regression_sequences=regressions, coverage_drop=coverage_drop, independent_acceptance=False,
        action='new-data validation only; no live integration' if all(checks.values()) else 'retain failed candidate; no integration, no post-comparison structure tuning')
    dump(out/'summary.json', summary)
    dump(out/'per_sequence.json', per_sequence)
    dump(out/'predictions.json', records)
    dump(out/'native_interface_replay.json', step_verification)
    dump(out/'decision.json', decision)
    dump(out/'consumed_input_hashes.json', consumed)
    for group, root in [(frozen_models, out), (source_hashes, ROOT), (consumed, ROOT)]:
        if any(digest(root/p) != h for p, h in group.items()):
            raise RuntimeError('source/model/input changed during run')
    verify_freeze(freeze)
    lines = ['# 低速旋转空间分支 v01 固定开发对照', '',
        '冻结V1，12训练/6开发；12段对照轨迹已在前轮查看，本轮不是独立验收。仅一个16单元候选，未在结果后调整结构。', '',
        '| 方法 | 共同可见MAE °/s | P95 °/s | 零旋转误报数 | 全部端点有效率 |', '|---|---:|---:|---:|---:|']
    for method in comparison['methods']:
        m = summary[method]['common_visible']
        lines.append(f"| {method} | {m['mae']:.4f} | {m['p95']:.4f} | {m['false_rotation_count']}/{m['zero_count']} | {summary[method]['all']['coverage']:.2%} |")
    lines += ['', f"学习空间层相对解析MAE改善：{relative:.2%}。进入下一阶段：{decision['advance']}。",
        f"预定检查：{checks}；超过0.02°/s逐序列退步预算的序列数：{len(regressions)}。", '',
        '基础valid只检查局部支持，不能等同可信检测。全部端点包含遮挡；不可观测区间和混合历史另报，缺失不填零。',
        '逐序列误差、方向、假旋转连续长度、事件窗、恢复和不重叠累计缺口见per_sequence.json；完整预测见predictions.json。',
        '本套数据包含静止/纯平移片段、已知纹理家族的新实例与两种深度布局；未覆盖中高速、真实自然场景或独立新深度验收。',
        '直接群体读出2080维，随机/学习空间层16维。字典重建与最终偏航是不同目标；没有证明生物运动偏好或STDP。',
        '基础开发目标：逐序列MAE<=0.2，P95<=0.5，覆盖>=95%，适用符号准确率>=95%；本表不能替代逐条件及独立验收。',
        '空间层学习只接收训练输入；线性读出使用训练标签，开发集仅选择固定正则。旧测试12段未参与本轮。',
        f"冻结文件{len(freeze)}个哈希一致；模型保存/加载数值一致，36次原生率接口回放通过。",
        '结论：'+decision['action']]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    dump(out/'verification.json', dict(frozen_files_unchanged=True, frozen_file_count=len(freeze),
        consumed_inputs_verified=len(consumed), sources_unchanged=True, model_roundtrip_exact=True,
        native_interface_replays=len(step_verification), no_new_stimuli=True, no_live_integration=True))
    dump(out/'completion.json', dict(complete=True, advance=decision['advance'], independent_acceptance=False,
        elapsed_s=time.perf_counter()-started, endpoints=len(records), train_sequences=12, dev_sequences=6, comparison_sequences=12))
    artifact.update(status='completed', input_sha256=consumed)
    dump(out/'artifact.json', artifact)
    # Change only this new registry row; preserve every existing entry and line.
    registry = ROOT/'experiments/registry.csv'
    text = registry.read_bytes().decode('utf-8')
    lines = text.splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines) if line.startswith(rid+',')]
    if len(matches) != 1:
        raise RuntimeError('cannot locate new registry row')
    lines[matches[0]] = lines[matches[0]].replace(',running,', ',completed,', 1)
    with registry.open('w', encoding='utf-8', newline='') as stream:
        stream.write(''.join(lines))
    checksums = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob('*') if p.is_file()}
    dump(out/'checksums.json', checksums)
    print(json.dumps(dict(output=out.relative_to(ROOT).as_posix(), decision=decision,
        common_visible={k: v['common_visible'] for k, v in summary.items()}), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
