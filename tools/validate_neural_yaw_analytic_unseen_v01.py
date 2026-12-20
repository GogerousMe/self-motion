"""One fresh synthetic verification, rules frozen before any images are generated."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
import struct
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'cache/time_acceptance_python_deps'), str(ROOT/'src'), str(ROOT/'tools/prototypes'), str(ROOT/'tools')]
import numpy as np
import cv2
from neural_yaw_analytic_repair_v01 import AnalyticRepair, CONFIG
from neural_relative_yaw_spatial_v01 import read_config, input_signature, digest
from neural_yaw_reliability_filter_audit_v01 import SAMPLE_XY
from neural_yaw_texture_check_v01 import W, H, FX, append_registry
from audit_neural_yaw_analytic_repair_v01 import metrics, recovery
from run_neural_relative_yaw_spatial_v01 import load, dump, verify_freeze
from mstd.v1 import MotionEnergyV1
from mstd.calibration import STIM_SIGNATURE, inspect_stimulus
DT, N = .104, 96
PARENT = '20261203_205656__neural_yaw_analytic_repair__numpy_cpu__r01'


def specifications():
    result = []
    for fi, family in enumerate(('difference_noise', 'crossed_grid')):
        for li, layout in enumerate(('plane4p5', 'stripes4_10')):
            seed = 1700001+100*fi+10*li
            rng = np.random.default_rng(seed)
            rates = np.zeros(N-1)
            cursor = int(rng.integers(17, 21))
            sign = 1 if (fi+li) % 2 == 0 else -1
            for value in (sign*.75, 0., -sign*1.25, sign*1.75, 0.):
                end = min(N-1, cursor+int(rng.integers(10, 14)))
                rates[cursor:end] = value
                cursor = end
            initial = float(rng.uniform(-4.5, 4.5))
            for motion in ('static', 'translation', 'yaw', 'mixed'):
                rr = rates if motion in ('yaw', 'mixed') else np.zeros(N-1)
                angles = np.r_[initial, initial+np.cumsum(rr)*DT]
                tx = (sign*.085) if motion in ('translation', 'mixed') else 0.
                for loss in ([False, True] if motion == 'mixed' else [False]):
                    result.append(dict(name=f'{family}_{layout}_{motion}'+('_loss' if loss else ''),
                        family=family, layout=layout, motion=motion, seed=seed, tx=tx,
                        loss_frames=[38+fi+li, 47+fi+li] if loss else None,
                        rate_intervals=rr.tolist(), angles_deg=angles.tolist()))
    return result


def atlas(family, seed):
    rng = np.random.default_rng(seed)
    if family == 'difference_noise':
        noise = rng.normal(size=(1024, 1024)).astype('f4')
        x = cv2.GaussianBlur(noise, (0, 0), 1.2)-cv2.GaussianBlur(noise, (0, 0), 4.)
    else:
        yy, xx = np.indices((1024, 1024)); x = np.zeros_like(xx, dtype=float)
        for angle in (.31, 1.22, 2.17):
            period = rng.uniform(10, 22)
            x += np.sin((xx*np.cos(angle)+yy*np.sin(angle))*2*np.pi/period+rng.uniform(0, 6.28))
        x += .35*np.sin(xx*.11)*np.sin(yy*.17)
    image = np.clip(127.5+42*(x-x.mean())/x.std(), 0, 255).astype('uint8')
    return cv2.copyMakeBorder(image, 512, 512, 512, 512, cv2.BORDER_REFLECT_101)


def world_points(layout, angle, tx, pixels):
    x = (pixels[..., 0]-(W-1)/2)/FX; y = (pixels[..., 1]-(H-1)/2)/FX
    a = np.deg2rad(angle); rz = np.cos(a)-np.sin(a)*x; rx = np.cos(a)*x+np.sin(a)
    if np.any(rz <= 0): raise ValueError('ray behind camera')
    if layout == 'plane4p5': z = np.full_like(x, 4.5)
    elif layout == 'stripes4_10': z = np.where(np.floor((tx+4*rx/rz+.37)/1.3).astype(int) % 2 == 0, 4., 10.)
    else: raise ValueError('unknown held scene layout')
    return np.stack([tx+z*rx/rz, z*y/rz, z], -1)


def main():
    started = time.perf_counter(); cv2.setNumThreads(1)
    cfg = read_config(CONFIG); specs = specifications()
    old = ROOT/'experiments/validation'/PARENT
    # Check provenance rather than assuming that the last chat's rules remain current.
    old_hashes = load(old/'source_hashes.json')
    critical = ['tools/prototypes/neural_yaw_analytic_repair_v01.py',
                'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py',
                'tools/prototypes/neural_yaw_transition_guard_v01.py',
                CONFIG.relative_to(ROOT).as_posix()]
    assert all(digest(ROOT/p) == old_hashes[p] for p in critical)
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']; verify_freeze(freeze)
    assert PARENT in (ROOT/'experiments/registry.csv').read_text(encoding='utf-8-sig')
    existing_inputs = (ROOT/'input/registry.csv').read_text(encoding='utf-8-sig')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid = f'{stamp}__neural_yaw_unseen_160x48_f001920__py_rate_cpu__r01'
    sid = f'neural_yaw_unseen__160x48__f000096__dt104ms__v01__t{stamp}'
    assert sid not in existing_inputs
    out = ROOT/'experiments/validation'/rid; out.mkdir(exist_ok=False)
    bundle = ROOT/'input/stimuli/selfmotion'/sid; bundle.mkdir(exist_ok=False)
    sources = [Path(__file__), CONFIG, ROOT/'tools/audit_neural_yaw_analytic_repair_v01.py',
               ROOT/'tools/run_neural_relative_yaw_spatial_v01.py', ROOT/'tests/test_neural_yaw_unseen_v01.py',
               *sorted((ROOT/'tools/prototypes').glob('*.py'))]
    source_hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}
    for p in sources:
        dest = out/'source_snapshot'/p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
    dump(out/'source_hashes.json', source_hashes); dump(out/'config_frozen_before_generation.json', cfg)
    dump(out/'scene_manifest_before_generation.json', specs)
    plan = dict(id=rid, stimulus_id=sid, backend='py_rate_cpu', frame_interval_s=DT, frames_per_sequence=N,
        source_hashes=source_hashes, rules_match_parent=True, parent_run=PARENT,
        scope='fresh synthetic verification, not full independent acceptance or real-scene validation',
        inputs='new DoG noise/crossed-grid compositions and seeds; Z4.5 plane and Z4/10 stripes; new speeds .75/1.25/1.75, translation .085m/s',
        paired_loss='same seed/pose as mixed no-loss; 10 blank images; no GT in inference',
        primary_candidate='quality_instant', secondary='quality is prespecified ablation; not switched to primary after results',
        fitting=False, post_test_tuning=False, promotion=False,
        scoring='endpoints24..95, p-5..p-3 mean rate; common-visible paired and per-method coverage; false rotation>=.3',
        comparison_gate=dict(relative_mae_improvement=.1, per_sequence_mae_budget=.02, coverage_drop_budget=.01, p95_nonincrease=True, false_nonincrease=True),
        per_sequence_reference=dict(mae_max=.2, p95_max=.5, visible_coverage_min=.95, sign_accuracy_min=.95),
        missing='retain nulls; visible rejection and unobservable acceptance reported separately; no zero-fill',
        frozen_file_count=len(freeze), numpy=np.__version__, python=sys.version)
    dump(out/'plan_before_generation.json', plan)
    artifact = dict(schema='mstd-artifact-v1', id=rid, kind='validation', status='running', stimulus_ids=[sid],
        parent_run_ids=[PARENT], input_paths=[bundle.relative_to(ROOT).as_posix()], input_sha256={}, notes=plan['scope'])
    dump(out/'artifact.json', artifact)
    append_registry(ROOT/'experiments/registry.csv', dict(id=rid, kind='validation', path=out.relative_to(ROOT).as_posix(),
        legacy_path='', status='running', parent_run_ids=PARENT, stimulus_ids=sid, notes=plan['scope']))
    print('OUTPUT', out.relative_to(ROOT).as_posix(), flush=True)
    yy, xx = np.indices((H, W)); pixels = np.stack([xx, yy], -1)
    rows, conditions, sequence_results, data_hashes = [], [], [], {}
    for index, spec in enumerate(specs):
        print('SEQUENCE', index+1, len(specs), spec['name'], flush=True)
        texture = atlas(spec['family'], spec['seed']); far = np.roll(texture, (181, 93), (0, 1))
        model = MotionEnergyV1(W, H, DT); readout = AnalyticRepair(cfg)
        folder = out/'sequences'/spec['name']; folder.mkdir(parents=True, exist_ok=False)
        path = bundle/(spec['name']+'.dat'); patches, seq, poses = [], [], []
        def visible(frame): return spec['loss_frames'] is None or not spec['loss_frames'][0] <= frame <= spec['loss_frames'][1]
        with path.open('xb') as stream:
            stream.write(struct.pack('<ifiBiii', STIM_SIGNATURE, 1., 5, 1, W, H, N))
            for frame in range(N):
                world = world_points(spec['layout'], spec['angles_deg'][frame], spec['tx']*frame*DT, pixels)
                mx = (world[..., 0]*50+1024).astype('f4'); my = (world[..., 1]*50+1024).astype('f4')
                assert mx.min()>1 and mx.max()<2046 and my.min()>1 and my.max()<2046
                image = np.where(world[..., 2] == 10, cv2.remap(far, mx, my, cv2.INTER_LINEAR),
                                 cv2.remap(texture, mx, my, cv2.INTER_LINEAR)).astype('uint8')
                if not visible(frame): image[:] = 127
                stream.write(image.tobytes()); raw = model.step(image, frame*DT)
                poses.append(dict(frame=frame, time_s=frame*DT, angle_deg=spec['angles_deg'][frame], position_x_m=spec['tx']*frame*DT, texture_available=visible(frame)))
                if frame < 20: continue
                patch = np.stack([raw[0, :, y, x] for x, y in SAMPLE_XY]).reshape(32, 9, 28)
                patches.append(patch); prediction = readout.step(patch, frame, DT, input_signature(cfg))
                if frame < 24: continue
                seq.append(dict(sequence=spec['name'], frame=frame, family=spec['family'], layout=spec['layout'], motion=spec['motion'], loss=spec['loss_frames'] is not None,
                    gt=(spec['angles_deg'][frame-3]-spec['angles_deg'][frame-5])/(2*DT), target_visible=all(visible(p) for p in range(frame-5, frame-2)),
                    history_rich=all(visible(p) for p in range(frame-8, frame+1)), **prediction))
        assert inspect_stimulus(path)['frames'] == N
        h = digest(path); data_hashes[path.relative_to(ROOT).as_posix()] = h
        np.savez_compressed(folder/'local_v1_rates.npz', rates=np.asarray(patches, dtype='f4'), source_frames=np.arange(20, N), positions=np.asarray(SAMPLE_XY).reshape(32, 9, 2))
        data_hashes[(folder/'local_v1_rates.npz').relative_to(ROOT).as_posix()] = digest(folder/'local_v1_rates.npz')
        dump(folder/'recording_metadata.json', dict(schema='v1-sparse-patch-rates-v1', units='Hz', scale_index=0, layout='T_location_patch_filter',
            source_frames=list(range(20, N)), timestamps_s=[p*DT for p in range(20, N)], input_sha256=h, provenance=model.provenance()))
        dump(bundle/(spec['name']+'_poses.json'), poses); dump(folder/'predictions.json', seq)
        rows.extend(seq)
        common = lambda r: r['target_visible'] and all(r['methods'][m]['valid'] for m in cfg['methods'])
        sequence_results.append(dict(sequence=spec['name'], methods={m:dict(all=metrics(seq, m), visible=metrics(seq, m, lambda r:r['target_visible']),
            common_visible=metrics(seq, m, common), recovery=recovery(spec, seq, m)) for m in cfg['methods']}))
        conditions.append(dict(**spec, dat=path.name, sha256=h, poses=spec['name']+'_poses.json', response_path=folder.relative_to(ROOT).as_posix()))
        append_registry(ROOT/'input/registry.csv', dict(path=path.relative_to(ROOT).as_posix(), width=W, height=H, frames=N, channels=1, sha256=h, scope='reusable'))
        dump(bundle/'manifest.json', dict(status='running', plan=plan, conditions=conditions))
    common = lambda r: r['target_visible'] and all(r['methods'][m]['valid'] for m in cfg['methods'])
    summary = {m:{label:metrics(rows, m, subset) for label, subset in [
        ('all', lambda r:True), ('visible', lambda r:r['target_visible']), ('common_visible', common),
        ('unobservable', lambda r:not r['target_visible']), ('pure_translation', lambda r:r['motion']=='translation'),
        ('static', lambda r:r['motion']=='static'), ('pure_yaw', lambda r:r['motion']=='yaw'),
        ('mixed_visible', lambda r:r['motion']=='mixed' and r['target_visible'])]} for m in cfg['methods']}
    b, c = summary['base']['common_visible'], summary['quality_instant']['common_visible']
    improvement = (b['mae']-c['mae'])/b['mae']
    regressed = [s['sequence'] for s in sequence_results if s['methods']['quality_instant']['common_visible']['mae'] > s['methods']['base']['common_visible']['mae']+.02]
    checks = dict(mae_improvement=improvement >= .1, p95_nonincrease=c['p95'] <= b['p95'], false_nonincrease=c['false_rotation_count'] <= b['false_rotation_count'],
        per_sequence_nonregression=not regressed, coverage_nonregression=summary['base']['all']['coverage']-summary['quality_instant']['all']['coverage'] <= .01)
    per_condition_failures = {}
    for m in cfg['methods']:
        per_condition_failures[m] = [s['sequence'] for s in sequence_results if
            s['methods'][m]['visible']['mae'] is None or s['methods'][m]['visible']['mae']>.2 or s['methods'][m]['visible']['p95']>.5 or
            s['methods'][m]['visible']['coverage']<.95 or (s['methods'][m]['visible']['sign_accuracy'] is not None and s['methods'][m]['visible']['sign_accuracy']<.95)]
    decision = dict(primary='quality_instant', fresh_synthetic_comparison_pass=all(checks.values()), checks=checks, relative_mae_improvement=improvement,
        regressed_sequences=regressed, per_condition_reference_failures=per_condition_failures, formal_acceptance=False, promotion=False, post_test_tuning=False)
    dump(out/'summary.json', summary); dump(out/'per_sequence.json', sequence_results); dump(out/'decision.json', decision)
    dump(out/'predictions.json', rows); dump(out/'data_hashes.json', data_hashes)
    verify_freeze(freeze); assert all(digest(ROOT/p)==h for p,h in source_hashes.items()); assert all(digest(ROOT/p)==h for p,h in data_hashes.items())
    dump(bundle/'manifest.json', dict(status='completed', plan=plan, conditions=conditions))
    artifact.update(status='completed', input_sha256={p:h for p,h in data_hashes.items() if p.startswith('input/')}); dump(out/'artifact.json', artifact)
    dump(bundle/'artifact.json', dict(schema='mstd-artifact-v1', id=sid, kind='stimulus_bundle', status='completed', parent_run_ids=[PARENT],
        stimulus_ids=[sid], input_paths=[], input_sha256=digest(bundle/'manifest.json'), notes='New paired synthetic scene stimuli; all outputs and poses preserved.'))
    lines = ['# 冻结解析修正规则：新合成场景验证', '', '生成数据前冻结规则、清单与评分。20段、每段96帧；新纹理构成/实例、深度和低速组合。主候选仍为quality_instant。',
        '这是独立于旧调参数据的新合成验证，未覆盖自然场景或完整正式验收；没有根据结果调参或切换主候选。', '',
        '| 方法 | 可见MAE | 可见P95 | 可见零旋转误报 | 全端点覆盖 |', '|---|---:|---:|---:|---:|']
    for m,v in summary.items():
        q=v['visible']; lines.append(f"| {m} | {q['mae']:.4f} | {q['p95']:.4f} | {q['false_rotation_count']}/{q['zero_count']} | {v['all']['coverage']:.2%} |")
    lines += ['', '## 主候选固定判定', '', '```json', __import__('json').dumps(decision, ensure_ascii=False, indent=2), '```', '',
        '缺失保持null；全部端点覆盖、可见误拒与不可观测硬输出均保留。valid仍为支持/过渡筛查，trusted=null。逐序列失败、恢复和纯平移/纯偏航控制见原生JSON。',
        '该验证使用原合成相机和纹理投影框架，新纹理构成并不代表任意真实纹理泛化。共享V1/MT/平移入口未改。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    dump(out/'verification.json', dict(frozen_files_unchanged=len(freeze), rules_match_parent=True, input_files_verified=len(data_hashes), no_fitting=True, sources_unchanged=True))
    dump(out/'completion.json', dict(complete=True, sequences=len(specs), processed_frames=len(specs)*N, scored_endpoints=len(rows), elapsed_s=time.perf_counter()-started))
    reg=ROOT/'experiments/registry.csv'; text=reg.read_bytes().decode('utf-8'); ls=text.splitlines(keepends=True)
    ix=[i for i,l in enumerate(ls) if l.startswith(rid+',')]; assert len(ix)==1; ls[ix[0]]=ls[ix[0]].replace(',running,', ',completed,',1); reg.write_bytes(''.join(ls).encode('utf-8'))
    dump(out/'checksums.json', {p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()})
    print('COMPLETE',out.relative_to(ROOT).as_posix(), flush=True)
    print(__import__('json').dumps(dict(decision=decision, summary=summary)), flush=True)


if __name__ == '__main__': main()
