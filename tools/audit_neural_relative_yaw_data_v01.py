"""Read-only P0 inventory; writes a new audit, never edits frozen implementations."""
import array
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(p):
    return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def main():
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = ROOT/'experiments/validation'/f'{stamp}__neural_relative_yaw_data_audit__stdlib_cpu__r01'
    out.mkdir(exist_ok=False)
    evidence, inventory, failures = {}, [], []

    def verify(p, expected=None):
        relative = p.relative_to(ROOT).as_posix()
        if not p.is_file():
            failures.append('missing: '+relative)
            return None
        digest = sha(p)
        evidence[relative] = digest
        if expected is not None and digest != expected:
            failures.append('hash mismatch: '+relative)
        return digest

    for p in sorted((ROOT/'experiments/validation').glob('*baseline*')):
        if not (p/'plan.json').exists():
            inventory.append(dict(run_id=p.name, status='no_plan_not_selected'))
            continue
        plan = load(p/'plan.json')
        inventory.append(dict(run_id=p.name, bundle=plan.get('bundle'),
                              v1_files=len(list(p.glob('*/monitors/v1/rates.f32'))),
                              mt_files=len(list(p.glob('*/monitors/mt_normalization/values.f32'))),
                              scope='inventory_only_except_selected_time_suite'))
    candidates = [p for p in (ROOT/'experiments/validation').glob('*time_acceptance_baseline*')
                  if len(list(p.glob('*/monitors/v1/rates.f32'))) == 11]
    if len(candidates) != 1:
        raise ValueError('Need exactly one complete eleven-case local response candidate')
    baseline = candidates[0]
    plan = load(baseline/'plan.json')
    bundle = ROOT/plan['bundle']
    manifest = load(bundle/'manifest.json')
    capture = ROOT/manifest['source_capture']
    verify(bundle/'manifest.json'); verify(bundle/'intrinsics.json')
    if load(bundle/'intrinsics.json') != manifest['intrinsics']:
        failures.append('bundle intrinsics mismatch')
    registry = {r['path']: r for r in csv.DictReader((ROOT/'input/registry.csv').open(encoding='utf-8-sig'))}
    verify(ROOT/'input/registry.csv'); verify(baseline/'plan.json'); verify(baseline/'completion.json')
    if not load(baseline/'completion.json').get('complete'):
        failures.append('baseline incomplete')
    # Verify the original capture checksum contract, including all image payloads.
    verify(capture/'checksums.json')
    for relative, digest in load(capture/'checksums.json').items():
        verify(capture/relative, digest)
    freeze = ROOT/'configs/prototypes/relative_yaw_freeze_v01.json'
    verify(freeze)
    for relative, digest in load(freeze)['files_sha256'].items():
        verify(ROOT/relative, digest)
    conditions, timing = [], []
    for c in manifest['conditions']:
        name = c['name']; folder = baseline/name
        print('AUDIT', name, flush=True)
        cfg = load(folder/'model_config.json'); report = load(folder/'model_report.json')
        verify(folder/'model_config.json'); verify(folder/'model_report.json')
        dat = bundle/c['dat']; digest = verify(dat, c['sha256'])
        indexed = registry.get(dat.relative_to(ROOT).as_posix())
        if not indexed or indexed['sha256'] != digest:
            failures.append(name+': input registry missing/mismatch')
        with dat.open('rb') as f:
            header = f.read(25)
        truth_path = bundle/c['truth']; verify(truth_path, c['truth_sha256'])
        gt = rows(truth_path); raw = rows(capture/name/'frames.jsonl')
        n = c['frames']; dt = manifest['frame_ms']/1000
        checks = dict(config_frame_ms=cfg['frame_ms'] == manifest['frame_ms'],
                      intrinsics=cfg['intrinsics'] == manifest['intrinsics'],
                      complete=report.get('complete') is True and report['frames'] == n,
                      dat_size=dat.stat().st_size == 25+c['width']*c['height']*c['channels']*n,
                      truth_frames=len(gt) == n and [g['frame'] for g in gt] == list(range(n)),
                      raw_frames=len(raw) == n and [g['index'] for g in raw] == list(range(n)),
                      sequence_times=all(abs(g['sequence_time_s']-i*dt)<1e-8 for i,g in enumerate(raw)),
                      source_timestamp_link=all(g['source_scene_timestamp_raw']==r['scene_timestamp_raw'] for g,r in zip(gt,raw)),
                      images_exist=all((capture/name/r['scene_path']).is_file() for r in raw))
        layers = {}
        for layer, filename in [('v1','rates.f32'),('mt_normalization','values.f32'),('mt_vectors','values.f32')]:
            directory = folder/'monitors'/layer
            meta = load(directory/'metadata.json'); verify(directory/'metadata.json')
            shape = ([meta['frames'],3,28,meta['height'],meta['width']] if layer=='v1' else meta['shape'])
            binary = directory/filename
            verify(binary)
            checks[layer+'_size'] = binary.stat().st_size == math.prod(shape)*4
            checks[layer+'_indices'] = meta['sample_indices'] == list(range(n))
            checks[layer+'_times'] = all(abs(t-i*dt)<1e-8 for i,t in enumerate(meta['timestamps_s'])) and len(meta['timestamps_s'])==n
            if layer=='v1':
                checks['v1_input_hash'] = meta['provenance']['input_sha256'] == digest
                checks['v1_dt'] = abs(meta['frame_interval_s']-dt)<1e-10
            sample_stats=[]; frame_values=math.prod(shape[1:])
            with binary.open('rb') as f:
                for i in [0,20,n-1]:
                    f.seek(i*frame_values*4)
                    values=array.array('f'); values.frombytes(f.read(frame_values*4))
                    if sys.byteorder!='little': values.byteswap()
                    finite=all(math.isfinite(v) for v in values)
                    sample_stats.append(dict(frame=i,finite=finite,minimum=min(values),maximum=max(values)))
                    if not finite: failures.append(name+': nonfinite sampled '+layer)
            layers[layer]=dict(path=binary.relative_to(ROOT).as_posix(),shape=shape,units=meta['units'],sampled_frames=sample_stats)
        for key, ok in checks.items():
            if not ok: failures.append(name+': '+key)
        conditions.append(dict(case=name,phase=c['phase'],stimulus_id=c['stimulus_id'],
                               input_sha256=digest,checks=checks,layers=layers,dat_header_hex=header.hex(),
                               raw_frames=(capture/name/'frames.jsonl').relative_to(ROOT).as_posix(),
                               truth=truth_path.relative_to(ROOT).as_posix(),split='development_diagnostics_only'))
        for p in range(8,n):
            timing.append(dict(case=name,response_frame=p,source_start_frame=p-8,source_end_frame=p,
                               nominal_center_frame=p-4,available_after_frame=p,
                               recorded_timestamp_s=p*dt,model_available_timestamp_s=(p+1)*dt,
                               proposed_target_start_frame=p-5,proposed_target_end_frame=p-3,
                               proposed_target_duration_s=2*dt,primary_development_window=p>=20))
    def dump(name, value):
        (out/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    dump('inventory.json',inventory); dump('conditions.json',conditions)
    dump('evidence_sha256.json',evidence)
    with (out/'timing_alignment.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(timing[0]));w.writeheader();w.writerows(timing)
    dump('split_manifest.json',dict(status='development_assignment_only_no_independent_test',
         sequences=[dict(case=c['case'],role=c['split'],group='airsimnh_road090_time_suite') for c in conditions],
         train=[],validation=[],independent_test=[],reason='Single map/path and previously inspected trajectories; no cross-texture evidence. Freeze grouped splits after adding independent texture/scene instances.',
         reserved='relative_yaw_acceptance_v01 new capture is excluded from neural development'))
    dump('completion.json',dict(complete=True,checks_ok=not failures,failures=failures,
         model_run=False,training=False,native_numpy_loader_executed=False,
         binary_validation='full SHA256 and sizes; stdlib float32 decoding/finite checks at frames 0,20,99 only; not full-array numerical validation'))
    dump('plan.json',dict(input_bundle=plan['bundle'],parent_run=baseline.name,capture=capture.name,
         python=platform.python_version(),backend='stdlib_cpu',command='python tools/audit_neural_relative_yaw_data_v01.py',
         probe_training=False,frame_ms=manifest['frame_ms'],source_sha256=sha(Path(__file__))))
    text = '''# 神经相对偏航 P0 数据及时间审计

审计范围：旧时间接口开发套件11条件；其他历史baseline只盘点文件数量，不代表已完成相同深度审计。
未执行模型、训练、采集或几何观察器替换。

## 可用数据

11条件各100帧，320×96，指定序列间隔104ms。每条件均存在完整V1、MT八方向活动与MT向量文件。
原始640×192图像、逐帧实际scene_pose、原始时间戳与320×96内参均有本地来源；详细校验见conditions.json及evidence_sha256.json。
旧路径/服务器绝对路径保留为历史证据；本审计通过plan和manifest定位本地目录，没有改写原文件。
V1为3×28×H×W连续Hz，MT是无量纲方向证据，不是像素速度，也不是脉冲。

## 时间对应与标签建议（尚未训练验证）

响应帧p读取图像p−8至p，名义滤波中心p−4；p<8含零填充历史。主开发窗口沿用p=20…99。
建议首轮中心目标使用实际位姿p−5→p−3的平均偏航率（0.208秒）和该区间角增量；p−4中心只是名义时间，不声称精确有效延迟。
该区间位于已用输入支持内，可因果输出。timing_alignment.csv逐帧列出对应关系；这是候选标签合同，需在训练前固定。
原几何输出p−4→p为0.416秒区间，不能与上述神经目标混为一谈；后续对等比较必须统一所属区间。
刺激truth.jsonl的source_lo/source_hi描述相邻区间，不能直接拿nominal_yaw_rate_deg_s按p对齐当神经中心标签。
训练/评分应从实际scene_pose计算指定区间的相对旋转；保留FRD→光学坐标变换和右转为正，不能用命令速率代替位姿真值。
available_after_frame=p表示处理完图像p后可用；原模型available_timestamp_s=(p+1)dt是模型帧末约定，不是实测延迟。
sequence_time_s是指定序列时间；scene_timestamp_raw为另存的原始曝光时间戳，不能互相替代。

## 划分和待补清单

旧11条件全部限定为开发诊断。不随机切相邻帧；目前不宣称存在跨纹理独立测试集。
其他历史baseline有响应，但需进一步核对冻结来源、地图/路线重合及序列近重复后，才决定是否加入训练或分组验证。
需要独立纹理/场景实例、深度布局和未见速度/轨迹组合，才能评估泛化；当前道路套件不足以支撑这些结论。
新的几何偏航独立验收集保持原用途，未纳入此次神经数据划分。
已选11条件不需要重放V1/MT；时空约束特征尚待从V1计算，属于下一步探针任务。
本机两个已检查Python均无NumPy，因此未执行项目原生加载器；已全量计算响应哈希与尺寸，并用标准库解码0/20/99帧检查有限值。完整数组数值扫描和原生加载仍待在具备NumPy的环境执行，不能把本审计当作完整数值验收。

## 下一步

先固定标签区间和序列分组方案，配置NumPy运行环境并完成原生加载检查，再提取空间MT、V1及V1约束三类探针特征。
当前冻结src/mstd、权重、几何协议与验收输入均不修改；共享registry仅追加本次审计行。
'''
    text += '\n审计检查异常数：'+str(len(failures))+'。详见completion.json。\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    shutil.copy2(__file__,out/'audit_source.py')
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',
                  stimulus_ids=[c['stimulus_id'] for c in conditions],input_paths=[plan['bundle']],
                  input_sha256=evidence[(bundle/'manifest.json').relative_to(ROOT).as_posix()],
                  parent_run_ids=[baseline.name,capture.name],
                  notes='P0 read-only data/time audit; no model run/training. Full payload hashes; sampled finite checks; native NumPy load pending; development-only split.')
    dump('artifact.json',artifact)
    index=ROOT/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig',newline='') as f: keys=csv.DictReader(f).fieldnames
    with index.open('a',encoding='utf-8',newline='') as f:
        csv.DictWriter(f,fieldnames=keys).writerow(dict(id=out.name,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=';'.join(artifact['parent_run_ids']),stimulus_ids=';'.join(artifact['stimulus_ids']),notes=artifact['notes']))
    print('OUTPUT',out.relative_to(ROOT).as_posix(), 'FAILURES',len(failures),flush=True)


if __name__ == '__main__':
    main()
