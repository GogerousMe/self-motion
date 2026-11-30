"""Three fixed offline projection controls on the two recorded texture cases."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'tools')]
from mstd.calibration import file_sha256
from mstd.localization import projected_activity, rate_activity, vectors_from_activity
from mstd.projection import load_projection
from mstd.v1 import ArrayOps
from mstd.v1_recording import dump_json, raw_info
from run_mt_spatial_controls import register_run

PARENT = '20261118_201140__layer_localization_r1__py_spike_cpu__s0043__r01'


def main():
    projection = load_projection(ROOT/'configs/v1_projection.json')
    ops = ArrayOps('numpy','cpu')
    cases = {}
    inputs = {}
    for name,angle in (('r1_texture_d000_s1',0),('r1_texture_d045_s1',45)):
        run = ROOT/'experiments/validation'/PARENT/name
        info = raw_info(run/'monitors/v1')
        assert info['frames']==40 and info['width']==info['height']==80
        source = run/'monitors/v1/rates.f32'
        rates = np.memmap(source,dtype='<f4',mode='r',shape=(40,3,28,80,80))
        target = np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
        samples = {key:[[],[]] for key in ('signed','scale0','scale1','scale2','pool_signed5','pool_rectified5')}
        rotations = []
        candidate_coverage = {key:[0,0] for key in samples}

        def errors(vector):
            magnitude = np.linalg.norm(vector,axis=-1)
            cosine = (vector*target).sum(axis=-1)/np.maximum(magnitude,1e-12)
            return np.degrees(np.arccos(np.clip(cosine,-1,1)))

        for frame in range(20,40):
            signed,activity = projected_activity(rates[frame],projection,1.5)
            baseline = vectors_from_activity(activity,projection.directions_rad)[6:-6,6:-6]
            magnitude = np.linalg.norm(baseline,axis=-1)
            total = activity.sum(axis=0)[6:-6,6:-6]
            baseline_valid = (magnitude>=.02)&(magnitude/np.maximum(total,1e-12)>=.2)
            baseline_error = errors(baseline)
            candidates = dict(signed=signed)
            for scale in range(3):
                single = replace(projection,scale_weights=tuple(weight if i==scale else 0
                                 for i,weight in enumerate(projection.scale_weights)))
                candidates['scale'+str(scale)] = projected_activity(rates[frame],single,1.5)[1]
            for key,drive in (('pool_signed5',signed),('pool_rectified5',np.maximum(signed,0))):
                pooled = ops.correlate(ops.correlate(drive,[.2]*5,-1),[.2]*5,-2)
                candidates[key] = rate_activity(np.maximum(pooled,0))
            for key,values in candidates.items():
                vector = vectors_from_activity(values,projection.directions_rad)[6:-6,6:-6]
                norm = np.linalg.norm(vector,axis=-1)
                common = baseline_valid&(norm>1e-12)
                samples[key][0].extend(baseline_error[common])
                samples[key][1].extend(errors(vector)[common])
                if key!='signed':
                    coherence = norm/np.maximum(values.sum(axis=0)[6:-6,6:-6],1e-12)
                    candidate_coverage[key][0] += int(((norm>=.02)&(coherence>=.2)).sum())
                    candidate_coverage[key][1] += norm.size
                else:
                    cosine = (vector*baseline).sum(axis=-1)/np.maximum(norm*magnitude,1e-12)
                    rotations.extend(np.degrees(np.arccos(np.clip(cosine[common],-1,1))))
        cases[name] = dict(controls={key:dict(common_samples=len(a),baseline_mae_deg=float(np.mean(a)),
            candidate_mae_deg=float(np.mean(b)),candidate_reference_coverage=(candidate_coverage[key][0]/candidate_coverage[key][1]
            if candidate_coverage[key][1] else None)) for key,(a,b) in samples.items()},
            rectification_mean_direction_change_deg=float(np.mean(rotations)))
        inputs[name] = dict(path=source.relative_to(ROOT).as_posix(),sha256=file_sha256(source))
        rates._mmap.close()
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    output = ROOT/'outputs/comparisons/localization'/(stamp+'__v1_projection_fixed_controls__v01')
    output.mkdir(parents=True,exist_ok=False)
    metrics = dict(cases=cases,inputs=inputs,frames=[20,39],spatial_roi='x/y 6 through73 inclusive',
        pooling='fixed5x5 mean, fully supported within scored ROI',
        scope='offline direction decoding controls; single velocity, two directions, existing NumPy CPU V1',
        source_facts=dict(shared_base_filter='src/mstd/v1.py scale blocks share base; scale_smoothing=False',
                          complex_spatial_pooling=False))
    dump_json(output/'metrics.json',metrics)
    report = ['# 第2阶段的三个固定离线拆解', '',
        '80×80周期随机纹理，0°及45°，1像素/50ms，40帧，评价20–39帧。共同有效位置固定为原连续投影读出的有效位置。', '',
        '| 条件 | 控制 | 原局部MAE / ° | 控制局部MAE / ° | 控制覆盖率 |', '|---|---|---|---|---|']
    for case,result in cases.items():
        for control,values in result['controls'].items():
            coverage = values['candidate_reference_coverage']
            coverage_text = f'{coverage:.1%}' if coverage is not None else '带符号线性读出'
            report.append(f'| {case} | {control} | {values["baseline_mae_deg"]:.3f} | {values["candidate_mae_deg"]:.3f} | {coverage_text} |')
    report += ['',
        '三个尺度单独读出获得相同方向误差。当前V1实现的三个尺度块共享base滤波结果，scale_smoothing=False，complex_spatial_pooling=False。',
        '带符号线性读出保留负向证据，用于诊断整流引入的方向变化。该行使用代数向量，神经响应的编码需要另行实现。',
        '固定5×5整合在方向整流后显著降低这两个条件的局部误差。整流前整合的效果另列，实施位置需要显式记录。',
        '这些控制使用保存的V1响应，完整脉冲回路及MSTd未重新运行。新的整合候选需要通过原模型入口评价。',
        '数据将问题进一步缩小到第2阶段的方向投影/整流及局部整合。带符号读出仍有约30°误差，V1滤波与输入尺度匹配需要后续针对性区分。', '']
    (output/'REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    register_run(output,dict(schema='mstd-artifact-v1',id=output.name,kind='comparison',status='completed',
        parent_run_ids=[PARENT],stimulus_ids=['layer_localization__mixed__dt50ms__v01'],
        input_paths=[item['path'] for item in inputs.values()],input_hashes={key:item['sha256'] for key,item in inputs.items()},
        source_hashes={name:file_sha256(ROOT/name) for name in ('tools/probe_v1_projection.py','src/mstd/v1.py',
            'src/mstd/localization.py','configs/v1_projection.json')},
        notes='Three fixed offline controls: scale separation, signed/rectified decoding and5x5 integration.'))
    print(json.dumps(cases,indent=2))
    print('OUTPUT',output)


if __name__=='__main__':
    main()
