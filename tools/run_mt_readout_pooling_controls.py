"""Compare the recorded radius-zero MT readout with live radius-two pooling."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mstd.calibration import file_sha256
from mstd.data import V1Spec
from mstd.localization import direction_samples, direction_summary, motion_reference
from mstd.model import load_model_config
from mstd.readout import ReadoutConfig, heading_readout
from mstd.readout_pooling import SpatialReadoutPool
from mstd.simulation import simulate
from mstd.v1 import ArrayOps
from mstd.v1_recording import dump_json, iter_stimulus, raw_info
from run_layer_localization import kitti_cases
from run_mt_spatial_controls import register_run

DEFAULT = 'experiments/validation/20261118_205709__layer_localization_r1__py_spike_cuda__s0043__r01'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def prefix_hash(path,size):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        remaining = size
        while remaining:
            data = stream.read(min(remaining,1024*1024))
            if not data:
                raise ValueError(f'truncated baseline {path}')
            digest.update(data)
            remaining -= len(data)
    return digest.hexdigest()


def audit_recording(run,case):
    report = load(run/'model_report.json')
    info = raw_info(run/'monitors/v1')
    if not report['complete'] or info['frames']!=report['frames']:
        raise ValueError('source frame count or completion mismatch')
    if (info['width'],info['height'])!=(case['width'],case['height']):
        raise ValueError('source geometry mismatch')
    if abs(info['frame_interval_s']-report['model']['frame_interval_s'])>1e-9:
        raise ValueError('source input cadence mismatch')
    if report['input']['stimulus_sha256']!=case['stimulus_sha256']:
        raise ValueError('source input image provenance mismatch')
    arrays = 0
    for path in run.rglob('metadata.json'):
        metadata = load(path)
        if metadata.get('schema')!='mstd-layer-monitor-v1':
            continue
        source = path.parent/metadata['file']
        if not metadata['complete'] or source.stat().st_size!=int(np.prod(metadata['shape']))*4:
            raise ValueError(f'incomplete native array {source}')
        indices = metadata['sample_indices']
        if indices!=list(range(metadata['shape'][0])):
            raise ValueError(f'sparse native monitor {source}')
        step = metadata['dt_ms']/1000 if metadata.get('timestamp_reference')=='tick_end' else info['frame_interval_s']
        np.testing.assert_allclose(metadata['timestamps_s'],(np.arange(len(indices))+1)*step,atol=1e-8,rtol=0)
        values = np.memmap(source,mode='r',dtype='<f4',shape=tuple(metadata['shape']))
        if not all(np.isfinite(frame).all() for frame in values):
            raise ValueError(f'nonfinite native array {source}')
        values._mmap.close()
        arrays += 1
    rates = run/'monitors/v1/rates.f32'
    values = np.memmap(rates,mode='r',dtype='<f4',shape=(info['frames'],84,info['height'],info['width']))
    if not all(np.isfinite(frame).all() and (frame>=0).all() for frame in values):
        raise ValueError('invalid native V1 rates')
    values._mmap.close()
    return dict(frames=report['frames'],native_arrays=arrays+1,v1_sha256=file_sha256(rates))


def identity(baseline,candidate):
    checks = {}
    for reference_layer,candidate_layer in (
        ('mt_exc_rates','mt_exc_rates'),('mt_inh_rates','mt_inh_rates'),
        ('mt_filtered_rates','mt_filtered_rates'),('mt_readout_activity','mt_unpooled_readout_activity')):
        path = candidate/'monitors'/candidate_layer/'values.f32'
        checks[reference_layer] = prefix_hash(baseline/'monitors'/reference_layer/'values.f32',path.stat().st_size)==file_sha256(path)
    return checks


def references(case,count):
    if case['kind']=='kitti':
        metadata = load(ROOT/case['metadata'])
        stimulus = ROOT/case['stimulus']
        truth = [json.loads(line) for line in (stimulus.parent/metadata['truth_file']).read_text(encoding='utf-8-sig').splitlines()]
        spec = importlib.util.spec_from_file_location('image_reference',ROOT/'examples/compare_mt_flow_regions.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = [(np.empty((0,2)),np.empty((0,2)),np.empty(0,bool))]
        previous = None
        for frame,pixels in iter_stimulus(stimulus,count):
            if previous is not None:
                flow,valid,_ = module.reference(previous,pixels)
                y,x = np.nonzero(valid)
                result.append((np.column_stack((x,y)),flow[y,x],np.ones(len(x),bool)))
            previous = pixels
        return truth,result
    folder = ROOT/'input/stimuli/selfmotion/layer_localization__mixed__dt50ms__v01'
    if file_sha256(folder/case['stimulus'])!=case['stimulus_sha256']:
        raise ValueError('controlled stimulus hash mismatch')
    if file_sha256(folder/case['truth'])!=case['truth_sha256']:
        raise ValueError('controlled external truth hash mismatch')
    truth = [json.loads(line) for line in (folder/case['truth']).read_text(encoding='utf-8-sig').splitlines()]
    return truth,[motion_reference(case,truth,i,case['width'],case['height']) for i in range(count)]


def direction_stats(run,reference,count,transform=None):
    folder = run/'monitors/mt_readout_activity'
    metadata = load(folder/'metadata.json')
    path = folder/metadata['file']
    if (not metadata['complete'] or metadata['dtype']!='float32-le' or metadata['layout']!='TDYX'
            or metadata['units']!='dimensionless' or path.stat().st_size!=int(np.prod(metadata['shape']))*4):
        raise ValueError('complete native direction activity required')
    if metadata['sample_indices']!=list(range(metadata['shape'][0])):
        raise ValueError('every-frame direction recording required')
    values = np.memmap(path,mode='r',dtype='<f4',shape=tuple(metadata['shape']))
    samples = []
    for frame in range(20,count):
        activity = values[frame]
        if not np.isfinite(activity).all() or (activity<0).any():
            raise ValueError('invalid direction activity')
        if transform is not None:
            activity = transform(activity)
        positions,flow,moving = reference[frame]
        samples.append(direction_samples(activity,metadata['directions_rad'],positions,flow,moving))
    values._mmap.close()
    return direction_summary(samples),samples


def heading_stats(run,case,truth,count):
    report,config = load(run/'model_report.json'),load(run/'model_config.json')
    states = [json.loads(line) for line in (run/'estimates.jsonl').read_text(encoding='utf-8-sig').splitlines()][:count]
    spec = V1Spec(case['width'],case['height'],tuple(np.arange(8)*np.pi/4),**report['model']['intrinsics_px'])
    readout = ReadoutConfig(**config['mstd_readout'])
    candidates = [heading_readout(state['activity'],report['model']['mstd_template_centers_px'],spec,
                  state['winner_index'],True,readout)['alpha_x_deg'] for state in states]
    expected = [truth[i]['expected_heading_deg'] if case['kind']=='kitti' else case.get('heading_deg') for i in range(count)]
    valid = np.array([state['bearing_valid'] for state in states],bool)
    defined = np.array([value is not None for value in expected])
    errors = np.array([abs((value-reference+180)%360-180) if reference is not None else np.nan
                       for value,reference in zip(candidates,expected)])
    stable = np.arange(count)>=20
    accepted = stable&defined&valid
    summary = dict(evaluation_frames=int(stable.sum()),accepted_frames=int(valid[stable].sum()),
        accepted_fraction=float(valid[stable].mean()),
        candidate_mae_deg=float(errors[stable&defined].mean()) if defined[stable].any() else None,
        formal_mae_deg=float(errors[accepted].mean()) if accepted.any() else None,
        always_zero_mae_deg=float(np.mean([abs(expected[i]) for i in range(20,count)])) if defined[stable].all() else None)
    return summary,valid,errors


def compare(baseline,candidate,case,truth,reference,count,offline=False):
    first,samples_a = direction_stats(baseline,reference,count)
    pool = SpatialReadoutPool(ArrayOps('numpy','cpu'),case['width'],case['height'],2)
    second,samples_b = direction_stats(baseline if offline else candidate,reference,count,pool if offline else None)
    errors_a,errors_b = [],[]
    for a,b in zip(samples_a,samples_b):
        valid = a['valid']&b['valid']
        errors_a.extend(a['error'][valid]);errors_b.extend(b['error'][valid])
    heading_a,valid_a,heading_error_a = heading_stats(baseline,case,truth,count)
    result = dict(baseline_direction=first,candidate_direction=second,baseline_heading=heading_a,
        paired_local=dict(samples=len(errors_a),baseline_mae_deg=float(np.mean(errors_a)) if errors_a else None,
                          candidate_mae_deg=float(np.mean(errors_b)) if errors_b else None))
    if offline:
        result['candidate_heading'] = None
    else:
        heading_b,valid_b,heading_error_b = heading_stats(candidate,case,truth,count)
        common = valid_a&valid_b&np.isfinite(heading_error_a)&(np.arange(count)>=20)
        result.update(candidate_heading=heading_b,paired_heading=dict(frames=int(common.sum()),
            baseline_mae_deg=float(heading_error_a[common].mean()) if common.any() else None,
            candidate_mae_deg=float(heading_error_b[common].mean()) if common.any() else None))
    if case['name'].startswith('r1_texture'):
        result['texture_target_passed'] = (second['direction_mae_deg'] is not None
            and second['direction_mae_deg']<=22.5 and second['direction_coverage']>=.95)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,default=ROOT/DEFAULT)
    parser.add_argument('--include-kitti',action='store_true')
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--offline-only',action='store_true')
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--backend',choices=('torch','numpy'),default='torch')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--max-frames',type=int)
    args = parser.parse_args()
    source = args.source_run.resolve()
    if load(source/'artifact.json')['status']!='completed':
        raise ValueError('complete CUDA localization parent required')
    cases = load(source/'plan.json')['cases']
    for case in cases:
        case['source_recording'] = str(source/case['name'])
    if args.include_kitti:
        for case in kitti_cases():
            case['source_recording'] = str((ROOT/case['v1_recording']).parents[1])
            case['metadata'] = str(Path(case['stimulus']).with_suffix('.dat.json'))
            cases.append(case)
    if args.cases:
        if set(args.cases)-{case['name'] for case in cases}:
            parser.error('unknown selected case')
        cases = [case for case in cases if case['name'] in args.cases]
    if args.max_frames is not None and args.max_frames<=20:
        parser.error('evaluation needs frames after warmup20')
    audits = {}
    seeds = set()
    for case in cases:
        native = Path(case['source_recording'])
        case['stimulus_id'] = load(ROOT/case['metadata'])['stimulus_id'] if case['kind']=='kitti' else 'layer_localization__mixed__dt50ms__v01'
        audits[case['name']] = audit_recording(native,case)
        config = load_model_config(native/'model_config.json')
        seeds.add(config['spiking']['seed'])
        if config['mt_readout_radius'] or any(config[key]['enabled'] for key in ('mt_spatial','mt_competition','heading_feedback')):
            raise ValueError('source must be radius-zero with extra circuits disabled')
    plan = dict(source=str(source),cases=cases,baseline_radius=0,candidate_radius=2,
        pooling='5x5 mean of normalized MT direction activity, boundary renormalized, every tick before MSTd',
        backend='numpy' if args.offline_only else args.backend,
        device='cpu' if args.offline_only else args.device,offline_only=args.offline_only,max_frames=args.max_frames,
        source_audits=audits,seeds=sorted(seeds),
        scope='offline direction hypothesis' if args.offline_only else 'live MT readout supplied to MSTd each tick')
    if args.plan_only:
        print(json.dumps(plan,indent=2));return
    if args.include_kitti and importlib.util.find_spec('cv2') is None:
        raise RuntimeError('KITTI local reference needs OpenCV: python -m pip install opencv-python-headless')
    if not args.offline_only and args.backend=='torch':
        import torch
        torch.set_num_threads(1)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    mode = 'offline' if args.offline_only else ('cuda' if args.device.startswith('cuda') else 'cpu')
    seed_label = f's{next(iter(seeds)):04d}' if len(seeds)==1 else 'mixed_seeds'
    rid = stamp+f'__mt_readout_pool_r0_r2__{mode}__{seed_label}__r01'
    output = ROOT/('outputs/comparisons/localization' if args.offline_only else 'experiments/validation')/rid
    output.mkdir(parents=True,exist_ok=False)
    dump_json(output/'plan.json',plan)
    artifact = dict(schema='mstd-artifact-v1',id=rid,kind='comparison' if args.offline_only else 'validation',
        status='running',parent_run_ids=[load(source/'artifact.json')['id']]+[case['parent_run_id'] for case in cases if case.get('parent_run_id')],
        stimulus_ids=sorted({case['stimulus_id'] for case in cases}),
        input_paths=[case['source_recording'] for case in cases],
        input_hashes={name:info['v1_sha256'] for name,info in audits.items()},
        notes=plan['scope'],source_hashes={path:file_sha256(ROOT/path) for path in (
            'src/mstd/spiking_mt.py','src/mstd/readout_pooling.py','src/mstd/model.py',
            'src/mstd/monitors.py','tools/run_mt_readout_pooling_controls.py')})
    dump_json(output/'artifact.json',artifact)
    summary = {}
    try:
        for case in cases:
            baseline = Path(case['source_recording'])
            settings = load_model_config(baseline/'model_config.json')
            count = load(baseline/'model_report.json')['frames']
            count = min(count,args.max_frames) if args.max_frames else count
            truth,reference = references(case,count)
            candidate = output/case['name']/'readout_r2'
            checks = None
            baseline_recomputed = False
            if not args.offline_only:
                settings.update(backend=args.backend,device=args.device,output=str(candidate),max_frames=count,
                    mt_readout_radius=2,input=dict(kind='v1_recording',path=str(baseline/'monitors/v1')))
                settings['projection_config'] = str(ROOT/'configs/v1_projection.json')
                settings['layers']['v1'] = False
                settings['monitors'].update(v1=False,spikes=False,neural_state=False,heading_feedback=False,
                                           mt_normalization=True,every_n_frames=1)
                simulate(settings)
                if load(candidate/'model_report.json')['input']['input_sha256']!=audits[case['name']]['v1_sha256']:
                    raise AssertionError('V1 replay changed after source audit')
                checks = identity(baseline,candidate)
                if not all(checks.values()):
                    print('SOURCE_DIFFERS: recomputing paired radius-zero baseline',case['name'],flush=True)
                    new_baseline = output/case['name']/'baseline_r0'
                    settings.update(output=str(new_baseline),mt_readout_radius=0)
                    simulate(settings)
                    baseline = new_baseline
                    checks = identity(baseline,candidate)
                    baseline_recomputed = True
                    if not all(checks.values()):
                        raise AssertionError('radius changes neural activity despite disabled feedback')
                for path,label in [(candidate,'readout_r2')]+([(baseline,'baseline_r0')] if baseline_recomputed else []):
                    register_run(path,{**artifact,'id':rid+'__'+case['name']+'__'+label,'status':'completed',
                                      'parent_run_ids':[rid],'stimulus_ids':[case['stimulus_id']],
                                      'input_paths':[str(case['source_recording'])]})
            result = compare(baseline,candidate,case,truth,reference,count,args.offline_only)
            result.update(baseline_path=str(baseline),candidate_path=None if args.offline_only else str(candidate),
                          neural_identity=checks,baseline_recomputed=baseline_recomputed)
            summary[case['name']] = result
            dump_json(output/'summary.json',summary)
            print('COMPLETE',case['name'],flush=True)
        write_report(output,summary,args.offline_only)
        artifact['status'] = 'completed'
    except BaseException:
        artifact['status'] = 'failed'
        raise
    finally:
        register_run(output,artifact)
    print('OUTPUT',output,flush=True)


def write_report(output,summary,offline):
    text = ['# MT方向读出5×5配对比较','',
            '模式为保存活动的离线对照。候选MSTd航向待逐tick重放评价。' if offline else
            '模式为正常模型逐tick执行。候选MT方向读出进入MSTd时间竞争，记录实际发布结果。','',
            '| 条件 | 原局部MAE / ° | 候选局部MAE / ° | 原覆盖率 | 候选覆盖率 | 原静态误报 | 候选静态误报 |',
            '|---|---|---|---|---|---|---|']
    def fmt(value,percent=False):
        return '无定义' if value is None else (f'{value:.1%}' if percent else f'{value:.3f}')
    for case,result in summary.items():
        a,b = result['baseline_direction'],result['candidate_direction']
        text.append(f'| {case} | {fmt(a["direction_mae_deg"])} | {fmt(b["direction_mae_deg"])} | {fmt(a["direction_coverage"],True)} | {fmt(b["direction_coverage"],True)} | {fmt(a["static_false_motion_fraction"],True)} | {fmt(b["static_false_motion_fraction"],True)} |')
    text += ['','| 条件 | 原正式航向MAE / ° | 候选正式航向MAE / ° | 原接受率 | 候选接受率 |','|---|---|---|---|---|']
    for case,result in summary.items():
        a,b = result['baseline_heading'],result['candidate_heading']
        text.append(f'| {case} | {fmt(a["formal_mae_deg"])} | {fmt(b["formal_mae_deg"]) if b else "待逐tick重放"} | {fmt(a["accepted_fraction"],True)} | {fmt(b["accepted_fraction"],True) if b else "待逐tick重放"} |')
    text += ['', '纹理开发目标为局部MAE≤22.5°、覆盖率≥95%。静止无方向误差定义，分别报告局部误报和航向接受率。',
             '点云和KITTI同时看共同位置误差、候选全帧误差及正式接受率。KITTI局部方向参照为Farneback图像诊断。',
             'neural_identity核对实际MT兴奋/抑制放电率、原生迹线和整合前方向活动。源录制不一致时重新生成同环境radius-zero基线，再核对配对身份。','']
    (output/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    main()
