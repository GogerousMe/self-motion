"""Audit received KITTI resolution controls and compare saved neural readouts."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def error_summary(errors):
    values = np.asarray(errors)
    if not len(values):
        return dict(count=0, mae_deg=None, p95_deg=None, max_deg=None)
    return dict(count=len(values), mae_deg=float(values.mean()),
                p95_deg=float(np.percentile(values, 95)), max_deg=float(values.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path[:0] = [str(root / 'src'), str(root / 'tools')]
    from mstd.calibration import file_sha256, inspect_stimulus
    from mstd.data import V1Spec
    from mstd.mstd import DynamicsConfig
    from mstd.mt_wta import local_wta_readouts, angular_difference_deg
    from mstd.readout import ReadoutConfig, heading_readout
    from mstd.tensor_pipeline import TensorMSTd
    from mstd.v1 import ArrayOps
    from mstd.v1_recording import dump_json, raw_info
    from mstd.validity import ValidityConfig, decide_validity
    from run_mt_spatial_controls import register_run, append_index
    import csv

    spec = importlib.util.spec_from_file_location('flow_reference', root / 'examples/compare_mt_flow_regions.py')
    reference_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference_module)

    parents = [
        ('00_320', '20261118_165528__heading_feedback_image_320x96_f000078__py_spike_cuda__s0043__r01'),
        ('04_320', '20261118_170733__heading_feedback_image_320x96_f000080__py_spike_cuda__s0043__r01'),
        ('04_160', '20261118_001404__heading_feedback_image_160x48_f000080__py_spike_cuda__s0043__r01'),
    ]
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    output = root / 'outputs/comparisons/kitti' / (stamp + '__kitti00_kitti04_resolution_responses__v01')
    output.mkdir(parents=True, exist_ok=False)
    artifact = dict(schema='mstd-artifact-v1', id=output.name, kind='comparison', status='running',
                    parent_run_ids=[parent for _, parent in parents], stimulus_ids=[],
                    input_paths=[f'experiments/validation/{parent}' for _, parent in parents],
                    notes='Saved-response audit, paired heading and local MT diagnostics, fixed-scale observed-rate MP4.')
    dump_json(output / 'artifact.json', artifact)
    runs = {}
    inventories = {}
    source_records = {}
    received_artifacts = []
    for label, parent in parents:
        parent_path = root / 'experiments/validation' / parent
        parent_artifact = load(parent_path / 'artifact.json')
        assert parent_artifact['status'] == 'completed'
        sid = parent_artifact['stimulus_ids'][0] if parent_artifact['stimulus_ids'] else (
            'kitti04_f000153_f000232__160x48__f000080__dt104ms__gray_resize__v01')
        folder = root / 'input/stimuli/natural/kitti' / sid
        stimulus = folder / (sid + '.dat')
        metadata = load(stimulus.with_suffix('.dat.json'))
        truth = lines(folder / metadata['truth_file'])
        header = inspect_stimulus(stimulus)
        digest = file_sha256(stimulus)
        assert digest == metadata['stimulus_sha256']
        assert all(header[key] == metadata[key] for key in ('width', 'height', 'frames', 'channels'))
        artifact['stimulus_ids'].append(sid)
        source_records[parent] = parent_artifact['source_hashes']
        received_artifacts.append((parent_path, parent_artifact))
        v1_path = parent_path / 'baseline/off/monitors/v1'
        if v1_path.exists():
            v1_meta = raw_info(v1_path)
            assert v1_meta['frames'] == header['frames']
            v1_hash = file_sha256(v1_path / 'rates.f32')
            assert v1_hash == parent_artifact['v1_recording_sha256']
            values = np.memmap(v1_path / 'rates.f32', mode='r', dtype='<f4',
                               shape=(header['frames'], 84, header['height'], header['width']))
            assert all(np.isfinite(frame).all() and (frame >= 0).all() for frame in values)
            values._mmap.close()
            inventories[label + '/v1'] = dict(bytes=(v1_path / 'rates.f32').stat().st_size,
                                             sha256=v1_hash, frames=header['frames'], finite=True)
        else:
            v1_hash = parent_artifact['v1_recording_sha256']
        summary = load(parent_path / 'summary.json')
        for branch in ('baseline', 'spatial_only'):
            key = label + '/' + branch
            path = parent_path / branch / 'off'
            report = load(path / 'model_report.json')
            config = load(path / 'model_config.json')
            native_artifact = load(path / 'artifact.json')
            states = lines(path / 'estimates.jsonl')
            count, height, width = header['frames'], header['height'], header['width']
            assert report['complete'] and report['frames'] == len(states) == len(truth) == count
            assert report['input']['stimulus_sha256'] == digest
            assert report['model']['intrinsics_px'] == metadata['intrinsics_px']
            assert config['frame_ms'] == metadata['frame_ms'] == 104
            assert not config['mt_competition']['enabled'] and not config['heading_feedback']['enabled']
            assert config['mt_spatial']['enabled'] == (branch == 'spatial_only')
            assert config['spiking']['seed'] == 43 and config['spiking']['substeps'] == 32
            if branch == 'spatial_only':
                assert report['input']['input_sha256'] == v1_hash
            arrays = {}
            for meta_path in (path / 'monitors').glob('*/metadata.json'):
                if meta_path.parent.name == 'v1':
                    continue
                monitor = load(meta_path)
                source = meta_path.parent / monitor['file']
                assert monitor['complete'] and monitor['dtype'] == 'float32-le'
                expected = int(np.prod(monitor['shape'])) * 4
                assert source.stat().st_size == expected
                assert monitor['sample_indices'] == list(range(count))
                np.testing.assert_allclose(monitor['timestamps_s'], (np.arange(count) + 1) * .104,
                                           atol=1e-8, rtol=0)
                array = np.memmap(source, mode='r', dtype='<f4', shape=tuple(monitor['shape']))
                assert all(np.isfinite(frame).all() and (frame >= 0).all() for frame in array)
                arrays[meta_path.parent.name] = (monitor, array)
                inventories[key + '/' + meta_path.parent.name] = dict(bytes=expected, shape=monitor['shape'],
                                                                     units=monitor['units'], finite=True)
            mt_meta, mt = arrays['mt_readout_activity']
            rate_meta, rates = arrays['mt_exc_rates']
            assert mt_meta['shape'] == [count, 8, height, width]
            assert mt_meta['units'] == 'dimensionless' and rate_meta['units'] == 'Hz'
            spec = V1Spec(width, height, tuple(mt_meta['directions_rad']), **metadata['intrinsics_px'])
            templates = TensorMSTd(ArrayOps(), spec, report['model']['mstd_template_centers_px']).templates
            units = np.stack((np.cos(spec.directions_rad), np.sin(spec.directions_rad)), axis=1)
            gate = ValidityConfig(**config['mstd_validity'])
            dynamics = DynamicsConfig(**config['mstd_dynamics'])
            readout = ReadoutConfig(**config['mstd_readout'])
            candidates, per_frame = [], []
            maximum_score_residual = 0.0
            for index, state in enumerate(states):
                assert state['frame'] == truth[index]['frame'] == index
                assert abs(state['input_timestamp_s'] - index * .104) < 1e-8
                assert abs(state['estimate_timestamp_s'] - (index + 1) * .104) < 1e-8
                vectors = np.einsum('dyx,dc->cyx', mt[index], units)
                magnitude = np.linalg.norm(vectors, axis=0)
                norm = max(float(magnitude.sum()), 1e-12)
                scores = np.maximum((templates * vectors).sum(axis=(1, 2, 3)) / norm, 0)
                maximum_score_residual = max(maximum_score_residual,
                                              float(np.max(np.abs(scores - state['template_scores']))))
                uniform = float(np.linalg.norm(vectors.sum(axis=(1, 2))) / norm)
                active_fraction = float((magnitude >= gate.local_evidence_threshold).mean())
                valid, detail = decide_validity(gate, dynamics, state['mt_evidence'], state['margin'],
                                                state['template_scores'], state['winner_index'],
                                                uniform, active_fraction)
                assert valid == state['valid'] == state['bearing_valid']
                decoded = heading_readout(state['activity'], report['model']['mstd_template_centers_px'],
                                          spec, state['winner_index'], True, readout)
                candidate = decoded['alpha_x_deg']
                candidates.append(candidate)
                if valid:
                    assert abs(candidate - state['alpha_x_deg']) < 1e-8
                else:
                    assert state['alpha_x_deg'] is None
                per_frame.append(dict(frame=index, source_frame=truth[index]['source_frame'],
                                      truth_deg=truth[index]['expected_heading_deg'], valid=valid,
                                      official_deg=state['alpha_x_deg'], candidate_deg=candidate,
                                      geometry_excess=detail['geometry_excess'],
                                      template_score=detail['winner_template_score'],
                                      rejected_by=detail['rejected_by']))
            assert maximum_score_residual < 3e-6
            for name, state_key in (('mstd_activity', 'activity'), ('mstd_scores', 'template_scores')):
                np.testing.assert_allclose(arrays[name][1], [state[state_key] for state in states], atol=1e-7, rtol=0)
            expected_summary = next(row for row in summary if row['mt_branch'] == branch and row['variant'] == 'off')
            for name, filename in (('mt_activity_sha256', 'monitors/mt_readout_activity/values.f32'),
                                   ('estimates_sha256', 'estimates.jsonl')):
                assert file_sha256(path / filename) == expected_summary[name]
            gt = np.array([row['expected_heading_deg'] for row in truth])
            candidates = np.array(candidates)
            valid = np.array([state['bearing_valid'] for state in states])
            errors = abs((candidates - gt + 180) % 360 - 180)
            stable = np.arange(count) >= 20
            accepted = stable & valid
            stats = dict(evaluation_frames=int(stable.sum()), valid_frames=int(accepted.sum()),
                         valid_fraction=float(valid[stable].mean()), official=error_summary(errors[accepted]),
                         all_candidate=error_summary(errors[stable]), zero_mae_deg=float(abs(gt[stable]).mean()),
                         zero_on_accepted_mae_deg=float(abs(gt[accepted]).mean()),
                         valid_and_error_le_5_fraction=float((valid[stable] & (errors[stable] <= 5)).mean()),
                         truth_range_deg=[float(gt[stable].min()), float(gt[stable].max())],
                         rejection_reasons=dict(Counter(reason for state in states[20:]
                                                       for reason in state['validity']['rejected_by'])),
                         mean_mt_exc_hz=float(rates[20:].mean()),
                         mean_rates_by_direction_hz=rates[20:].mean(axis=(0, 2, 3)).tolist(),
                         mean_geometry_excess=float(np.mean([state['validity']['geometry_excess'] for state in states[20:]])),
                         mean_selected_template_score=float(np.mean([state['validity']['winner_template_score'] for state in states[20:]])),
                         wall_seconds=report['wall_seconds'], wall_fps=report['wall_fps'],
                         score_max_residual=maximum_score_residual)
            sensitivity = {}
            for truth_key in ('heading_short_window_deg', 'heading_forward_interval_deg'):
                if not all(truth_key in row for row in truth):
                    sensitivity[truth_key] = dict(available=False)
                    continue
                alternative = np.array([row[truth_key] for row in truth])
                sensitivity[truth_key] = dict(official=error_summary(abs(candidates[accepted] - alternative[accepted])),
                                              zero_mae_deg=float(abs(alternative[stable]).mean()))
            stats['truth_window_sensitivity'] = sensitivity
            runs[key] = dict(path=path, report=report, config=config, metadata=metadata,
                             truth=truth, stimulus=stimulus, arrays=arrays, rows=per_frame,
                             gt=gt, candidate=candidates, valid=valid, error=errors, metrics=stats)
            received_artifacts.append((path, native_artifact))
            dump_json(output / (key.replace('/', '_') + '_per_frame.json'), per_frame)
            print('AUDITED', key, stats['official'], 'coverage', stats['valid_fraction'], flush=True)

    def paired_heading(first, second):
        a, b = runs[first], runs[second]
        assert [row['source_frame'] for row in a['truth']] == [row['source_frame'] for row in b['truth']]
        np.testing.assert_allclose(a['gt'], b['gt'], atol=0, rtol=0)
        common = a['valid'] & b['valid'] & (np.arange(len(a['gt'])) >= 20)
        return dict(common_frames=int(common.sum()), first=error_summary(a['error'][common]),
                    second=error_summary(b['error'][common]))

    paired = {
        '00_spatial': paired_heading('00_320/baseline', '00_320/spatial_only'),
        '04_spatial': paired_heading('04_320/baseline', '04_320/spatial_only'),
        '04_resolution_baseline': paired_heading('04_160/baseline', '04_320/baseline'),
        '04_resolution_spatial': paired_heading('04_160/spatial_only', '04_320/spatial_only'),
    }
    fixed_config_keys = ('frame_ms', 'projection', 'mt_radius', 'mstd_template_count',
                         'mt_backend', 'mstd_validity', 'mstd_readout', 'mstd_dynamics',
                         'spiking', 'mt_competition', 'heading_feedback')
    reference_config = runs['04_160/baseline']['config']
    for run in runs.values():
        for config_key in fixed_config_keys:
            assert run['config'][config_key] == reference_config[config_key], config_key
    flow_comparisons = {}
    flow_rows = {}
    for label in ('00', '04'):
        reference_run = runs[label + '_320/baseline']
        pixels = np.memmap(reference_run['stimulus'], mode='r', dtype='u1', offset=25,
                           shape=(len(reference_run['gt']), 96, 320))
        comparisons = [('spatial', label + '_320/baseline', label + '_320/spatial_only', False)]
        if label == '04':
            comparisons += [('resolution_baseline', '04_160/baseline', '04_320/baseline', True),
                            ('resolution_spatial', '04_160/spatial_only', '04_320/spatial_only', True)]
        errors = {name: [[], []] for name, *_ in comparisons}
        rows = {name: [] for name, *_ in comparisons}
        reference_counts = Counter()
        for frame in range(20, len(pixels)):
            reference, keep, _ = reference_module.reference(pixels[frame - 1], pixels[frame])
            for name, first, second, downsample in comparisons:
                target_shape = (160, 48) if downsample else (320, 96)
                target_reference = cv2.resize(reference, target_shape, interpolation=cv2.INTER_AREA) if downsample else reference
                target_keep = cv2.resize(keep.astype(np.float32), target_shape, interpolation=cv2.INTER_AREA) > .999 if downsample else keep
                decoded = []
                for key in (first, second):
                    monitor, values = runs[key]['arrays']['mt_readout_activity']
                    activity = values[frame]
                    if downsample and activity.shape[2] == 320:
                        activity = activity.reshape(8, 48, 2, 160, 2).mean(axis=(2, 4))
                    decoded.append(local_wta_readouts(activity, monitor['directions_rad']))
                common = target_keep & decoded[0]['population_valid'] & decoded[1]['population_valid']
                a = angular_difference_deg(decoded[0]['population_vectors'], target_reference)[common]
                b = angular_difference_deg(decoded[1]['population_vectors'], target_reference)[common]
                errors[name][0].extend(a)
                errors[name][1].extend(b)
                reference_counts[name] += int(target_keep.sum())
                rows[name].append(dict(frame=frame, common_pixels=int(common.sum()),
                                       first_mean_deg=float(a.mean()) if len(a) else None,
                                       second_mean_deg=float(b.mean()) if len(b) else None))
        for name, first, second, downsample in comparisons:
            key = label + '_' + name
            flow_comparisons[key] = dict(first_run=first, second_run=second,
                first=error_summary(errors[name][0]), second=error_summary(errors[name][1]),
                reference_pixels=reference_counts[name],
                common_reference_coverage=len(errors[name][0]) / max(reference_counts[name], 1),
                comparison_grid=[160, 48] if downsample else [320, 96])
            flow_rows[key] = rows[name]
        pixels._mmap.close()

    wta = {}
    for path in sorted((root / 'outputs/comparisons/mt_wta').glob('*/metrics.json')):
        item = load(path)
        for key, run in runs.items():
            if Path(item['recording']).resolve() == run['path']:
                wta[key] = dict(path=path.parent.relative_to(root).as_posix(), **item)
    metrics = dict(runs={key: run['metrics'] for key, run in runs.items()}, paired_heading=paired,
                   paired_image_flow=flow_comparisons, wta=wta,
                   native_inventory=inventories, saved_source_hashes=source_records,
                   source_hashes_equal=len({json.dumps(value, sort_keys=True) for value in source_records.values()}) == 1,
                   fixed_config_keys_verified=list(fixed_config_keys),
                   semantics=dict(warmup_frames=20, frame_ms=104,
                       heading_truth='expected_heading_deg, centered +/-5 native frames',
                       candidates='original readout reconstructed from saved activities including rejected frames',
                       flow_reference='frozen Farneback on the same 320x96 image pair for both compared MT fields',
                       cross_resolution='320 activity averaged over 2x2 blocks, directions evaluated on 160x48 grid',
                       reference_mask='all four 320 reference pixels pass for each 160 grid cell',
                       latency='native causal latency retained; same input-frame indices',
                       pixel_statistics='correlated frame/pixel diagnostic samples',
                       kitti00_160='matched 160x48 response absent locally'))
    dump_json(output / 'metrics.json', metrics)
    dump_json(output / 'flow_per_frame.json', flow_rows)
    render_plots(output, runs, flow_rows)
    videos = {}
    for label in ('00', '04'):
        videos[label] = render_video(output, label, runs)
    dump_json(output / 'video_config.json', videos)
    write_report(output, metrics, videos)
    artifact.update(status='completed', analysis_script_sha256=file_sha256(Path(__file__)),
                    metrics_sha256=file_sha256(output / 'metrics.json'),
                    analysis_source_hashes={name: file_sha256(root / name) for name in (
                        'examples/compare_mt_flow_regions.py', 'tools/render_heading_feedback.py',
                        'src/mstd/mt_wta.py', 'src/mstd/readout.py', 'src/mstd/validity.py',
                        'src/mstd/tensor_pipeline.py')},
                    input_hashes={key: file_sha256(run['path'] / 'estimates.jsonl')
                                  for key, run in runs.items()})
    register_run(output, artifact)
    with (root / 'experiments/registry.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        known = {row['id'] for row in reader}
    for path, item in received_artifacts:
        if item['id'] in known:
            continue
        append_index(root / 'experiments/registry.csv', dict(
            id=item['id'], kind=item['kind'], path=path.relative_to(root).as_posix(), status=item['status'],
            parent_run_ids=';'.join(item['parent_run_ids']), stimulus_ids=';'.join(item.get('stimulus_ids', [])),
            notes=item['notes']), fields)
        known.add(item['id'])
    for run in runs.values():
        for _, values in run['arrays'].values():
            values._mmap.close()
    print('OUTPUT', output, flush=True)


def render_plots(output, runs, flow_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'04_160/baseline': '#3c79b3', '04_160/spatial_only': '#75a5c9',
              '04_320/baseline': '#cf4252', '04_320/spatial_only': '#298d76',
              '00_320/baseline': '#cf4252', '00_320/spatial_only': '#298d76'}
    for label in ('00', '04'):
        selected = [key for key in runs if key.startswith(label)]
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
        for key in selected:
            run = runs[key]
            x = np.arange(20, len(run['gt']))
            formal = np.where(run['valid'], run['candidate'], np.nan)
            tag = key.split('_', 1)[1].replace('/', ' ')
            tag += f" ({run['metrics']['valid_frames']}/{len(x)} valid)"
            style = '--' if '_160/' in key else '-'
            axes[0].plot(x, formal[20:], style, color=colors[key], label=tag, marker='.', markersize=3)
            axes[1].plot(x, run['candidate'][20:], style, color=colors[key], label=tag)
            axes[2].plot(x, [row['template_score'] for row in run['rows'][20:]], style, color=colors[key], label=tag)
        gt = runs[selected[0]]['gt']
        axes[0].plot(x, gt[20:], color='#b58b00', linewidth=2.5, label='GT camera translation heading')
        axes[1].plot(x, gt[20:], color='#b58b00', linewidth=2.5, label='GT camera translation heading')
        axes[2].axhline(.2, color='black', linestyle=':', label='template-score acceptance threshold')
        axes[0].set_title(f'KITTI{label} official heading, gaps mark rejected frames')
        axes[1].set_title('All-frame candidates reconstructed from saved activities')
        axes[2].set_title('Geometric support of current competition winner')
        axes[0].set_ylabel('Horizontal heading (deg)')
        axes[1].set_ylabel('Candidate heading (deg)')
        axes[2].set_ylabel('Template score')
        axes[2].set_xlabel('Input frame index, warmup frames 0-19 excluded')
        for ax in axes:
            ax.grid(alpha=.2)
            ax.legend(fontsize=8, ncol=2)
        fig.savefig(output / f'heading_kitti{label}.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for row, label in enumerate(('00', '04')):
        for key, run in runs.items():
            if not key.startswith(label):
                continue
            degrees = np.degrees(run['arrays']['mt_exc_rates'][0]['directions_rad']) % 360
            order = np.argsort(degrees)
            axes[row, 0].plot(degrees[order], np.array(run['metrics']['mean_rates_by_direction_hz'])[order],
                               marker='o', color=colors[key], label=key.split('_', 1)[1])
        axes[row, 0].set_title(f'KITTI{label} direction-channel mean observed rates')
        axes[row, 0].set_xlabel('Image angle, x-right/y-down (deg)')
        axes[row, 0].set_ylabel('Hz')
        data = flow_rows[label + '_spatial']
        axes[row, 1].plot([item['frame'] for item in data], [item['first_mean_deg'] for item in data], label='baseline', color='#cf4252')
        axes[row, 1].plot([item['frame'] for item in data], [item['second_mean_deg'] for item in data], label='spatial only', color='#298d76')
        axes[row, 1].set_title(f'KITTI{label} paired MT/image-reference direction difference')
        axes[row, 1].set_xlabel('Input frame index')
        axes[row, 1].set_ylabel('Mean angle difference (deg)')
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(output / 'mt_directions_comparison.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    data = flow_rows['04_resolution_baseline']
    for name, label, color in (('first_mean_deg', '160x48 baseline', '#3c79b3'),
                               ('second_mean_deg', '320x96 baseline, spatially averaged to comparison grid', '#cf4252')):
        ax.plot([item['frame'] for item in data], [item[name] for item in data], label=label, color=color)
    ax.set(xlabel='Input frame index', ylabel='Mean angle difference (deg)',
           title='KITTI04 common-grid MT comparison against one fixed 320x96 image reference')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(output / 'mt_kitti04_resolution.png', dpi=160)
    plt.close(fig)


def render_video(output, label, runs, maximum_hz=450):
    from render_heading_feedback import font, heatmap
    ffmpeg = shutil.which('ffmpeg')
    ffprobe = shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:
        raise RuntimeError('ffmpeg and ffprobe required')
    source = runs[label + '_320/baseline']
    count = len(source['gt'])
    pixels = np.memmap(source['stimulus'], mode='r', dtype='u1', offset=25, shape=(count, 96, 320))
    branches = [runs[label + '_320/' + branch] for branch in ('baseline', 'spatial_only')]
    label_font = font(19)
    small = font(16)
    movie = output / f'kitti{label}_mt_eight_directions.mp4'
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', '1600x660', '-framerate', str(1 / .104), '-i', 'pipe:0', '-an',
               '-c:v', 'libx264', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(movie)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    labels = {0: 'Right', 45: 'Down-right', 90: 'Down', 135: 'Down-left',
              180: 'Left', 225: 'Up-left', 270: 'Up', 315: 'Up-right'}
    clipping = {}
    for branch, run in zip(('baseline', 'spatial_only'), branches):
        rates = run['arrays']['mt_exc_rates'][1]
        clipping[branch] = float((rates[20:] > maximum_hz).mean())
    try:
        for frame in range(count):
            canvas = Image.new('RGB', (1600, 660), '#eef1f5')
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 10), f'KITTI{label}, frame {frame}, input {frame*.104:.3f}s, estimate available {(frame+1)*.104:.3f}s, warmup={frame<20}', font=label_font, fill='#172235')
            image = Image.fromarray(pixels[frame]).convert('RGB').resize((640, 192), Image.Resampling.NEAREST)
            canvas.paste(image, (20, 74))
            draw.text((20, 44), 'Input and GT/MSTd horizontal FOE markers', font=small, fill='#172235')
            intrinsics = source['report']['model']['intrinsics_px']
            for angle, color, name in ((source['gt'][frame], '#d6a500', 'GT'),
                                       (branches[0]['rows'][frame]['official_deg'], '#cf4252', 'baseline'),
                                       (branches[1]['rows'][frame]['official_deg'], '#298d76', 'spatial')):
                if angle is None:
                    continue
                x = 20 + (intrinsics['cx_px'] + intrinsics['fx_px'] * np.tan(np.radians(angle)) + .5) * 2
                y = 74 + (intrinsics['cy_px'] + .5) * 2
                draw.line((x, y - 18, x, y + 18), fill=color, width=3)
            draw.text((720, 75), f'GT horizontal heading {source["gt"][frame]:+.3f} deg', font=label_font, fill='#9a7600')
            for index, run in enumerate(branches):
                value = run['rows'][frame]['official_deg']
                text = f'{value:+.3f} deg' if value is not None else 'rejected'
                draw.text((720, 115 + index * 34), ('baseline' if index == 0 else 'spatial only') + ' MSTd ' + text,
                          font=label_font, fill='#cf4252' if index == 0 else '#298d76')
            draw.text((720, 195), 'FOE markers show horizontal bearing at the principal row.', font=small, fill='#172235')
            draw.text((720, 222), 'Heatmaps contain observed MT spike counts / 104 ms.', font=small, fill='#172235')
            for index, run in enumerate(branches):
                y0 = 300 + index * 155
                draw.text((20, y0), ('Baseline MT' if index == 0 else 'Spatial-only MT') + f'     shared color scale 0-{maximum_hz:g} Hz', font=label_font, fill='#172235')
                metadata, rates = run['arrays']['mt_exc_rates']
                for direction, angle in enumerate(metadata['directions_rad']):
                    degrees = int(round(np.degrees(angle))) % 360
                    x0 = 20 + direction * 197
                    draw.text((x0, y0 + 29), labels[degrees] + f' {degrees} deg', font=small, fill='#172235')
                    tile = heatmap(rates[frame, direction], maximum_hz)
                    canvas.paste(tile.resize((185, 56), Image.Resampling.NEAREST), (x0, y0 + 58))
            draw.text((20, 620), f'Direction order follows native metadata. x right, y down. Values above {maximum_hz:g} Hz saturate. All source frames retained.', font=small, fill='#172235')
            if frame == 40:
                canvas.save(output / f'kitti{label}_mt_eight_directions.png')
            process.stdin.write(canvas.tobytes())
    finally:
        process.stdin.close()
        code = process.wait()
        pixels._mmap.close()
    if code:
        raise RuntimeError('ffmpeg failed')
    video = json.loads(subprocess.check_output([ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,nb_frames,avg_frame_rate,duration,width,height', '-of', 'json', str(movie)], text=True))['streams'][0]
    assert video['codec_name'] == 'h264' and int(video['nb_frames']) == count
    return dict(video=video, color_range_hz=[0, maximum_hz], clipped_fraction=clipping,
                direction_order_deg=(np.degrees(branches[0]['arrays']['mt_exc_rates'][0]['directions_rad']) % 360).tolist(),
                source_frames=list(range(count)), timing='all source frames, 104ms/frame',
                foe_display='horizontal heading markers at principal row',
                units='observed spikes/frame duration in Hz')


def write_report(output, metrics, videos):
    text = ['# KITTI00与KITTI04的320×96响应分析', '',
        '剔除前20帧预热，按原输入帧号评价。正式航向只统计bearing_valid为真的alpha_x_deg。拒绝帧的候选值从保存的MSTd活动按原配置复算，另列全帧候选误差。', '',
        '## 航向结果', '',
        '| 片段与分支 | 有效帧 | 正式MAE / ° | P95 / ° | 全帧候选MAE / ° | 恒0°MAE / ° |',
        '|---|---|---|---|---|---|']
    for key, value in metrics['runs'].items():
        text.append(f'| {key} | {value["valid_frames"]}/{value["evaluation_frames"]} | {value["official"]["mae_deg"]:.4f} | {value["official"]["p95_deg"]:.4f} | {value["all_candidate"]["mae_deg"]:.4f} | {value["zero_mae_deg"]:.4f} |')
    text += ['', '## 共同有效帧上的航向比较', '',
             '| 比较 | 共同帧数 | 第一分支MAE / ° | 第二分支MAE / ° |', '|---|---|---|---|']
    for key, value in metrics['paired_heading'].items():
        text.append(f'| {key} | {value["common_frames"]} | {value["first"]["mae_deg"]:.4f} | {value["second"]["mae_deg"]:.4f} |')
    text += ['', '## MT方向诊断', '',
             '使用冻结Farneback参数及可见性/纹理/前后向一致性掩码。每项比较固定同一参考及共同位置。跨分辨率时，320的八通道活动先做2×2面积平均，再在160网格上计算向量。图像参考具有自身估计误差，MT因果滤波延迟保留。', '',
             '| 比较 | 第一分支平均方向差 / ° | 第二分支平均方向差 / ° | 共同像素样本 |', '|---|---|---|---|']
    for key, value in metrics['paired_image_flow'].items():
        text.append(f'| {key} | {value["first"]["mae_deg"]:.4f} | {value["second"]["mae_deg"]:.4f} | {value["first"]["count"]} |')
    text += ['', '第一分支与第二分支路径以及参考覆盖率见metrics.json。跨分辨率项依次为160与320，空间项依次为baseline与spatial_only。像素样本存在空间及时间相关性。', '',
             '## 离线WTA', '', '| 片段与分支 | 群体方向差 / ° | 硬WTA方向差 / ° |', '|---|---|---|']
    for key, value in metrics['wta'].items():
        text.append(f'| {key} | {value["results"]["population"]["mean_direction_difference_deg"]:.4f} | {value["results"]["hard_wta"]["mean_direction_difference_deg"]:.4f} |')
    text += ['', 'WTA表中每行的两种读出使用该行相同位置，参考在各自原生分辨率计算。神经元级竞争干预及MSTd闭环收益需另外运行验证。', '',
             '## 证据与范围', '',
             '- 两个新父运行共四个子运行，包含完整V1原生响应、MT监视器、MSTd活动和估计。逐数组检查字节数、有限非负值、帧数和时间戳，重算模板分数、正式读出及几何门控。细节在metrics.json。',
             '- 三个父运行保存的关键源码哈希一致。同一320片段的V1重放哈希一致，反馈及方向竞争关闭，比较空间整合和分辨率。',
             '- 本机现有匹配的160×48响应覆盖KITTI04。KITTI00的160×48同源响应尚未收到。',
             '- 两段真值都接近0°，恒0°基线分别约0.243°和0.140°。当前模型正式误差约2.1–2.2°。这轮继续暴露局部运动编码和几何支持的不足。',
             '- KITTI04提高分辨率后全帧候选误差有所下降，有效率明显下降。静态空间整合的影响很小。需要将覆盖率与误差一起报告。',
             '- 依已有近零航向工程候选目标，正式MAE≤1°且有效率≥90%，本轮两段尚未达到。片段数量、独立留出与多种种子覆盖继续作为后续验收内容。', '',
             '## 下一步', '',
             '优先做有已知运动方向的图像尺度与速度覆盖对照，采用160×48与320×96同视野、同物理运动的刺激，同时记录像素位移。固定当前配置先测方向与速度响应，再检查对应空间核/时间核尺度。用静态纹理、八方向多速度及无黑场方向切换检查可靠性。', '',
             '保持原配置作为配对参照，候选参数经受控图像验证后再复跑这两段及非零航向刺激，检查局部方向改善是否传递到MSTd。现有硬WTA离线结果提示获胜通道可靠性仍需改善。', '',
             '## 可视化', '',
             '- heading_kitti00.png和heading_kitti04.png显示正式航向、全帧候选及模板支持。正式曲线留空处为拒绝输出。',
             '- mt_directions_comparison.png显示八方向平均放电率与空间整合配对方向曲线。',
             '- mt_kitti04_resolution.png显示共同网格上的跨分辨率方向差。',
             '- kitti00_mt_eight_directions.mp4和kitti04_mt_eight_directions.mp4包含输入、水平FOE标记及两分支八方向实际放电率。实际固定色标及饱和比例保存在video_config.json。', '']
    (output / 'REPORT.md').write_text('\n'.join(text), encoding='utf-8')


if __name__ == '__main__':
    main()
