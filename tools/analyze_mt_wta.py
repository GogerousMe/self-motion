"""Compare population and local WTA decoding of one unchanged MT recording."""
import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mstd.calibration import file_sha256, inspect_stimulus
from mstd.mt_wta import MTWTAConfig, local_wta_readouts, angular_difference_deg
from mstd.v1_recording import dump_json, iter_stimulus
from run_mt_spatial_controls import register_run

def describe(values):
    values = np.asarray(values)
    return dict(
        pixels=len(values),
        mean_direction_difference_deg=float(values.mean()) if len(values) else None,
        median_direction_difference_deg=float(np.median(values)) if len(values) else None,
        within_45deg_fraction=float((values <= 45).mean()) if len(values) else None,
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True, help='single child run with model_report.json')
    parser.add_argument('--stimulus', type=Path, required=True)
    parser.add_argument('--warmup-frames', type=int, default=20)
    parser.add_argument('--peak-fraction', type=float, default=0.25)
    parser.add_argument('--relative-margin', type=float, default=0.05)
    args = parser.parse_args()
    run = args.recording.resolve()
    stimulus = args.stimulus.resolve()
    report = json.loads((run / 'model_report.json').read_text(encoding='utf-8-sig'))
    meta = json.loads((run / 'monitors/mt_readout_activity/metadata.json').read_text(encoding='utf-8-sig'))
    info = inspect_stimulus(stimulus)
    n, d, h, w = meta['shape']
    if (
        not report['complete']
        or not meta['complete']
        or report['frames'] != n
        or d != 8
        or meta['dtype'] != 'float32-le'
        or meta['units'] != 'dimensionless'
        or meta['layout'] != 'TDYX'
        or meta['sample_indices'] != list(range(n))
        or not 0 <= args.warmup_frames < n
    ):
        raise ValueError('complete every-frame MT readout recording and evaluation frames required')
    if (info['width'], info['height']) != (w, h) or info['frames'] < n:
        raise ValueError('stimulus and MT geometry disagree')
    if file_sha256(stimulus) != report['input'].get('stimulus_sha256'):
        raise ValueError('stimulus hash disagrees with V1/MT provenance')
    frame_s = report['model']['frame_interval_s']
    if not np.allclose(meta['timestamps_s'], (np.arange(n) + 1) * frame_s, atol=1e-08, rtol=0):
        raise ValueError('frame-end MT timestamps required')
    source = run / 'monitors/mt_readout_activity' / meta['file']
    if source.stat().st_size != n * d * h * w * 4:
        raise ValueError('MT binary size mismatch')
    module_spec = importlib.util.spec_from_file_location('mt_image_reference', ROOT / 'examples/compare_mt_flow_regions.py')
    module = importlib.util.module_from_spec(module_spec)
    try:
        module_spec.loader.exec_module(module)
    except ModuleNotFoundError as error:
        raise RuntimeError('WTA diagnosis needs OpenCV and Pillow: pip install opencv-python-headless Pillow') from error
    cfg = MTWTAConfig(min_peak_fraction=args.peak_fraction, min_relative_margin=args.relative_margin)
    values = np.memmap(source, mode='r', dtype='<f4', shape=tuple(meta['shape']))
    errors = {name: [] for name in ('population', 'hard_wta', 'population_on_gated', 'gated_wta')}
    counts = dict(reference_pixels=0, population_pixels=0, hard_wta_pixels=0, gated_wta_pixels=0)
    rows = []
    previous = None
    preview = None
    preview_frame = args.warmup_frames + (n - args.warmup_frames) // 2
    try:
        for frame, pixels in iter_stimulus(stimulus, n):
            if pixels.ndim == 3:
                from PIL import Image
                pixels = np.asarray(Image.fromarray(pixels).convert('L'))
            readout = local_wta_readouts(values[frame], meta['directions_rad'], cfg)
            if previous is not None and frame >= args.warmup_frames:
                reference, keep, _ = module.reference(previous, pixels)
                common = keep & readout['winner_valid']
                gated = keep & readout['gated_valid']
                population_error = angular_difference_deg(readout['population_vectors'], reference)
                winner_error = angular_difference_deg(readout['winner_vectors'], reference)
                errors['population'].extend(population_error[common])
                errors['hard_wta'].extend(winner_error[common])
                errors['population_on_gated'].extend(population_error[gated])
                errors['gated_wta'].extend(winner_error[gated])
                counts['reference_pixels'] += int(keep.sum())
                counts['population_pixels'] += int((keep & readout['population_valid']).sum())
                counts['hard_wta_pixels'] += int(common.sum())
                counts['gated_wta_pixels'] += int(gated.sum())
                rows.append(dict(
                    frame=frame,
                    reference_pixels=int(keep.sum()),
                    common_pixels=int(common.sum()),
                    gated_pixels=int(gated.sum()),
                    population_mean_deg=float(population_error[common].mean()) if common.any() else None,
                    hard_wta_mean_deg=float(winner_error[common].mean()) if common.any() else None,
                ))
                if frame == preview_frame:
                    preview = (frame, pixels.copy(), readout, reference, keep)
            previous = pixels
    finally:
        values._mmap.close()
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    cid = f'{stamp}__mt_wta_readout_{w}x{h}_f{n:06d}__v01'
    output = ROOT / 'outputs/comparisons/mt_wta' / cid
    output.mkdir(parents=True, exist_ok=False)
    reference_count = counts['reference_pixels']
    metrics = dict(
        schema='mstd-offline-wta-diagnosis-v1',
        recording=str(run),
        thresholds=asdict(cfg),
        counts=counts,
        results={name: describe(items) for name, items in errors.items()},
        hard_wta_reference_coverage=counts['hard_wta_pixels'] / reference_count if reference_count else None,
        gated_wta_reference_coverage=counts['gated_wta_pixels'] / reference_count if reference_count else None,
        reference=dict(
            kind='adjacent-frame Farneback diagnostic',
            parameters=module.PARAMS,
            code_sha256=file_sha256(ROOT / 'examples/compare_mt_flow_regions.py'),
            alignment='same input-frame index, native causal MT filter latency retained',
            scope='within-recording readout comparison at native image resolution',
        ),
        semantics='offline rate-adapter readout; neural spikes and MSTd were recorded in the source run',
        source_sha256=file_sha256(source),
        stimulus_sha256=file_sha256(stimulus),
    )
    dump_json(output / 'metrics.json', metrics)
    dump_json(output / 'per_frame.json', rows)
    if preview is not None:
        draw_preview(output, preview)
    text = [
        '# MT局部WTA离线读出诊断', '',
        '从同一份MT帧末活动计算群体向量、局部硬WTA及置信门控WTA。方向竞争发生在每个位置内部的八个方向。并列最大值拒绝读出，证据门槛依据原活动计算。', '',
        '本次指标使用同一图像光流诊断参考及共同像素。神经元级WTA的回路收益与MSTd航向收益需由单独的闭环对照评价。', '',
        '| 读出 | 平均方向差 / ° | 像素数 |', '|---|---|---|',
    ]
    for name, value in metrics['results'].items():
        average = value['mean_direction_difference_deg']
        text.append(f"| {name} | {average:.4f} | {value['pixels']} |" if average is not None else f'| {name} | 无有效位置 | 0 |')
    text += [
        '',
        f"硬WTA参考覆盖率 {metrics['hard_wta_reference_coverage']}。门控WTA参考覆盖率 {metrics['gated_wta_reference_coverage']}。",
        'population与hard_wta使用同一批共同位置，population_on_gated与gated_wta使用同一批门控位置。',
        '峰值占比与相对间隔为固定诊断候选，当前使用0.25和0.05，实际设置保存在metrics.json。',
        'Farneback用于图像运动诊断。后续结合稠密流真值、可见性及时间边界检查方向准确性。', '',
    ]
    (output / 'REPORT.md').write_text('\n'.join(text), encoding='utf-8')
    parent = json.loads((run / 'artifact.json').read_text(encoding='utf-8-sig'))
    register_run(output, dict(
        schema='mstd-artifact-v1',
        id=cid,
        kind='comparison',
        status='completed',
        parent_run_ids=[parent['id']],
        stimulus_ids=parent.get('stimulus_ids', []),
        input_paths=[str(run), str(stimulus)],
        input_sha256=metrics['source_sha256'],
        source_hashes={
            path: file_sha256(ROOT / path)
            for path in ['src/mstd/mt_wta.py', 'tools/analyze_mt_wta.py']
        },
        notes='Paired offline local WTA decoding with image-flow diagnostic; neuronal intervention and heading effect require separate testing.',
    ))
    print(json.dumps(metrics['results'], indent=2))
    print('OUTPUT', output.relative_to(ROOT).as_posix())

def draw_preview(output, preview):
    from PIL import Image, ImageDraw, ImageFont
    frame, pixels, readout, reference, keep = preview
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 17)
    except OSError:
        font = ImageFont.load_default()
    canvas = Image.new('RGB', (1240, 590), '#eef1f5')
    draw = ImageDraw.Draw(canvas)
    draw.text((15, 7), f'Offline readout directions, frame {frame}. Fixed arrow length. Reference = adjacent-frame image flow.', font=font, fill='#172235')
    common = readout['winner_valid'] & keep
    panels = [
        ('Population vector', readout['population_vectors'], common, '#00c4c0'),
        ('Local hard WTA', readout['winner_vectors'], common, '#00c4c0'),
        ('Confidence-gated WTA', readout['winner_vectors'], readout['gated_valid'] & keep, '#00c4c0'),
        ('Farneback image reference', reference, common, '#efbb35'),
    ]
    h, w = pixels.shape
    scale = min(600 / w, 200 / h)
    size = (round(w * scale), round(h * scale))
    for panel, (label, vectors, valid, color) in enumerate(panels):
        x0 = panel % 2 * 620 + 10 + (600 - size[0]) // 2
        y0 = panel // 2 * 270 + 80
        draw.text((panel % 2 * 620 + 15, y0 - 30), label, font=font, fill='#172235')
        canvas.paste(Image.fromarray(pixels).convert('RGB').resize(size, Image.Resampling.NEAREST), (x0, y0))
        for y in range(max(1, h // 12), h, max(1, h // 6)):
            for x in range(max(1, w // 32), w, max(1, w // 16)):
                if not valid[y, x]:
                    continue
                v = vectors[y, x]
                length = float(np.linalg.norm(v))
                if length <= 1e-12:
                    continue
                dx, dy = v / length * 14
                cx = x0 + (x + 0.5) * scale
                cy = y0 + (y + 0.5) * scale
                draw.line((cx, cy, cx + dx, cy + dy), fill=color, width=2)
                for sign in (-1, 1):
                    draw.line((cx + dx, cy + dy, cx + 0.6 * dx - sign * 0.25 * dy, cy + 0.6 * dy + sign * 0.25 * dx), fill=color, width=2)
    canvas.save(output / 'readout_directions.png')
if __name__ == '__main__':
    main()
