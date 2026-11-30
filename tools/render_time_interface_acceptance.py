"""Render saved paired acceptance outputs; never rerun or modify inference."""
import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools')]
from analyze_airsim_baseline import array
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def label(im, value, xy, color=(230, 230, 230), size=.48):
    cv2.putText(im, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path)
    args = parser.parse_args()
    parent = args.evaluation.resolve()
    parent.relative_to(ROOT)
    assert load(parent / 'completion.json')['complete']
    plan = load(parent / 'plan.json')
    run = ROOT / plan['neural_run']
    neural = load(run / 'plan.json')
    bundle = ROOT / neural['bundle']
    assert file_sha256(bundle / 'manifest.json') == neural['manifest_sha256']
    results = load(parent / 'per_condition.json')
    decision = load(parent / 'acceptance.json')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = ROOT / 'outputs/comparisons/airsim' / (stamp + '__time_interface_paired_videos__v01')
    out.mkdir(parents=True, exist_ok=False)
    artifact = dict(schema='mstd-artifact-v1', id=out.name, kind='comparison', status='running',
                    parent_run_ids=[parent.name, run.name],
                    stimulus_ids=[c['stimulus_id'] for c in neural['cases']],
                    input_paths=[parent.relative_to(ROOT).as_posix(), run.relative_to(ROOT).as_posix()],
                    input_sha256=file_sha256(parent / 'per_condition.json'),
                    notes='Eleven full-length paired videos from frozen saved outputs; native MT arrows/heatmaps; no inference rerun or changed acceptance.')
    configs = []
    red, cyan, gold, olive = (70, 80, 235), (220, 195, 30), (20, 210, 240), (150, 170, 110)
    try:
        shutil.copy2(__file__, out / 'renderer_snapshot.py')
        for item in results:
            name = item['case']
            condition = next(c for c in neural['cases'] if c['name'] == name)
            assert file_sha256(bundle / condition['dat']) == condition['sha256']
            assert file_sha256(bundle / condition['truth']) == condition['truth_sha256']
            truth = [json.loads(s) for s in (bundle / condition['truth']).read_text().splitlines()]
            rows = {v: load(parent / (name + '__' + v + '.json')) for v in ['reference', 'candidate']}
            gt = np.array([np.nan if t['expected_heading_deg'] is None else t['expected_heading_deg'] for t in truth])
            assert all(len(r) == 100 and [x['frame'] for x in r] == list(range(100)) for r in rows.values())
            dat = np.memmap(bundle / condition['dat'], mode='r', dtype='u1', offset=25, shape=(100, 96, 320))
            vectors, rates = array(run / name, 'mt_vectors'), array(run / name, 'mt_normalization')
            path = out / (name + '__mt_foe_paired.mp4')
            # Raw BGR -> H.264, yuv420p, browser-compatible MP4. No intermediate movie.
            command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo',
                       '-pix_fmt', 'bgr24', '-s', '1280x720', '-r', str(1000 / 104), '-i', '-',
                       '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
                       '-movflags', '+faststart', str(path)]
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                for i in range(100):
                    center = max(0, i - 4)
                    im = np.full((720, 1280, 3), 16, dtype='u1')
                    label(im, f'{name} | input center {center}, output {i} | assigned t={i*.104:.3f}s', (10, 22), size=.52)
                    state = 'WARMUP (not scored)' if i < 20 else 'SCORED'
                    label(im, f'{state} | center=p-4; current=p | native input 320x96, display 2x', (10, 47))
                    scene = cv2.resize(cv2.cvtColor(dat[center], cv2.COLOR_GRAY2BGR), (640, 192))
                    im[70:262, :640] = scene
                    im[70:262, 640:] = scene
                    k = neural['intrinsics']
                    marks = [(gt[center], gold, 'GT center'), (gt[i], olive, 'GT current')]
                    for version, color in [('reference', red), ('candidate', cyan)]:
                        r = rows[version][i]
                        if r['bearing_valid']:
                            marks.append((r['alpha_x_deg'], color, version))
                    for idx, (angle, color, title) in enumerate(marks):
                        if angle is None or not np.isfinite(angle):
                            continue
                        x = int(round(2 * (k['cx_px'] + k['fx_px'] * np.tan(np.deg2rad(angle)))))
                        y = int(70 + 2 * k['cy_px'])
                        if 0 <= x < 640:
                            cv2.circle(im, (x, y), 5 + idx * 2, color, 1)
                            label(im, title, (max(5, min(x + 10, 530)), 88 + idx * 20), color, .4)
                    norm = np.linalg.norm(vectors[i], axis=0)
                    for y in range(8, 96, 16):
                        for x in range(8, 320, 16):
                            if norm[y, x] < .02:
                                continue
                            u = vectors[i, :, y, x] / norm[y, x]
                            a = (640 + 2*x, 70 + 2*y)
                            b = (int(a[0] + 11*u[0]), int(a[1] + 11*u[1]))
                            cv2.arrowedLine(im, a, b, (230, 220, 20), 1, cv2.LINE_AA, tipLength=.3)
                    label(im, 'Left: formal published translation bearing + GT. Right: ORIGINAL native MT, fixed arrow length.', (10, 282))
                    for j, title in enumerate(['R', 'UR', 'U', 'UL', 'L', 'DL', 'D', 'DR']):
                        heat = cv2.applyColorMap(np.clip(rates[i, j] / .4 * 255, 0, 255).astype('u1'), cv2.COLORMAP_TURBO)
                        im[310:358, j*160:(j+1)*160] = cv2.resize(heat, (160, 48))
                        label(im, title, (j*160+6, 303))
                    label(im, 'Native MT evidence: continuous dimensionless activity, fixed scale 0..0.4; not Hz or speed.', (10, 382))
                    x0, x1, y0, y1 = 65, 1240, 411, 590
                    xx = lambda n: int(x0 + n/99*(x1-x0))
                    yy = lambda a: int(np.clip(y1 - (a+20)/40*(y1-y0), y0, y1))
                    cv2.rectangle(im, (x0, y0), (x1, y1), (80, 80, 80), 1)
                    label(im, '+20', (7, y0+8), size=.4)
                    label(im, '-20', (7, y1), size=.4)
                    for version, color in [('reference', red), ('candidate', cyan)]:
                        series = [r['candidate_alpha_x_deg'] for r in rows[version]]
                        for j in range(1, i+1):
                            cv2.line(im, (xx(j-1), yy(series[j-1])), (xx(j), yy(series[j])), color, 1)
                    for series, color in [(gt, olive), (gt[np.maximum(0, np.arange(100)-4)], gold)]:
                        for j in range(1, i+1):
                            if np.isfinite(series[j-1:j+1]).all():
                                cv2.line(im, (xx(j-1), yy(series[j-1])), (xx(j), yy(series[j])), color, 1)
                    cv2.line(im, (xx(20), y0), (xx(20), y1), (100, 100, 100), 1)
                    cv2.line(im, (xx(i), y0), (xx(i), y1), (220, 220, 220), 1)
                    for idx, (version, color) in enumerate([('reference', red), ('candidate', cyan)]):
                        r = rows[version][i]
                        errors = f'err center/current={abs(r["candidate_alpha_x_deg"]-gt[center]):.2f}/{abs(r["candidate_alpha_x_deg"]-gt[i]):.2f} deg' if item['moving'] else 'translation heading undefined; no heading error'
                        label(im, f'{version}: {r["candidate_alpha_x_deg"]:+.2f} deg | valid={r["bearing_valid"]} | {errors}', (10, 613+23*idx), color)
                    status = 'PASS' if item['passed'] else 'FAIL: startup recovery 12 frames > limit 8 (origin 37, recovered 49)'
                    label(im, f'Frozen condition check: {status}', (10, 660), (120, 220, 120) if item['passed'] else red)
                    label(im, 'Gold=center GT; olive=current GT; red=reference; cyan=candidate. Chart includes rejected candidates.', (10, 684), size=.45)
                    label(im, f'Whole acceptance: {decision["passed"]}. Geometry-aided compensation; not neural-only yaw. No local flow GT.', (10, 707), size=.45)
                    encoder.stdin.write(im.tobytes())
                    if i == 48:
                        cv2.imwrite(str(out / (name + '__f000048.png')), im)
            finally:
                encoder.stdin.close()
                error = encoder.stderr.read().decode(errors='replace')
                code = encoder.wait()
                dat._mmap.close(); vectors._mmap.close(); rates._mmap.close()
            if code:
                raise RuntimeError(error)
            cap = cv2.VideoCapture(str(path)); count = 0
            fps = cap.get(cv2.CAP_PROP_FPS)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                assert frame.shape == (720, 1280, 3)
                count += 1
            cap.release()
            assert count == 100 and abs(fps - 1000/104) < .001
            configs.append(dict(path=path.name, frames=count, fps=fps, resolution=[1280, 720],
                                frame_range=[0, 99], warmup=[0, 19], center_delay_frames=4,
                                heat_scale=[0, .4], arrows='native uncompensated MT; normalized length; threshold .02',
                                truth='actual-pose center p-4 and current p; undefined for static/pure rotation',
                                codec='H264 yuv420p', sha256=file_sha256(path),
                                response_sha256={v: file_sha256(parent/(name+'__'+v+'.json')) for v in rows}))
            print('VERIFIED', name, count, 'frames', flush=True)
        (out/'video_config.json').write_text(json.dumps(configs, indent=2), encoding='utf-8')
        shutil.copy2(parent/'acceptance.json', out/'acceptance.json')
        shutil.copy2(parent/'per_condition.json', out/'per_condition.json')
        (out/'README.md').write_text('# 时间接口配对视频\n\n11条件，每段100帧、10.4秒；完整保留预热和失败片段。\n\n上方左图：中心帧及正式发布航向；右图：原生未补偿MT方向。中间：原生八方向活动，固定色标0–0.4。下方：原补偿、候选、中心与当前真值及逐帧误差。曲线包含被拒绝候选，静止/纯旋转不绘制航向真值。\n\n颜色：红=原补偿，青=候选，金=中心真值，橄榄色=当前真值。\n\n本轮总验收失败；mixed_smooth_hp003_left启动后恢复12帧，超过8帧门槛。生成视频未改模型或验收结果。\n\n' + '\n'.join(f'- [{c["path"]}]({c["path"]})' for c in configs), encoding='utf-8')
        artifact['status'] = 'completed'
        (out/'verification.json').write_text(json.dumps(dict(all_videos_decoded=True, total_frames=1100, files_sha256={p.name: file_sha256(p) for p in out.iterdir() if p.is_file()}), indent=2), encoding='utf-8')
    except BaseException as exc:
        artifact['status'] = 'failed'
        (out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__, message=str(exc))), encoding='utf-8')
        raise
    finally:
        register_run(out, artifact)
    print('OUTPUT', out, flush=True)


if __name__ == '__main__':
    main()
