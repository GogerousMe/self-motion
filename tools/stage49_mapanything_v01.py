"""RGB-only road090 baseline. Run from code/ with the existing stage49_v02 bundle."""
import argparse
import csv
import importlib.metadata
import io
import runpy
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np


def rates(poses):
    """Three OpenCV camera-to-world matrices, centered on the middle view."""
    a, mid, b = np.asarray(poses, dtype=np.float64)
    if not np.isfinite(poses).all():
        return np.nan, np.nan
    rotation = a[:3, :3].T @ b[:3, :3]
    delta = mid[:3, :3].T @ (b[:3, 3] - a[:3, 3])
    return delta[2] / .104, np.degrees(np.arctan2(rotation[0, 2], rotation[2, 2])) / .104


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('mode', choices=['check', 'smoke', 'full'])
    mode = cli.parse_args().mode
    base = Path('compare')
    app = base / 'stage49_v02/stage49_v01.zip'
    core = runpy.run_path(str(app))
    sha = core['sha']
    inputs = {}

    def track(path, expected=None):
        key = path.resolve().relative_to(Path.cwd()).as_posix()
        inputs[key] = sha(path)
        if expected and inputs[key] != expected:
            raise ValueError(key)

    track(app, '60e18dcad2279eafa2e8942a45928a8dfb5e4d72b2a44b240116b89a1563671f')
    track(Path(__file__))
    folder = Path('exports') / core['DATA']
    track(folder / 'capture.zip', core['HASH'])
    track(folder / 'results.zip', core['RESULT'])
    cases, rows = core['CASES'], core['ROWS']
    with zipfile.ZipFile(folder / 'results.zip') as results:
        truth = list(csv.DictReader(io.StringIO(results.read(core['RUN'] + '/continuous.csv').decode())))
    if [(cases.index(r['sequence']), int(r['center_index'])) for r in truth] != rows:
        raise ValueError('center order')
    targets = dict(zip(rows, truth))
    cache = base / 'cache'
    cache.mkdir(exist_ok=True)
    with zipfile.ZipFile(folder / 'capture.zip') as frames, tempfile.TemporaryDirectory(dir=cache) as tmp:
        def paths(i, j):
            for k in (j-2, j, j+2):
                yield f"{core['CAP']}/{cases[i]}/frames/f{k:06d}/scene.png"

        if mode == 'check':
            import cv2
            names = {name for pair in rows for name in paths(*pair)}
            for name in names:
                im = cv2.imdecode(np.frombuffer(frames.read(name), np.uint8), cv2.IMREAD_COLOR)
                if im is None or im.shape != (192, 640, 3):
                    raise ValueError(name)
            print('RGB OK', len(names), 'unique PNGs for', len(rows), 'centers', len(cases), 'sequences')
            return

        import torch
        from mapanything.models import MapAnything
        from mapanything.utils.image import load_images
        repo = base / 'sources/map-anything'
        revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        weights = base / 'weights/map-anything-apache'
        for name in ('config.json', 'model.safetensors'):
            track(weights / name)
        model = MapAnything.from_pretrained(str(weights)).cuda().eval()

        @torch.inference_mode()
        def predict(files):
            views = load_images(files)
            if len(views) != 3:
                raise ValueError('incomplete triplet')
            torch.cuda.synchronize()
            start = time.perf_counter()
            preds = model.infer(views, use_amp=True, amp_dtype='bf16', apply_mask=False)
            poses = np.stack([p['camera_poses'][0].detach().float().cpu().numpy() for p in preds])
            if poses.shape != (3, 4, 4):
                raise ValueError(poses.shape)
            v, w = rates(poses)
            return poses, v, w, (time.perf_counter()-start)*1000, list(views[0]['img'].shape)

        out = Path('exports') / (core['stamp']() + f'__stage49_mapanything_{mode}__v01')
        records, matrices = [], []
        with core['artifact'](out, 'export', [core['CAP'], core['RUN']], inputs, 'RGB only MapAnything Apache '+mode):
            for i, j in (core['SMOKE'] if mode == 'smoke' else rows):
                if not records or records[-1]['sequence'] != cases[i]:
                    queue = 0.
                files = []
                for index, name in enumerate(paths(i, j)):
                    path = Path(tmp) / f'{index}.png'
                    path.write_bytes(frames.read(name))
                    files.append(str(path))
                if not records:
                    predict(files)
                poses, v, w, cost, shape = predict(files)
                matrices.append(poses)
                valid = bool(np.isfinite([v, w]).all())
                queue = max(0., queue-26) + cost
                gt = targets[i, j]
                records.append(dict(sequence=cases[i], frame=j, center_ms=j*26, vz=v, omega=w,
                                    vz_gt=float(gt['vz_gt']), omega_gt=float(gt['omega_gt']),
                                    valid=valid, reason='ok' if valid else 'invalid_pose',
                                    compute_ms=cost, depth_ms=0., wait_ms=52, service_ms=cost,
                                    isolated_ms=52+cost, queue_ms=52+queue))
                if len(records) % 100 == 0:
                    print(cases[i], len(records), flush=True)
            np.save(out / 'poses_c2w.npy', matrices)
            core['dump'](out / 'config.json', dict(model='mapanything', depth=None, revision=revision,
                         checkpoint='facebook/map-anything-apache', dt_ms=26, offsets=[-2, 0, 2],
                         device=torch.cuda.get_device_name(), input_shape=shape, amp='bf16 requested',
                         versions={d.name: d.version for d in importlib.metadata.distributions()},
                         timing='warm infer and rates, excludes image loading and preprocessing'))
            with (out / 'continuous.csv').open('x', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            summary = core['summarize'](records)
            core['dump'](out / 'summary.json', summary)
            if not summary['all']['valid']:
                raise ValueError('no valid poses')
        print('VALID', summary['all']['valid'], '/', len(records))
        print('RETURN', out)


if __name__ == '__main__':
    main()
