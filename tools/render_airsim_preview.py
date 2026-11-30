"""Export captured AirSim PNG frames as annotated MP4 previews, without AirSim.

Writes a new version under outputs/visualizations/airsim/<run_id>/ and registers
it. Original capture files are read-only. Requires NumPy/OpenCV; prefers ffmpeg
H.264 and falls back to OpenCV MPEG-4 if ffmpeg is unavailable.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def append_registry(row):
    path = ROOT/'experiments/registry.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f); fields = reader.fieldnames
        ids = {r['id'] for r in reader}
    if row['id'] not in ids:
        with path.open('a', encoding='utf-8', newline='') as f:
            csv.DictWriter(f, fieldnames=fields).writerow({k:row.get(k,'') for k in fields})


def encode(path, canvas_iter, count, fps, size, cv2):
    encoder = shutil.which('ffmpeg')
    if encoder:
        command = [encoder, '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo',
                   '-pix_fmt', 'bgr24', '-s', f'{size[0]}x{size[1]}', '-r', str(fps),
                   '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(path)]
        with path.with_suffix('.ffmpeg.log').open('x') as log:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
            try:
                for canvas in canvas_iter:
                    process.stdin.write(canvas.tobytes())
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError(f'Encoding failed: {path.with_suffix(".ffmpeg.log")}')
            finally:
                if process.poll() is None:
                    process.kill(); process.wait()
        codec = 'ffmpeg_libx264'
    else:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        if not writer.isOpened():
            raise RuntimeError('MP4 writer unavailable; install ffmpeg and retry in a new version')
        try:
            for canvas in canvas_iter:
                writer.write(canvas)
        finally:
            writer.release()
        codec = 'opencv_mp4v'
    capture = cv2.VideoCapture(str(path))
    decoded = 0; actual_size = None
    try:
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            actual_size = (frame.shape[1], frame.shape[0]); decoded += 1
    finally:
        capture.release()
    if decoded != count or actual_size != size or abs(actual_fps-fps) > .01:
        raise RuntimeError(f'MP4 verification failed: {decoded}/{count} frames, size={actual_size}, fps={actual_fps}')
    return dict(codec=codec, decoded_frames=decoded, fps=actual_fps, duration_s=decoded/fps,
                width=size[0], height=size[1], sha256=digest(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='AirSim capture run directory')
    parser.add_argument('--scale', type=int, default=8, help='nearest-neighbor integer enlargement')
    parser.add_argument('--slow-hold', type=int, default=10, help='output frames per source frame in slow preview')
    parser.add_argument('--repeats', type=int, default=3, help='slow preview passes')
    args = parser.parse_args(argv)
    if not (1 <= args.scale <= 16 and 1 <= args.slow_hold <= 100 and 1 <= args.repeats <= 20):
        parser.error('scale 1..16, slow-hold 1..100, repeats 1..20 required')
    try:
        import cv2
        import numpy as np
        run = args.run.resolve()
        run.relative_to((ROOT/'experiments/validation').resolve())
        if not load(run/'completion.json')['complete']:
            raise ValueError('Capture did not complete')
        plan = load(run/'plan.json'); parent = load(run/'artifact.json')
        rows = [json.loads(line) for line in (run/'frames.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        if not rows or [r['index'] for r in rows] != list(range(len(rows))):
            raise ValueError('Missing, duplicated or unordered source frame indices')
        ms = float(plan['parameters']['frame_ms'])
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError('Positive nominal sequence interval required')
        fps = 1000/ms
        checks = load(run/'checksums.json')
        hashes = {}
        for name in ['frames.jsonl', 'plan.json']+[r['scene_path'] for r in rows]:
            file = (run/name).resolve(); file.relative_to(run)
            hashes[name] = digest(file)
            if hashes[name] != checks.get(name):
                raise ValueError('Capture checksum missing or mismatched: '+name)
        height, width = int(plan['parameters']['height']), int(plan['parameters']['width'])
        for row in rows:
            image = cv2.imread(str(run/row['scene_path']))
            if image is None or image.shape != (height,width,3):
                raise ValueError('Invalid source PNG: '+row['scene_path'])
        for registry in ['input/registry.csv','experiments/registry.csv']:
            with (ROOT/registry).open(encoding='utf-8-sig',newline='') as f:
                list(csv.DictReader(f))
    except Exception as e:
        print(f'[ERROR] preflight: {e}',file=sys.stderr); return 2
    base = ROOT/'outputs/visualizations/airsim'/parent['id']
    version = 1
    while (base/f'capture_preview__v{version:02d}').exists():
        version += 1
    out = base/f'capture_preview__v{version:02d}'; out.mkdir(parents=True,exist_ok=False)
    artifact = dict(schema='mstd-artifact-v1',id=run.name+'__'+out.name,kind='visualization',status='running',
                    parent_run_ids=[parent['id']],stimulus_ids=[],input_paths=[run.relative_to(ROOT).as_posix()],
                    input_sha256=digest(run/'frames.jsonl'),notes='AirSim input-only MP4 previews; display timing is not acquisition timing.')
    dump(out/'artifact.json',artifact)
    header, footer = 112, 44
    vw, vh = width*args.scale, height*args.scale
    vw += vw % 2; total_h = vh+header+footer; total_h += total_h % 2
    size = (vw,total_h)
    def canvases(hold, repeats, map_writer):
        video_index = 0
        for repeat in range(repeats):
            for row in rows:
                image = cv2.imread(str(run/row['scene_path']))
                canvas = np.full((size[1],size[0],3),18,dtype='u1')
                canvas[header:header+vh,:width*args.scale] = cv2.resize(image,(width*args.scale,vh),interpolation=cv2.INTER_NEAREST)
                moving = row['phase']=='translation'
                angle = f"{plan['parameters']['heading_deg']:+g} deg" if moving else 'undefined (static)'
                lines = [f"AirSim capture | frame {row['index']:03d}/{len(rows)-1:03d} | pass {repeat+1}/{repeats}",
                         f"{row['phase'].upper()} | translation heading {angle}",
                         f"Fixed camera orientation | offset {row['offset_m']:.3f} m",
                         f"Preview {fps/hold:g} source frames/s | nominal sequence dt {ms:g} ms"]
                if 'rotation_command_deg_s' in row:
                    value=row['heading_deg']
                    label='undefined (no translation)' if value is None else f'{value:+.3f} deg (target)'
                    lines[1]=f"{row['phase'].upper()} | heading {label}"
                    lines[2]=f"Camera yaw rate {row['rotation_command_deg_s']:+g} deg/s | offset {row['offset_m']:.3f} m"
                for i,line in enumerate(lines):
                    cv2.putText(canvas,line,(8,22+25*i),cv2.FONT_HERSHEY_SIMPLEX,.46,(220,235,235),1,cv2.LINE_AA)
                cv2.putText(canvas,'Display timing only; not acquisition FPS. No interpolation.',
                            (8,header+vh+27),cv2.FONT_HERSHEY_SIMPLEX,.43,(100,210,255),1,cv2.LINE_AA)
                for _ in range(hold):
                    map_writer.writerow([video_index,repeat,row['index'],row['phase'],row['scene_timestamp_raw'],row.get('sequence_time_s')])
                    video_index += 1
                    yield canvas
    result = {}
    code = 0
    try:
        for name,hold,repeats in [('sequence_preview',1,1),('slow_preview',args.slow_hold,args.repeats)]:
            with (out/(name+'_frame_map.csv')).open('x',encoding='utf-8',newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['video_frame','pass_index','source_frame','phase','source_timestamp_raw','assigned_sequence_time_s'])
                result[name] = encode(out/(name+'.mp4'),canvases(hold,repeats,writer),len(rows)*hold*repeats,fps,size,cv2)
            print('[video]',out/(name+'.mp4'),result[name]['duration_s'],'seconds',flush=True)
        # Keep representative rendered frames for visual review, separate from source PNGs.
        video = cv2.VideoCapture(str(out/'slow_preview.mp4'))
        try:
            for label, index in [('static',0),('translation',(len(rows)-1)*args.slow_hold)]:
                video.set(cv2.CAP_PROP_POS_FRAMES,index); ok,image=video.read()
                if not ok or not cv2.imwrite(str(out/(label+'_preview.png')),image):
                    raise RuntimeError('Could not save decoded preview frame')
        finally:
            video.release()
        dump(out/'video_config.json',dict(complete=True,source_run=parent['id'],source_frame_count=len(rows),
             source_hashes=hashes,renderer_sha256=digest(Path(__file__)),scale=args.scale,
             resize='nearest neighbor; no spatial detail added',overlay='phase, translation heading, offset, playback timing',
             slow_hold=args.slow_hold,slow_repeats=args.repeats,videos=result,
             sequence_preview_timing='Assigned nominal cadence applied to all source samples, including static repeats; not wall-clock playback',
             slow_preview_timing='Repeated frames and repeated passes for visual inspection; no interpolated motion',
             no_neural_responses=True))
        artifact['status']='completed'
    except Exception as e:
        code=1;artifact['status']='failed';dump(out/'error.json',dict(message=str(e)))
        print(f'[ERROR] {e}; partial output retained: {out}',file=sys.stderr)
    finally:
        dump(out/'artifact.json',artifact)
        # Copied server runs may not yet be indexed locally; preserve their original artifact bytes.
        append_registry(dict(id=parent['id'],kind=parent['kind'],path=run.relative_to(ROOT).as_posix(),
                             status=parent['status'],notes='Existing AirSim capture; status from its artifact and completion; no model accuracy acceptance.'))
        append_registry(dict(id=artifact['id'],kind='visualization',path=out.relative_to(ROOT).as_posix(),
                             status=artifact['status'],parent_run_ids=parent['id'],notes=artifact['notes']))
    print('[output]',out)
    return code


if __name__=='__main__':
    sys.exit(main())
