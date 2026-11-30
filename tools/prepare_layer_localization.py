"""Prepare paired controlled motion inputs for the three-round localization protocol."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from mstd.calibration import file_sha256, inspect_stimulus, stimulus_frames, write_stimulus
from mstd.mirror_controls import reflect_image, reflect_truth
from mstd.selfmotion import Camera, Motion, sequence
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import append_index, register_run

BUNDLE = 'layer_localization__mixed__dt50ms__v01'


def main():
    folder = ROOT/'input/stimuli/selfmotion'/BUNDLE
    with (ROOT/'input/registry.csv').open(encoding='utf-8-sig', newline='') as stream:
        input_fields = csv.DictReader(stream).fieldnames
    with (ROOT/'experiments/registry.csv').open(encoding='utf-8-sig', newline='') as stream:
        registered = {row['id'] for row in csv.DictReader(stream)}
    if folder.exists() or BUNDLE in registered:
        raise FileExistsError('preserve existing localization inputs')
    folder.mkdir(parents=True)
    cases = []

    def save(name, images, truth, kind, phase, intrinsics, **extra):
        height, width = images[0].shape
        path = folder/(name+'.dat')
        write_stimulus(path, width, height, (image.tobytes() for image in images))
        info = inspect_stimulus(path)
        assert info['frames'] == len(truth) == len(images)
        truth_path = folder/(name+'.truth.jsonl')
        truth_path.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in truth), encoding='utf-8')
        case = dict(name=name, phase=phase, kind=kind, width=width, height=height,
                    frames=len(images), frame_ms=50, warmup_frames=20, stimulus=path.name,
                    stimulus_sha256=file_sha256(path), truth=truth_path.name,
                    truth_sha256=file_sha256(truth_path), intrinsics=intrinsics, **extra)
        dump_json(path.with_suffix('.dat.json'), case)
        append_index(ROOT/'input/registry.csv', dict(path=path.relative_to(ROOT).as_posix(), width=width,
                     height=height, frames=len(images), channels=1, sha256=case['stimulus_sha256'], scope='reusable'), input_fields)
        cases.append(case)

    mirror = ROOT/'input/stimuli/selfmotion/mstd_mirror_s0211__80x80__f000080__dt50ms__2cases__v01'
    holdout = ROOT/'input/stimuli/selfmotion/mstd_gate_holdout_s0097__80x80__f000080__dt50ms__7cases__v01'
    from mstd.v1_recording import iter_stimulus
    for name, source_folder, source_name, heading, kind in (
        ('r1_cloud_right7',mirror,'cloud_heading_right7',7,'cloud'),
        ('r1_cloud_left7',mirror,'cloud_heading_left7',-7,'cloud'),
        ('r1_cloud_zero',holdout,'cloud_forward',0,'cloud'),
        ('r1_cloud_static',holdout,'cloud_static',None,'cloud_static'),
    ):
        source = source_folder/(source_name+'.dat')
        images = [pixels for _, pixels in iter_stimulus(source)]
        truth = [json.loads(line) for line in (source_folder/(source_name+'.truth.jsonl')).read_text(encoding='utf-8-sig').splitlines()]
        save(name, images, truth, kind, 1, json.loads((source_folder/'intrinsics.json').read_text(encoding='utf-8-sig')),
             heading_deg=heading, source_path=source.relative_to(ROOT).as_posix(), source_sha256=file_sha256(source))
        assert file_sha256(folder/(name+'.dat')) == file_sha256(source)
    for angle in (0,45):
        images = [np.frombuffer(image, 'u1').reshape(80,80) for image in stimulus_frames(80,80,40,angle,1,kind='texture',seed=0)]
        velocity = [float(np.cos(np.radians(angle))),float(np.sin(np.radians(angle)))]
        truth = [dict(frame=i,displacement_to_current_px=velocity if i else [0,0],heading_deg=None) for i in range(40)]
        save(f'r1_texture_d{angle:03d}_s1', images, truth, 'translation', 1, Camera().intrinsics,
             heading_deg=None, seed=0, speed_px_per_frame=1, image_direction_deg=angle)

    master_camera = Camera(width=320,height=96)
    for name, motion in (('right7',Motion(heading_deg=7)),('zero',Motion(heading_deg=0)),('static',Motion(mode='static'))):
        rendered = list(sequence(master_camera,motion,'cloud',80,50,250,211))
        variants = [(name,rendered)]
        if name == 'right7':
            variants.append(('left7',[(reflect_image(image,320,96),reflect_truth(truth,320)) for image,truth in rendered]))
        for variant, rows in variants:
            for width,height in ((160,48),(320,96)):
                scale = width/320
                images, truths = [], []
                for pixels, source_truth in rows:
                    image = Image.frombytes('L',(320,96),pixels).resize((width,height),Image.Resampling.LANCZOS)
                    images.append(np.asarray(image))
                    truth = json.loads(json.dumps(source_truth))
                    for point in truth['sparse_flow_to_next_frame']:
                        for axis in ('u_px','v_px'):
                            point[axis] = (point[axis]+.5)*scale-.5
                        for axis in ('du_px','dv_px'):
                            if point[axis] is not None:
                                point[axis] *= scale
                    truths.append(truth)
                intrinsics = {key: value*scale if key.startswith('f') else (value+.5)*scale-.5
                              for key,value in master_camera.intrinsics.items()}
                save(f'r2_cloud_{variant}_{width}x{height}',images,truths,
                     'cloud_static' if variant=='static' else 'cloud',2,intrinsics,
                     heading_deg=truths[0]['camera']['heading_camera_deg'],pair_family='same_scene_angular_motion',
                     master_camera=asdict(master_camera),seed=211)

    rng = np.random.default_rng(9211)
    master = np.asarray(Image.fromarray(rng.integers(0,256,(192,640),dtype='u1')).filter(ImageFilter.GaussianBlur(2)),dtype=float)
    master = np.clip((master-master.mean())*3+128,0,255)
    schedules = [(f'd{angle:03d}_s{speed:g}'.replace('.','p'),angle,speed,False)
                 for speed in (.5,1.,2.) for angle in range(0,360,45)]
    schedules += [('static',0,0,False),('switch',0,1,True)]
    for width,height in ((160,48),(320,96)):
        scale = width/160
        intrinsics = Camera(width=width,height=height).intrinsics
        for name,angle,speed,switch in schedules:
            families = ['same_angular_motion']
            if width==320 and angle in (0,45) and speed and not switch:
                families.append('same_pixel_displacement')
            for family in families:
                xshift = yshift = 0.0
                images,truth = [],[]
                for frame in range(80):
                    direction = (0,90,180,270)[frame//20] if switch else angle
                    step_speed = speed*(scale if family=='same_angular_motion' else 1)
                    displacement = np.array([np.cos(np.radians(direction)),np.sin(np.radians(direction))])*step_speed if frame else np.zeros(2)
                    xshift += displacement[0]*640/width
                    yshift += displacement[1]*192/height
                    x = (np.arange(width)+.5)*640/width-.5-xshift
                    y = (np.arange(height)+.5)*192/height-.5-yshift
                    ix,iy = np.floor(x).astype(int),np.floor(y).astype(int)
                    ax,ay = x-ix,y-iy
                    image = np.zeros((height,width))
                    for ox,wx in ((0,1-ax),(1,ax)):
                        for oy,wy in ((0,1-ay),(1,ay)):
                            image += master[(iy[:,None]+oy)%192,(ix[None,:]+ox)%640]*wy[:,None]*wx[None,:]
                    images.append(np.floor(image+.5).astype('u1'))
                    truth.append(dict(frame=frame,displacement_to_current_px=displacement.tolist(),heading_deg=None,
                                      image_direction_deg=direction if speed else None,speed_px_per_frame=step_speed))
                save(f'r2_texture_{name}_{width}x{height}_{family}',images,truth,
                     'static' if speed==0 else 'translation',2,intrinsics,heading_deg=None,
                     pair_family=family,base_speed_160_px_per_frame=speed,seed=9211,switch_frames=[20,40,60] if switch else [])
    manifest = dict(schema='mstd-layer-localization-v1',id=BUNDLE,cases=cases,
        frozen_config='configs/model_python_spiking_feedback32_v01.json',
        notes=['Round1 reuses legacy pixels and analytic truth; source hashes retained.',
               'Round2 uses one master scene/texture, paired intrinsics and pixel-center mappings.',
               'Local reference ends at current frame; heading and direction are scored separately.',
               'Round3 replays the received KITTI V1 inputs and uses image-flow diagnostic reference separately.'])
    dump_json(folder/'manifest.json',manifest)
    register_run(folder,dict(schema='mstd-artifact-v1',id=BUNDLE,kind='stimulus_bundle',status='completed',
        parent_run_ids=[mirror.name,holdout.name],stimulus_ids=[BUNDLE],input_paths=[str(mirror),str(holdout)],
        notes='Three-round layer localization controls, paired image scales and explicit external motion truth.',
        source_hashes={name:file_sha256(ROOT/name) for name in ('tools/prepare_layer_localization.py','src/mstd/selfmotion.py')}))
    print(json.dumps(dict(manifest=str(folder/'manifest.json'),cases=len(cases))))


if __name__ == '__main__':
    main()
