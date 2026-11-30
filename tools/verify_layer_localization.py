"""Validate stimulus bytes, analytic flow and paired scale geometry before GPU tests."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mstd.calibration import file_sha256,inspect_stimulus
from mstd.localization import motion_reference
from mstd.v1_recording import dump_json,iter_stimulus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'input/stimuli/selfmotion/layer_localization__mixed__dt50ms__v01/manifest.json')
    parser.add_argument('--save',action='store_true',help='save the first verification and paired MP4 preview')
    args = parser.parse_args()
    folder = args.manifest.parent
    manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    cases = {case['name']:case for case in manifest['cases']}
    maximum_residual = 0.0
    total_bytes = 0
    pairs = []
    for name,case in cases.items():
        source = folder/case['stimulus']
        info = inspect_stimulus(source)
        assert all(info[key]==case[key] for key in ('frames','width','height'))
        assert file_sha256(source)==case['stimulus_sha256']
        assert file_sha256(folder/case['truth'])==case['truth_sha256']
        truth = [json.loads(line) for line in (folder/case['truth']).read_text(encoding='utf-8-sig').splitlines()]
        assert len(truth)==case['frames']
        total_bytes += source.stat().st_size
        for frame in range(1,case['frames']):
            motion_reference(case,truth,frame,case['width'],case['height'])
        if case['kind'] in ('cloud','cloud_static'):
            k = case['intrinsics']
            for row in truth:
                camera = row['camera']
                for point in row['sparse_flow_to_next_frame']:
                    if point['du_px'] is None:
                        continue
                    z,u,v = point['depth_m'],point['u_px'],point['v_px']
                    next_z = z-camera['vz_mps']*.05
                    next_u = k['cx_px']+((u-k['cx_px'])*z-k['fx_px']*camera['vx_mps']*.05)/next_z
                    next_v = k['cy_px']+(v-k['cy_px'])*z/next_z
                    maximum_residual = max(maximum_residual,abs(next_u-u-point['du_px']),abs(next_v-v-point['dv_px']))
        if case['kind'] in ('static','cloud_static'):
            first = None
            for _,pixels in iter_stimulus(source):
                if first is None:
                    first = pixels.copy()
                np.testing.assert_array_equal(pixels,first)
        if name.startswith('r2_') and '160x48' in name:
            high_name = name.replace('160x48','320x96')
            high = cases[high_name]
            for key,value in case['intrinsics'].items():
                expected = 2*value if key.startswith('f') else 2*(value+.5)-.5
                assert abs(high['intrinsics'][key]-expected)<1e-9
            other = [json.loads(line) for line in (folder/high['truth']).read_text(encoding='utf-8-sig').splitlines()]
            if case['kind'] in ('translation','static'):
                for low_row,high_row in zip(truth,other):
                    np.testing.assert_allclose(np.array(low_row['displacement_to_current_px'])*2,
                                               high_row['displacement_to_current_px'],atol=1e-12)
            else:
                for low_row,high_row in zip(truth,other):
                    assert low_row['camera']==high_row['camera']
                    for low_point,high_point in zip(low_row['sparse_flow_to_next_frame'],high_row['sparse_flow_to_next_frame']):
                        assert low_point['id']==high_point['id']
                        assert abs(2*(low_point['u_px']+.5)-.5-high_point['u_px'])<1e-9
            pairs.append((name,high_name))
    assert maximum_residual<1e-9
    for size in ('160x48','320x96'):
        left = list(iter_stimulus(folder/f'r2_cloud_left7_{size}.dat'))
        right = list(iter_stimulus(folder/f'r2_cloud_right7_{size}.dat'))
        for (_,a),(_,b) in zip(left,right):
            np.testing.assert_array_equal(a,b[:,::-1])
    result = dict(cases=len(cases),phase_counts={phase:sum(case['phase']==phase for case in cases.values()) for phase in (1,2)},
                  total_dat_bytes=total_bytes,paired_scales=len(pairs),analytic_flow_max_residual_px=maximum_residual,
                  mirrors_exact=True,static_pixels_exact=True,native_headers_and_hashes=True,
                  checker_sha256=file_sha256(Path(__file__)))
    if args.save:
        destination = folder/'verification.json'
        if destination.exists():
            raise FileExistsError('preserve existing verification; run without --save to recheck')
        result['preview'] = preview(folder)
        dump_json(destination,result)
    print(json.dumps(result,indent=2))


def preview(folder):
    encoder,probe = shutil.which('ffmpeg'),shutil.which('ffprobe')
    if not encoder or not probe:
        raise RuntimeError('ffmpeg and ffprobe required for MP4 preview')
    output = folder/'preview'
    output.mkdir(exist_ok=True)
    movie = output/'plus7_scale_pair.mp4'
    low = dict(iter_stimulus(folder/'r2_cloud_right7_160x48.dat'))
    high = dict(iter_stimulus(folder/'r2_cloud_right7_320x96.dat'))
    try:
        font = ImageFont.truetype('DejaVuSans.ttf',19)
    except OSError:
        font = ImageFont.load_default()
    process = subprocess.Popen([encoder,'-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1280x256','-framerate','20','-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE)
    try:
        for frame in range(80):
            image = Image.new('RGB',(1280,256),'#eef1f5')
            draw = ImageDraw.Draw(image)
            draw.text((10,10),f'160x48 input, heading +7 deg, frame {frame}',font=font,fill='#172235')
            draw.text((650,10),'320x96 input, same scene and physical trajectory',font=font,fill='#172235')
            for x,pixels in ((0,low[frame]),(640,high[frame])):
                image.paste(Image.fromarray(pixels).convert('RGB').resize((640,192),Image.Resampling.NEAREST),(x,54))
            process.stdin.write(image.tobytes())
    finally:
        process.stdin.close()
        code = process.wait()
    if code:
        raise RuntimeError('MP4 encoding failed')
    info = json.loads(subprocess.check_output([probe,'-v','error','-show_entries','stream=codec_name,nb_frames,avg_frame_rate',
                                              '-of','json',str(movie)],text=True))['streams'][0]
    assert info['codec_name']=='h264' and int(info['nb_frames'])==80
    return dict(path='preview/plus7_scale_pair.mp4',**info)


if __name__=='__main__':
    main()
