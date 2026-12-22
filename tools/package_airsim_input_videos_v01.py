"""Package verified source MP4 previews and verify selected decoded image content."""
from airsim_depth_common_v01 import *
import argparse,zipfile,io
import cv2

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--visualization',type=Path,required=True)
    a=p.parse_args()
    src=a.visualization.resolve()
    art=load(src/'artifact.json')
    assert art['status']=='completed'
    manifest=load(src/'manifest.json')
    assert len(manifest)==654
    assert all(sha(src/m['path'])==m['sha256'] for m in manifest)
    archive=ROOT/'exports/20261219_195248_304835__airsim_cadence_640x192_f003672__airsim_rpc__r01/cadence_results.zip'
    psnr=[]
    with zipfile.ZipFile(archive) as z:
        for speed in (0,1,5,10,20,30):
            m=next(m for m in manifest if m['group']=='discrete' and m['kmh']==speed and m['interval_ms']==104 and m['yaw_deg_s']==0)
            cap=cv2.VideoCapture(str(src/m['path']))
            for i,name in enumerate(m['source_frames']):
                ok,image=cap.read()
                assert ok
                if i in (0,8):
                    reference=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
                    score=float(cv2.PSNR(image,reference))
                    assert score>25,(m['path'],score)
                    psnr.append(dict(path=m['path'],frame=i,psnr_db=score))
            cap.release()
    out=ROOT/'exports'/('airsim_planar_input_videos__'+stamp()+'__v01')
    out.mkdir(exist_ok=False)
    zipname=out/'airsim_input_videos_v01.zip'
    with zipfile.ZipFile(zipname,'x',zipfile.ZIP_STORED) as z:
        for n in ('index.html','manifest.json','visualization.json'):
            z.write(src/n,n)
        for m in manifest:
            z.write(src/m['path'],m['path'])
        z.writestr('README.txt','Open index.html after extracting the complete archive.\n'
            '648 discrete 9-frame RGB windows and 6 continuous 100-frame RGB videos.\n'
            'All files are source previews, H264 lossy, no interpolation, no neural predictions.\n'
            'Each speed, location, yaw and interval has a separate MP4.\n'
            'The gallery offers looping and quarter speed for very short clips.\n')
    with zipfile.ZipFile(zipname) as z: assert z.testzip() is None
    dump(out/'verification.json',dict(videos=len(manifest),input_png_counts=sum(m['frames'] for m in manifest),
        video_hashes_verified=len(manifest),decode_count_checks='all performed by renderer',
        selected_first_last_content_psnr=psnr,minimum_psnr_db=min(m['psnr_db'] for m in psnr),
        archive_crc_verified=True))
    register(out,'export',[src.name],{(src/'manifest.json').relative_to(ROOT).as_posix():sha(src/'manifest.json'),
        (ROOT/'docs/AIRSIM_PI3_SCALE_AND_PLANAR_COMPARISON_V01.md').relative_to(ROOT).as_posix():
        sha(ROOT/'docs/AIRSIM_PI3_SCALE_AND_PLANAR_COMPARISON_V01.md')},
        '654 AirSim source RGB input videos and portable gallery. No model rerun. Calibration/results explanation linked.')
    print('PACKAGE',zipname,zipname.stat().st_size,flush=True)
    print('GALLERY',src/'index.html',flush=True)
    print('PSNR min',min(m['psnr_db'] for m in psnr),flush=True)

if __name__=='__main__':main()

