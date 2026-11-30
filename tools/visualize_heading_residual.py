"""MP4 actual MT directions and published MSTd/GT FOE, matched timing."""
import sys,argparse,json,shutil
from pathlib import Path
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.v1_recording import iter_stimulus,dump_json
from mstd.calibration import file_sha256
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--comparison',required=True);ap.add_argument('--refresh',action='store_true',help='Refresh generated videos in the specified comparison');args=ap.parse_args()
    run=ROOT/'experiments/validation'/args.run;out=ROOT/'outputs/comparisons/localization'/args.comparison;cfg=load(run/'mstd_config.json');summary=load(run/'summary.json');videos=[]
    assert load(run/'completion.json')['complete'];folder=out/'videos';folder.mkdir(exist_ok=args.refresh)
    scale=8;panel=640;header=116;footer=84;fps=10;colors={'baseline':(220,150,65),'candidate':(65,210,75)};gold=(25,205,240)
    def text(canvas,value,x,y,color=(235,235,235),size=.54):cv2.putText(canvas,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    for seed,heading in [(35002,0),(43002,7)]:
        r=next(v for v in summary if v['case']['seed']==seed and v['case']['heading']==heading and v['case']['speed']==3);c=r['case'];frames=[im for _,im in iter_stimulus(ROOT/c['path'])]
        states=[json.loads(z) for z in (run/c['name']/'estimates.jsonl').read_text().splitlines()];meta=load(run/c['name']/'monitors/mt_vectors/metadata.json');field=np.memmap(run/c['name']/'monitors/mt_vectors/values.f32',dtype='<f4',mode='r',shape=tuple(meta['shape']))
        hfield=('p' if heading>=0 else 'm')+f'{abs(heading):02d}';path=folder/f's{seed}_h_{hfield}_speed3__baseline_candidate.mp4';writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(panel*2,header+panel+footer));assert writer.isOpened()
        intr=cfg['intrinsics'];cx,cy,fx=intr['cx_px'],intr['cy_px'],intr['fx_px']
        try:
            for p,row in enumerate(states):
                center=max(0,p-4);image=cv2.resize(cv2.cvtColor(frames[center],cv2.COLOR_GRAY2BGR),(panel,panel),interpolation=cv2.INTER_NEAREST)
                canvas=np.full((header+panel+footer,panel*2,3),18,dtype='u1')
                for j,b in enumerate(['baseline','candidate']):
                    left=j*panel;canvas[header:header+panel,left:left+panel]=image;state=row['branches'][b]
                    text(canvas,('BASELINE: frozen 8-texture' if j==0 else 'CANDIDATE: frozen residual')+' -> SAME MSTd',left+12,23,colors[b])
                    text(canvas,f'Frame {p:02d}  center={p-4:02d}  available={(p+1)*.05:.2f}s  warmup={p<20}',left+12,48)
                    if state['valid']:text(canvas,f'PUBLISHED heading={state["alpha_x_deg"]:+.2f} deg  error={abs(state["alpha_x_deg"]-heading):.2f} deg',left+12,73,colors[b])
                    else:text(canvas,'PUBLISHED: INVALID (no colored FOE)',left+12,73,(150,150,245))
                    text(canvas,f'Pre-gate candidate={state["candidate_deg"]:+.2f} deg | GT={heading:+.1f} deg',left+12,98,(190,190,190))
                    v=field[p,j];mag=np.linalg.norm(v,axis=0)
                    for y in range(3,80,6):
                        for x in range(3,80,6):
                            if mag[y,x]<.02:continue
                            unit=v[:,y,x]/mag[y,x];start=(left+int((x+.5)*scale),header+int((y+.5)*scale));end=(int(start[0]+unit[0]*4*scale),int(start[1]+unit[1]*4*scale));cv2.arrowedLine(canvas,start,end,(225,225,20),1,cv2.LINE_AA,tipLength=.25)
                    gx=left+int((cx+fx*np.tan(np.deg2rad(heading))+.5)*scale);gy=header+int((cy+.5)*scale);cv2.circle(canvas,(gx,gy),7,gold,2);text(canvas,'GT FOE',gx+9,gy-9,gold,.45)
                    if state['valid']:
                        px=left+int((cx+fx*np.tan(np.deg2rad(state['alpha_x_deg']))+.5)*scale);py=gy;cv2.drawMarker(canvas,(px,py),colors[b],cv2.MARKER_CROSS,18,2);text(canvas,'MSTd',px+9,py+19,colors[b],.45)
                cv2.line(canvas,(panel,0),(panel,canvas.shape[0]),(110,110,110),1)
                text(canvas,'Cyan arrows: local MT direction; fixed length, NOT motion speed.',12,header+panel+26)
                text(canvas,'Gold circle: GT translation FOE. Cross: published MSTd FOE only. No GT input to actual models.',12,header+panel+50)
                text(canvas,'2x slow playback (10 fps); model cadence 50 ms. First4 frames have incomplete center history.',12,header+panel+73)
                writer.write(canvas)
        finally:writer.release()
        capture=cv2.VideoCapture(str(path));assert capture.isOpened();decoded=0
        while True:
            ok,frame=capture.read()
            if not ok:break
            assert frame.shape[:2]==(header+panel+footer,panel*2);decoded+=1
        actual_fps=capture.get(cv2.CAP_PROP_FPS);capture.release();assert decoded==40 and abs(actual_fps-fps)<.01
        videos.append(dict(path=path.relative_to(out).as_posix(),source_case=c['name'],seed=seed,heading=heading,speed=3,sha256=file_sha256(path),frames=decoded,playback_fps=actual_fps,model_frame_ms=50,codec='mp4v',show='center-aligned image, actual gated MT direction and published MSTd FOE only'))
    dump_json(out/'video_config.json',dict(videos=videos,arrow_stride=6,arrow_evidence_threshold=.02,arrow_length_native_pixels=4,scale=scale,gt_used_for_display_only=True,actual_fields_unmodified=True));shutil.copy2(__file__,out/'video_source.py')
    appendix='\n\n## 完整序列MP4对照\n\n青色箭头是局部MT方向、长度固定；金圈为真值平移FOE，彩色十字只画正式发布的MSTd航向FOE。无效时不画正式中心，也不当0°。显示图像与V1中心帧对齐，前4帧中心历史不完整；视频10fps为2倍慢放，模型仍50ms一步。两例为预先固定的困难0°与训练独立+7°条件，不替代全组统计。\n\n'
    appendix+='\n'.join(f'- [种子{v["seed"]}，GT {v["heading"]}° MP4]({v["path"]})' for v in videos)
    p=out/'REPORT.md'
    if not args.refresh:p.write_text(p.read_text(encoding='utf-8')+appendix+'\n',encoding='utf-8')
    a=load(out/'artifact.json');a['videos']=[v['path'] for v in videos];dump_json(out/'artifact.json',a)
    print(json.dumps(dict(videos=videos),ensure_ascii=False))


if __name__=='__main__':main()
