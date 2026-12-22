"""Make source-faithful MP4s for every evaluated AirSim RGB window and continuous case."""
from airsim_depth_common_v01 import *
import zipfile,subprocess,shutil,io
import cv2

FRAMES=ROOT/'experiments/validation/20261219_233452_343291__cadence_frames_160x48_f003672__image_cpu__r01'
CONT=ROOT/'experiments/validation/20261127_193631_824394__airsimnh_road090_yaw1_capture__airsim_rpc__r01'
ARCHIVE=ROOT/'exports/20261219_195248_304835__airsim_cadence_640x192_f003672__airsim_rpc__r01/cadence_results.zip'

def main():
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg: raise RuntimeError('ffmpeg required')
    config=load(FRAMES/'plan.json')
    assert len(config['cases'])==216
    for folder in (FRAMES,CONT):
        assert sha(folder/'plan.json')==load(folder/'checksums.json')['plan.json']
    assert sha(ARCHIVE)==load(ARCHIVE.parent/'checksums.json')[ARCHIVE.name]
    out=ROOT/'outputs/visualizations/airsim/planar_motion_inputs'/(stamp()+'__source_rgb_videos__v01')
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    manifest=[]
    dump(out/'visualization.json',dict(kind='input preview only',resolution=[640,192],
        source='Original RGB PNG, no overlays, no interpolation, one source frame per encoded frame',
        codec='H264 yuv420p CRF18 ultrafast',cadence='assigned trajectory cadence, not RPC wall time',
        discrete='Each of 216 cases has 3 separate 9-frame windows. Never concatenate road locations.',
        continuous='6 separate 100-frame videos at 104ms',script_sha256=sha(__file__)))
    def video(rel,images,times,source_names,info):
        times=np.array(times,float)
        step=float(np.diff(times).mean())
        np.testing.assert_allclose(np.diff(times),step,atol=1e-8)
        assert images.shape[1:]==(192,640,3) and images.dtype==np.uint8
        dst=out/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists(): raise FileExistsError(dst)
        cmd=[ffmpeg,'-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','bgr24','-s','640x192',
             '-r',format(1/step,'.12g'),'-i','pipe:0','-an','-c:v','libx264','-preset','ultrafast',
             '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)]
        subprocess.run(cmd,input=images.tobytes(),check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        cap=cv2.VideoCapture(str(dst))
        count=0
        while True:
            ok,img=cap.read()
            if not ok: break
            assert img.shape==(192,640,3)
            count+=1
        fps=cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        assert count==len(images) and abs(fps-1/step)<.01,(rel,count,fps)
        manifest.append(dict(path=rel,frames=count,fps=fps,dt_s=step,
            source_frames=source_names,source_times_s=times.tolist(),sha256=sha(dst),
            source_png_sha256=[hashlib.sha256(a).hexdigest() for a in info.pop('_png_bytes')],
            **info))
    with zipfile.ZipFile(ARCHIVE) as z:
        checks=json.loads(z.read('checksums.json'))
        for ci,case in enumerate(config['cases']):
            prefix=case['name']+'/'
            rows=json.loads(z.read(prefix+'rows.json'))
            frames,blobs,names=[],[],[]
            for r in rows:
                name=prefix+r['scene_path']
                blob=z.read(name)
                assert hashlib.sha256(blob).hexdigest()==checks[name]
                image=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
                frames.append(image);blobs.append(blob);names.append(name)
            frames=np.array(frames)
            for ms,ids in config['windows'].items():
                yaw='zero' if case['yaw']==0 else ('left' if case['yaw']<0 else 'right')
                rel=f"discrete/speed_{case['kmh']:02d}_kmh/dt{ms}ms/{case['name']}__center{case['center_m']:03d}m__yaw_{yaw}.mp4"
                video(rel,frames[ids],[rows[i]['sequence_time_s'] for i in ids],[names[i] for i in ids],
                    dict(group='discrete',case=case['name'],kmh=case['kmh'],yaw_deg_s=case['yaw'],
                         center_m=case['center_m'],interval_ms=int(ms),_png_bytes=[blobs[i] for i in ids]))
            if (ci+1)%18==0: print('discrete cases',ci+1,'videos',len(manifest),flush=True)
    for name in CASES:
        folder=CONT/name
        rows=[json.loads(x) for x in (folder/'frames.jsonl').read_text().splitlines()]
        checks=load(CONT/'checksums.json')
        frames=[];blobs=[];names=[]
        for r in rows:
            rel=name+'/'+r['scene_path']
            blob=(CONT/rel).read_bytes()
            assert hashlib.sha256(blob).hexdigest()==checks[rel]
            frames.append(cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR))
            blobs.append(blob);names.append(rel)
        plan=load(folder/'plan.json')['condition']
        video('continuous/'+name+'.mp4',np.array(frames),[r['sequence_time_s'] for r in rows],names,
            dict(group='continuous',case=name,kmh=round(plan['speed_mps']*3.6),yaw_deg_s=plan['yaw_rate_deg_s'],
                 interval_ms=104,_png_bytes=blobs))
    assert len(manifest)==654
    dump(out/'manifest.json',manifest)
    html='''<!doctype html><meta charset="utf-8"><title>AirSim 输入视频</title>
<style>body{font:17px sans-serif;max-width:1050px;margin:30px auto;background:#f5f6fa;color:#172030}
select,button{font-size:16px;padding:8px;margin:5px}video{width:100%;background:#111}pre{white-space:pre-wrap}
</style><h1>AirSim 实际输入帧视频</h1><p>648个离散短窗口与6个连续片段。
原始640×192 RGB，H.264有损预览。每个视频独立对应原始片段，没有插帧或拼接不同道路位置。</p>
<p>离散每段只有9帧，时长约0.234～0.936秒。可循环或慢放观察。26/52/104ms是指定轨迹时间。</p>
<label>数据 <select id="group"><option value="continuous">连续六组</option><option value="discrete">多速度离散窗口</option></select></label>
<label>车速 <select id="speed"><option value="">全部</option><option>0</option><option>1</option><option>5</option><option>10</option><option>20</option><option>30</option></select> km/h</label>
<label>间隔 <select id="dt"><option value="">全部</option><option>26</option><option>52</option><option>104</option></select> ms</label>
<p><select id="clip" style="max-width:95%"></select></p>
<video id="player" controls loop playsinline></video>
<p><button id="normal">正常播放</button><button id="slow">四分之一速度</button><a id="download">打开当前MP4</a></p>
<pre id="info"></pre><script>
const data=__DATA__;
const $=id=>document.getElementById(id);
function play(){const m=data.find(x=>x.path===$('clip').value);if(!m)return;
$('player').src=m.path;$('download').href=m.path;
$('info').textContent=JSON.stringify({case:m.case,kmh:m.kmh,yaw_deg_s:m.yaw_deg_s,interval_ms:m.interval_ms,frames:m.frames,center_m:m.center_m,path:m.path},null,2);}
function filter(){const arr=data.filter(x=>x.group===$('group').value&&(!$('speed').value||x.kmh==Number($('speed').value))&&(!$('dt').value||x.interval_ms==Number($('dt').value)));
$('clip').replaceChildren(...arr.map(m=>{let o=document.createElement('option');o.value=m.path;o.textContent=m.path;return o;}));play();}
['group','speed','dt'].forEach(id=>$(id).onchange=filter);$('clip').onchange=play;
$('normal').onclick=()=>{$('player').playbackRate=1;$('player').play();};
$('slow').onclick=()=>{$('player').playbackRate=.25;$('player').play();};filter();
</script>'''
    (out/'index.html').write_text(html.replace('__DATA__',json.dumps([{k:v for k,v in m.items() if k not in
        ('source_frames','source_times_s','source_png_sha256','sha256')} for m in manifest])),encoding='utf-8')
    shutil.copyfile(__file__,out/Path(__file__).name)
    inputs={p.relative_to(ROOT).as_posix():sha(p) for p in
            (ARCHIVE,FRAMES/'plan.json',CONT/'checksums.json',Path(__file__))}
    register(out,'visualization',[FRAMES.name,CONT.name],inputs,'654 source RGB MP4s. Native cadence, 648 short input windows plus 6 continuous cases. All videos decoded and frame counts checked.')
    print('COMPLETE',out,flush=True)

if __name__=='__main__': main()

