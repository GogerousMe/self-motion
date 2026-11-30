"""Paired pure-translation headings with identical initial worlds, no respawn."""
import argparse,random,json,sys,shutil,subprocess
from dataclasses import asdict
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.selfmotion import Camera,Motion,spawn,project,render
from mstd.calibration import write_stimulus,inspect_stimulus,file_sha256
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run,append_index

ANGLES=[-20,-15,-10,-7,-5,0,5,7,10,15,20]
SEEDS=[12001,12002,12003]

def render_fixed(camera,motion,world,frames=60,frame_ms=50):
    for frame in range(frames):
        pose=motion.pose(frame*frame_ms/1000);following=motion.pose((frame+1)*frame_ms/1000)
        projected=[];points=[]
        for identity,point in enumerate(world):
            current=project(camera,point,pose)
            if current is None:continue
            projected.append(current);later=project(camera,point,following) if frame<frames-1 else None
            u,v,z=current
            points.append(dict(id=identity,u_px=u,v_px=v,depth_m=z,
                du_px=later[0]-u if later else None,dv_px=later[1]-v if later else None))
        yield render(camera,projected),dict(frame=frame,time_s=frame*frame_ms/1000,camera=pose,
            respawned_points=0,visible_points=len(points),sparse_flow_to_next_frame=points)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ffmpeg',default='ffmpeg');p.add_argument('--no-preview',action='store_true')
    args=p.parse_args();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    sid=f'heading_reliability_paired__80x80__f000060__dt50ms__v01__t{stamp}'
    out=ROOT/'input/stimuli/selfmotion'/sid;out.mkdir(parents=True,exist_ok=False)
    camera=Camera();cases=[];first_seed_images=[]
    for seed in SEEDS:
        rng=random.Random(seed);world=[spawn(camera,Motion().pose(0),'cloud',rng) for _ in range(250)]
        worldfile=out/f'world_s{seed}.json';dump_json(worldfile,world);initial=None
        for angle in ANGLES+[None]:
            name=f's{seed}_'+('static' if angle is None else ('h'+('m' if angle<0 else 'p')+str(abs(angle)).zfill(2)))
            motion=Motion(mode='static') if angle is None else Motion(speed_mps=3.,heading_deg=angle)
            rows=list(render_fixed(camera,motion,world));images=[image for image,_ in rows]
            if initial is None:initial=images[0]
            if images[0]!=initial:raise ValueError('initial image differs within seed')
            if angle is None and any(image!=initial for image in images):raise ValueError('static image changed')
            dat=out/(name+'.dat');truth=out/(name+'.truth.jsonl')
            write_stimulus(dat,80,80,images)
            truth.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for _,row in rows),encoding='utf-8')
            info=inspect_stimulus(dat)
            if info['frames']!=60:raise ValueError('DAT frame mismatch')
            case=dict(name=name,seed=seed,heading_deg=angle,kind='cloud_static' if angle is None else 'cloud',
                stimulus=dat.name,stimulus_sha256=file_sha256(dat),truth=truth.name,truth_sha256=file_sha256(truth),
                world=worldfile.name,world_sha256=file_sha256(worldfile),intrinsics=camera.intrinsics,width=80,height=80,frames=60,frame_ms=50)
            dump_json(dat.with_suffix('.dat.json'),dict(schema='paired-heading-reliability-stimulus-v1',**case,channels=1,scope='reusable'))
            append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=60,channels=1,
                sha256=case['stimulus_sha256'],scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
            cases.append(case)
            if seed==SEEDS[0]:first_seed_images.append(images)
        print(f'[prepared] seed {seed}, 12 paired cases',flush=True)
    protocol=dict(stage='diagnostic_only_no_weight_fitting',seeds=SEEDS,reserved_holdout_seeds=[13001,13002,13003],
        headings_deg=ANGLES,frames=60,warmup_frames=20,frame_ms=50,camera=asdict(camera),speed_mps=3.,yaw_rate_deg_s=0.,
        rendering='Same exact initial static world within seed, no respawn; points may leave the viewport; fixed .65px soft dots',
        local_truth='Analytic persistent-point displacement; moving reference uses previous->center frame at center coordinates',
        local_mask=dict(border_px=6,nearest_point_distance_px=3.,sensitivity_distance_px=5.,min_displacement_px=.05),
        frame_center_delay=4,
        analysis='Within-seed heading comparisons and local displacement bins; no choosing mode using GT heading',
        engineering_targets=dict(heading_candidate_mae_deg=2.,heading_formal_mae_deg=2.,valid_fraction=.95,static_false_publish_fraction=.05,
            local_direction_mae_deg=22.5,local_moving_coverage=.95),
        acceptance='Targets fixed for this engineering stage; report every heading and scene seed, not only grand average; diagnose first, reserved seeds for frozen final check',
        next_stages=['If needed: speeds1.5/6mps at headings0,+/-7 on the same worlds',
            'Then independent wide-view160x48 frame50/104ms controls; do not confuse view/aspect changes with a pure resolution effect'])
    dump_json(out/'manifest.json',dict(schema='paired-heading-reliability-v1',id=sid,protocol=protocol,cases=cases))
    shutil.copy2(__file__,out/'generator_snapshot.py')
    if not args.no_preview:
        from PIL import Image,ImageDraw,ImageFont
        preview=out/'preview';preview.mkdir();font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18) if Path('C:/Windows/Fonts/arial.ttf').exists() else ImageFont.load_default()
        process=subprocess.Popen([args.ffmpeg,'-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','960x780',
            '-framerate','20','-i','pipe:0','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(preview/'paired_headings.mp4')],stdin=subprocess.PIPE)
        try:
            for frame in range(60):
                canvas=Image.new('RGB',(960,780),(15,18,25));draw=ImageDraw.Draw(canvas)
                for j,images in enumerate(first_seed_images):
                    x=(j%4)*240;y=(j//4)*260
                    canvas.paste(Image.frombytes('L',(80,80),images[frame]).convert('RGB').resize((240,240)),(x,y+20))
                    label='static' if j==11 else f'camera heading {ANGLES[j]:+d} deg'
                    draw.text((x+3,y),label,font=font,fill='white')
                process.stdin.write(canvas.tobytes())
            process.stdin.close()
            if process.wait(timeout=60):raise RuntimeError('preview failed')
        except BaseException:process.kill();raise
    register_run(out,dict(schema='mstd-artifact-v1',id=sid,kind='stimulus',status='completed',parent_run_ids=[],stimulus_ids=[sid],
        input_paths=[out.relative_to(ROOT).as_posix()+'/manifest.json'],input_sha256=file_sha256(out/'manifest.json'),
        notes='36 cases, fresh seeds12001..12003, paired pure translations, identical initial worlds, no respawn; diagnostic, no fit.'))
    print('MANIFEST',out/'manifest.json')

if __name__=='__main__':main()
