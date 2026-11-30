"""Native feedback monitor MP4 with fixed scales and eight ordered directions."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json, iter_stimulus
from run_mt_spatial_controls import register_run


def load_array(folder):
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    path=folder/meta['file']
    if (not meta['complete'] or meta['dtype']!='float32-le'
            or path.stat().st_size!=int(np.prod(meta['shape']))*4):
        raise ValueError('complete float32 monitor with matching binary size required')
    return meta,np.memmap(path,mode='r',dtype='<f4',shape=tuple(meta['shape']))


def font(size):
    for family in ('DejaVuSans.ttf','arial.ttf'):
        try: return ImageFont.truetype(family,size)
        except OSError: pass
    return ImageFont.load_default()


def heatmap(values, maximum):
    anchors=np.array([[8,18,56],[31,103,166],[32,179,171],[246,211,82],[233,90,44]],dtype=float)
    index=np.clip(values/max(maximum,1e-12),0,1)*4
    lower=np.minimum(index.astype(int),3)
    fraction=(index-lower)[...,None]
    return Image.fromarray(np.asarray(anchors[lower]*(1-fraction)+anchors[lower+1]*fraction,dtype=np.uint8))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--stimulus',type=Path)
    parser.add_argument('--fps',type=float,help='display rate; default follows recorded cadence')
    args=parser.parse_args()
    run=args.run.resolve()
    generated_meta,generated=load_array(run/'monitors/heading_feedback_generated')
    g_meta,g=load_array(run/'monitors/heading_feedback_conductance')
    tick_meta,ticks=load_array(run/'monitors/heading_feedback_ticks')
    activity_meta,activity=load_array(run/'monitors/mstd_activity')
    maps=[generated,g,ticks,activity]
    rates=None
    ideal=None
    native=run/'monitors/mt_exc_rates'
    if native.exists():
        rates_meta,rates=load_array(native); maps.append(rates)
        angles=rates_meta['directions_rad']
    else:
        angles=np.arange(8)*np.pi/4
        ideal_meta,ideal=load_array(run.parent/'input_vectors')
        maps.append(ideal)
    count=generated.shape[0]
    if generated.shape[1]!=8 or generated.shape!=g.shape or activity.shape[0]!=count or (rates is not None and rates.shape!=generated.shape):
        raise ValueError('monitor frame shapes disagree')
    if generated_meta['units']!='effective conductance increment' or g_meta['units']!='effective conductance':
        raise ValueError('feedback monitor units disagree')
    if rates is not None and (rates_meta['units']!='Hz' or rates_meta['layout']!='TDYX'):
        raise ValueError('MT visualization requires observed spike rates in Hz')
    frame_metadata=[g_meta,activity_meta]
    if rates is not None: frame_metadata.append(rates_meta)
    for meta in frame_metadata:
        if meta['sample_indices']!=generated_meta['sample_indices'] or not np.allclose(meta['timestamps_s'],generated_meta['timestamps_s']):
            raise ValueError('monitor sample times disagree')
    indices=generated_meta['sample_indices']
    times=np.asarray(generated_meta['timestamps_s'])
    report_path=run/'model_report.json'
    frame_s=(json.loads(report_path.read_text(encoding='utf-8'))['model']['frame_interval_s']
             if report_path.is_file() else .05)
    fps=args.fps if args.fps is not None else 1/frame_s
    if not np.isfinite(fps) or fps<=0: raise ValueError('positive finite fps required')
    frames=None
    if args.stimulus:
        frames=dict(iter_stimulus(args.stimulus,max(indices)+1))
        if any(i not in frames for i in indices): raise ValueError('stimulus is shorter than recorded frame indices')
        if report_path.is_file():
            report=json.loads(report_path.read_text(encoding='utf-8'))
            expected=report['input'].get('stimulus_sha256')
            if expected is None or file_sha256(args.stimulus)!=expected:
                raise ValueError('stimulus hash disagrees with response provenance')
    ffmpeg=shutil.which('ffmpeg')
    if ffmpeg is None: raise RuntimeError('ffmpeg is required for H.264 MP4 output')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    parent=json.loads((run/'artifact.json').read_text(encoding='utf-8'))
    rid=parent['id']
    view=f'{stamp}__feedback__v01'
    output=ROOT/'outputs/visualizations/feedback'/rid/view
    output.mkdir(parents=True,exist_ok=False)
    label_font=font(17)
    small=font(14)
    width,height=1440,720
    maxima=dict(mt_hz=float(rates.max()) if rates is not None else None,
                generated=float(generated.max()),conductance=float(g.max()))
    config=dict(run_path=run.relative_to(ROOT).as_posix(),frames=count,sample_indices=indices,
                timestamps_s=times.tolist(),fps=fps,dimensions=[width,height],direction_order_rad=list(angles),
                coordinates='x-right_y-down',fixed_color_maxima=maxima,
                title_semantics='MT row contains observed spike rates; generated and conductance rows are modulation',
                source_hashes={str(p.relative_to(run)):file_sha256(p) for p in (run/'monitors').glob('heading_feedback_*/values.f32')})
    config['renderer_sha256']=file_sha256(Path(__file__))
    dump_json(output/'video_config.json',config)
    artifact=dict(schema='mstd-artifact-v1',id=rid+'__'+view,kind='visualization',status='running',
                  parent_run_ids=[rid],stimulus_ids=parent.get('stimulus_ids',[]),input_paths=[run.relative_to(ROOT).as_posix()],
                  notes='Eight ordered MT rates and feedback increments/conductance with fixed scales; tick gate plotted at frame end.')
    command=[ffmpeg,'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
             '-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'feedback.mp4')]
    process=None
    try:
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
        fields=tick_meta['fields']
        tick_times=np.asarray(tick_meta['timestamps_s'])
        for frame in range(count):
            image=Image.new('RGB',(width,height),'#f4f5f7'); draw=ImageDraw.Draw(image)
            tick_index=np.searchsorted(tick_times,times[frame]+1e-9,side='right')-1
            if tick_index<0: raise ValueError('missing feedback ticks at frame end')
            gate=ticks[tick_index,fields.index('gate')]
            draw.text((20,12),f'Frame {indices[frame]}   available {times[frame]:.3f} s   feedback gate {int(gate)}',fill='#111827',font=label_font)
            draw.text((20,42),'MSTd continuous population activity',fill='#111827',font=small)
            for k,value in enumerate(activity[frame]):
                left=24+k*72; top=150-float(value)*90
                draw.rectangle((left,top,left+45,150),fill='#7255aa')
                draw.text((left,154),str(k),fill='#111827',font=small)
            if frames is not None:
                input_image=Image.fromarray(frames[indices[frame]]).convert('RGB')
                scale=min(420/input_image.width,125/input_image.height)
                input_image=input_image.resize((round(input_image.width*scale),round(input_image.height*scale)))
                image.paste(input_image,(980,40))
            rows=[('Observed MT excitatory rates, Hz' if rates is not None else 'Prescribed ideal MT vectors, dimensionless',rates,maxima['mt_hz']),
                  ('Generated feedback increment, effective conductance / tick',generated,maxima['generated']),
                  ('Arrived feedback synaptic state, effective conductance',g,maxima['conductance'])]
            for row,(label,values,maximum) in enumerate(rows):
                y=194+row*166
                draw.text((20,y),label,fill='#111827',font=label_font)
                if values is None:
                    vectors=ideal[indices[frame]]
                    h,w=vectors.shape[1:]
                    for iy in range(0,h,max(1,h//8)):
                        for ix in range(0,w,max(1,w//12)):
                            scale=104/max(h,w)
                            cx,cy=40+ix*scale,y+44+iy*scale
                            dx,dy=vectors[:,iy,ix]*9
                            draw.line((cx,cy,cx+dx,cy+dy),fill='#7255aa',width=2)
                            for sign in (-1,1):
                                draw.line((cx+dx,cy+dy,cx+.5*dx-sign*.3*dy,cy+.5*dy+sign*.3*dx),fill='#7255aa',width=2)
                    continue
                draw.text((1130,y),f'scale 0 .. {maximum:.5g}',fill='#111827',font=small)
                image.paste(heatmap(np.linspace(0,1,164)[None,:],1).resize((164,6)),(1130,y+20))
                for direction,angle in enumerate(angles):
                    x=20+direction*176
                    tile=heatmap(values[frame,direction],maximum)
                    scale=min(164/tile.width,104/tile.height)
                    tile=tile.resize((max(1,round(tile.width*scale)),max(1,round(tile.height*scale))),Image.Resampling.NEAREST)
                    image.paste(tile,(x+(164-tile.width)//2,y+50+(104-tile.height)//2))
                    draw.text((x+4,y+31),f'{np.degrees(angle)%360:.0f} deg',fill='#111827',font=small)
                    cx,cy=x+130,y+38
                    dx,dy=12*np.cos(angle),12*np.sin(angle)
                    draw.line((cx-dx,cy-dy,cx+dx,cy+dy),fill='#111827',width=2)
                    for sign in (-1,1):
                        draw.line((cx+dx,cy+dy,cx+.4*dx-sign*.4*dy,cy+.4*dy+sign*.4*dx),fill='#111827',width=2)
            if frame in (0,count//2,count-1): image.save(output/f'frame_{indices[frame]:06d}.png')
            process.stdin.write(image.tobytes())
        process.stdin.close()
        error=process.stderr.read().decode('utf-8',errors='replace')
        if process.wait()!=0: raise RuntimeError(error)
        artifact.update(status='completed',video_sha256=file_sha256(output/'feedback.mp4'))
    except BaseException:
        artifact['status']='failed'
        if process is not None and process.poll() is None:
            process.kill(); process.wait()
        raise
    finally:
        if process is not None:
            if not process.stdin.closed: process.stdin.close()
            process.stderr.close()
        for array in maps: array._mmap.close()
        register_run(output,artifact)
    print('OUTPUT',output.relative_to(ROOT).as_posix())


if __name__=='__main__': main()
