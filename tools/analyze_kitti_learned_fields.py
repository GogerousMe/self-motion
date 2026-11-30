"""Audit saved old/new/gated eight-channel fields without modifying the model."""
import argparse,csv,importlib.util,json,os,shutil,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load,model,advance,swap_direction
from mstd.learned_readout import UNITS
from mstd.v1 import ArrayOps
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run

RUN='experiments/validation/20261119_161212_330__kitti04_learned_replay_160x48__py_rate_cpu__r01'
BRANCHES=('legacy_continuous','learned','learned_gated')
REGIONS={'whole':(0,0,160,48),'left_background':(8,6,56,34),
         'right_background':(104,6,152,34),'road_center':(56,28,104,48),
         'upper_center':(56,2,104,16)}

def angular(a,b):
    norm=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=-1)/np.maximum(norm,1e-12),-1,1)))

def describe(x):
    x=np.asarray(x)
    return dict(n=int(x.size),mean=float(x.mean()) if x.size else None,
        median=float(np.median(x)) if x.size else None,p90=float(np.percentile(x,90)) if x.size else None)

def makemask(rect,shape):
    x0,y0,x1,y1=rect;m=np.zeros(shape,bool);m[...,y0:y1,x0:x1]=True;return m

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',default=RUN);p.add_argument('--output',type=Path)
    p.add_argument('--ffmpeg',default='ffmpeg');args=p.parse_args()
    run=ROOT/args.run;meta=load(run/'activity_metadata.json');protocol=load(run/'protocol.json')
    shape=tuple(meta['shape']);t,d,h,w=shape
    if (w,h,t)!=(160,48,80):raise ValueError('This region audit is fixed to the existing 160x48 KITTI04 clip')
    activities={b:np.memmap(run/meta['files'][b],mode='r',dtype='<f4',shape=shape) for b in BRANCHES}
    for b,a in activities.items():
        if (run/meta['files'][b]).stat().st_size!=int(np.prod(shape))*4 or not np.isfinite(a).all() or (a<0).any():raise ValueError('invalid activity')
    vec={b:np.einsum('tdyx,dc->tyxc',a,UNITS,optimize=True) for b,a in activities.items()}
    mag={b:np.linalg.norm(v,axis=-1) for b,v in vec.items()}
    coherence={b:mag[b]/np.maximum(a.sum(axis=1),1e-12) for b,a in activities.items()}
    active={b:(mag[b]>=.02)&(coherence[b]>=.2) for b in BRANCHES}
    gate=activities['learned_gated'].sum(axis=1)>1e-12
    if not np.allclose(activities['learned_gated'],activities['learned']*gate[:,None],atol=1e-7,rtol=1e-6):raise ValueError('gate is not a pure deletion mask')
    dat=ROOT/protocol['stimulus'];pixels=np.memmap(dat,mode='r',dtype='u1',offset=25,shape=(t,h,w))
    if file_sha256(dat)!=protocol['stimulus_sha256']:raise ValueError('stimulus changed')
    spec=importlib.util.spec_from_file_location('image_reference',ROOT/'examples/compare_mt_flow_regions.py')
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    checks=reference.sanity()
    refs=np.zeros((t,h,w,2),np.float32);eligible=np.zeros((t,h,w),bool)
    alternatives=np.zeros_like(refs);eligible_alt=eligible.copy()
    for i in range(1,t):
        refs[i],eligible[i],_=reference.reference(pixels[i-1],pixels[i])
        alternatives[i],eligible_alt[i],_=reference.reference(pixels[i-1],pixels[i],15)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=args.output or ROOT/'outputs/comparisons/localization'/f'{stamp}__kitti04_learned_field_audit__v01'
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'analysis_snapshot.py')
    stable=np.zeros((t,h,w),bool);stable[20:]=True
    common=active['legacy_continuous']&active['learned']
    masks={name:makemask(rect,(t,h,w)) for name,rect in REGIONS.items()}
    direction_change=angular(vec['legacy_continuous'],vec['learned'])
    region_stats={};reference_stats={}
    for name,region in masks.items():
        m=stable&region;matched=m&common
        r=dict(pixels=int(m.sum()),gate_retained_fraction=float(gate[m].mean()),
            old_new_direction_difference_deg=describe(direction_change[matched]),
            opposite_over90_fraction=float((direction_change[matched]>90).mean()),
            branches={})
        for b in BRANCHES:
            r['branches'][b]=dict(mean_vector_strength=float(mag[b][m].mean()),
                strength_p90=float(np.percentile(mag[b][m],90)),active_fraction=float(active[b][m].mean()),
                energy_share=float(mag[b][m].sum()/max(mag[b][stable].sum(),1e-12)),
                mean_x=float(vec[b][...,0][m].mean()),mean_y=float(vec[b][...,1][m].mean()))
        r['removed_new_vector_energy_fraction']=float(mag['learned'][m&~gate].sum()/max(mag['learned'][m].sum(),1e-12))
        region_stats[name]=r
    for lag in (0,4):
        index=np.maximum(np.arange(t)-lag,0);ref=refs[index];keep=eligible[index]
        ref15=alternatives[index];keep15=eligible_alt[index]
        refdiff=angular(ref,ref15);errors={b:angular(v,ref) for b,v in vec.items()}
        stats={}
        for name,region in masks.items():
            validref=stable&region&keep
            joint=validref&common
            consensus=joint&keep15&(refdiff<=15)
            kept=joint&gate;removed=joint&~gate
            stats[name]=dict(reference_pixels=int(validref.sum()),common_pixels=int(joint.sum()),
                common_coverage=float(joint.sum()/max(validref.sum(),1)),
                old=describe(errors['legacy_continuous'][joint]),new=describe(errors['learned'][joint]),
                gated=describe(errors['learned_gated'][kept]),
                old_on_kept=describe(errors['legacy_continuous'][kept]),
                new_on_removed=describe(errors['learned'][removed]),new_on_kept=describe(errors['learned'][kept]),
                old_consensus=describe(errors['legacy_continuous'][consensus]),
                new_consensus=describe(errors['learned'][consensus]),
                ref9_ref15_difference=describe(refdiff[validref&keep15]),
                new_improves_fraction=float((errors['learned'][joint]<errors['legacy_continuous'][joint]).mean()),
                removed_reference_pixel_fraction=float(removed.sum()/max(joint.sum(),1)))
        reference_stats[f'lag{lag}']=stats
    # One-variable diagnostic interventions, no tuning or model replacement.
    cfg=load(run/'source_config.json');ops=ArrayOps()
    ablations=('old','new','new_gated','new_direction_old_strength','old_direction_new_strength','old_with_new_gate')
    nets={b:model(ops,cfg,w,h) for b in ablations}
    estimates=[json.loads(x) for x in (run/'estimates.jsonl').read_text().splitlines()]
    replay_rows=[]
    for i in range(t):
        old=vec['legacy_continuous'][i].transpose(2,0,1);new=vec['learned'][i].transpose(2,0,1)
        fields=dict(old=old,new=new,new_gated=vec['learned_gated'][i].transpose(2,0,1),
            new_direction_old_strength=swap_direction(old,new),
            old_direction_new_strength=swap_direction(new,old),old_with_new_gate=old*gate[i][None])
        states={b:advance(nets[b],v,meta['frame_interval_s']) for b,v in fields.items()}
        for a,b in [('old','legacy_continuous'),('new','learned'),('new_gated','learned_gated')]:
            np.testing.assert_allclose(states[a]['activity'],estimates[i]['branches'][b]['activity'],atol=2e-6,rtol=2e-6)
        replay_rows.append(dict(frame=i,gt_heading_deg=estimates[i]['gt_heading_deg'],branches=states))
    with (out/'attribution_estimates.jsonl').open('x',encoding='utf-8') as f:
        for row in replay_rows:f.write(json.dumps(row,allow_nan=False)+'\n')
    ablation_stats={}
    for b in ablations:
        evaluated=replay_rows[20:];accepted=[r for r in evaluated if r['branches'][b]['bearing_valid']]
        ablation_stats[b]=dict(candidate_mae_deg=float(np.mean([abs(r['branches'][b]['candidate_deg']-r['gt_heading_deg']) for r in evaluated])),
            valid_frames=len(accepted),formal_mae_deg=float(np.mean([abs(r['branches'][b]['alpha_x_deg']-r['gt_heading_deg']) for r in accepted])) if accepted else None)
    settings=dict(source_run=args.run,source_hashes={b:file_sha256(run/meta['files'][b]) for b in BRANCHES},
        analysis_sha256=file_sha256(Path(__file__)),region_rectangles_xyxy_exclusive=REGIONS,
        units='dimensionless normalized evidence; not firing rate or optical flow speed',warmup_frames=20,
        direction_mask=dict(min_vector_strength=.02,min_coherence=.2),
        reference_params=reference.PARAMS,reference_is_ground_truth=False,
        reference_masks='Existing frozen forward/backward, photometric, corner and motion checks from compare_mt_flow_regions.py',
        timing='Report original-index lag0 and fixed known V1 center lag4; no optimized lag; lag4 uses pair i-5,i-4 anchored at i-4 grid',
        uncertainty='Fixed rectangles, no semantic segmentation or moving-object GT; adjacent image flow is an imperfect reference',
        source_equivalence='Three primary frame-held replay activities reproduced to 2e-6')
    dump_json(out/'analysis_config.json',settings);dump_json(out/'reference_checks.json',checks)
    metrics=dict(regions=region_stats,reference=reference_stats,attribution=ablation_stats)
    dump_json(out/'metrics.json',metrics)
    print(json.dumps(metrics,indent=2),flush=True)
    # Scientific plots use a single scale per physical quantity across branches.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from PIL import Image
    centers=np.maximum(np.arange(t)-4,0)
    fig,axes=plt.subplots(2,4,figsize=(16,5.5),layout='constrained')
    maps=[('Old/new angular difference (deg)',np.mean(direction_change[20:],axis=0),'magma',0,180),
          ('Old mean vector strength',mag['legacy_continuous'][20:].mean(axis=0),'viridis',0,.8),
          ('New mean vector strength',mag['learned'][20:].mean(axis=0),'viridis',0,.8),
          ('Gate rejection frequency',(~gate[20:]).mean(axis=0),'magma',0,1),
          ('New / old mean strength',mag['learned'][20:].mean(axis=0)/np.maximum(mag['legacy_continuous'][20:].mean(axis=0),.02),'coolwarm',0,3),
          ('Gated mean vector strength',mag['learned_gated'][20:].mean(axis=0),'viridis',0,.8),
          ('Image-reference eligible frequency',eligible[centers[20:]].mean(axis=0),'viridis',0,1)]
    axes[0,0].imshow(pixels[45],cmap='gray',vmin=0,vmax=255)
    for name,(x0,y0,x1,y1) in REGIONS.items():
        if name=='whole':continue
        axes[0,0].add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='#00dddd',lw=1))
        axes[0,0].text(x0+1,y0+3,name,fontsize=6,color='yellow')
    axes[0,0].set_title('Fixed image rectangles; frame 45')
    for ax,(title,value,cmap,lo,hi) in zip(axes.flat[1:],maps):
        im=ax.imshow(value,cmap=cmap,vmin=lo,vmax=hi);ax.set_title(title,fontsize=10);fig.colorbar(im,ax=ax,shrink=.65)
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('KITTI04 old / learned / gated MT | frames 20-79 | fixed full-field maps')
    fig.savefig(out/'spatial_summary.png',dpi=160);plt.close(fig)
    for frame in (25,49,70):
        fig,axes=plt.subplots(4,8,figsize=(16,5.8),layout='constrained',gridspec_kw={'height_ratios':[1.3,1,1,1]})
        for ax in axes[0]:ax.axis('off')
        axes[0,0].imshow(pixels[frame],cmap='gray');axes[0,0].set_title(f'Input f{frame}',fontsize=8)
        axes[0,1].imshow(pixels[frame-4],cmap='gray');axes[0,1].set_title(f'V1 center f{frame-4}',fontsize=8)
        arrows=['R','UR','U','UL','L','DL','D','DR']
        for j,b in enumerate(BRANCHES):
            for k in range(8):
                im=axes[j+1,k].imshow(activities[b][frame,k],cmap='inferno',vmin=0,vmax=.4)
                axes[j+1,k].set_xticks([]);axes[j+1,k].set_yticks([])
                if j==0:axes[j+1,k].set_title(arrows[k],fontsize=9)
                if k==0:axes[j+1,k].set_ylabel(b,fontsize=8)
        fig.colorbar(im,ax=axes[1:].ravel().tolist(),shrink=.6,label='Dimensionless channel activity (same scale)')
        fig.suptitle(f'KITTI04 eight directions | input frame {frame} | no per-panel rescaling')
        fig.savefig(out/f'eight_directions_f{frame:03d}.png',dpi=160);plt.close(fig)
    # Selected frame with identical arrows and fixed image scale.
    frame=49;fig,axes=plt.subplots(2,3,figsize=(15,5.7),layout='constrained')
    yy,xx=np.mgrid[4:h-3:4,4:w-3:4]
    for ax,b in zip(axes[0],BRANCHES):
        ax.imshow(pixels[frame-4],cmap='gray',vmin=0,vmax=255)
        v=vec[b][frame];norm=mag[b][frame];take=active[b][frame,yy,xx]
        unit=v/np.maximum(norm[...,None],1e-12)
        ax.quiver(xx[take],yy[take],unit[yy,xx,0][take],unit[yy,xx,1][take],color='#00dddd',angles='xy',scale_units='xy',scale=.3,width=.002)
        ax.set_title(b)
    ax=axes[1,0];ax.imshow(pixels[frame-4],cmap='gray');ref=refs[frame-4];norm=np.linalg.norm(ref,axis=-1);unit=ref/np.maximum(norm[...,None],1e-12)
    take=eligible[frame-4,yy,xx];ax.quiver(xx[take],yy[take],unit[yy,xx,0][take],unit[yy,xx,1][take],color='#ffcc00',angles='xy',scale_units='xy',scale=.3,width=.002)
    ax.set_title('Image-flow reference (not GT), fixed lag4')
    axes[1,1].imshow(pixels[frame-4],cmap='gray');axes[1,1].imshow(~gate[frame],cmap='Reds',alpha=(~gate[frame])*.7,vmin=0,vmax=1);axes[1,1].set_title('Red: gate deletes new activity')
    im=axes[1,2].imshow(direction_change[frame],cmap='magma',vmin=0,vmax=180);axes[1,2].set_title('Old/new angular difference');fig.colorbar(im,ax=axes[1,2],shrink=.7)
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('KITTI04 frame49 | arrows show direction only; backdrop is V1 center frame45')
    fig.savefig(out/'direction_overlay_f049.png',dpi=160);plt.close(fig)
    # Short MP4: all 80 frames, direction overlays + strength + deletion mask.
    from PIL import ImageDraw,ImageFont
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16) if Path('C:/Windows/Fonts/arial.ttf').exists() else ImageFont.load_default()
    width,height=1280,360;cm=plt.get_cmap('viridis')
    process=subprocess.Popen([args.ffmpeg,'-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
        '-framerate',str(1/meta['frame_interval_s']),'-i','pipe:0','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'mt_field_comparison.mp4')],stdin=subprocess.PIPE)
    try:
        for i in range(t):
            canvas=Image.new('RGB',(width,height),(15,18,25));draw=ImageDraw.Draw(canvas)
            draw.text((10,5),f'Input frame {i}/79; V1 center {max(i-4,0)}; warmup={i<20}; cyan: direction only; red: deleted by gate',font=font,fill='white')
            for col,b in enumerate(BRANCHES):
                x=col*320;base=Image.fromarray(pixels[max(i-4,0)]).convert('RGB').resize((320,96),Image.Resampling.NEAREST)
                canvas.paste(base,(x,65));draw.text((x+6,40),b,font=font,fill='white')
                for py in range(4,h-3,4):
                    for px in range(4,w-3,4):
                        if active[b][i,py,px]:reference.arrow(draw,x+px*2,65+py*2,vec[b][i,py,px],(0,240,240),length=7)
                image=(cm(np.clip(mag[b][i]/.8,0,1))[...,:3]*255).astype('u1')
                canvas.paste(Image.fromarray(image).resize((320,96),Image.Resampling.NEAREST),(x,210));draw.text((x+5,183),'Vector strength, fixed range 0..0.8',font=font,fill='white')
            image=np.repeat(pixels[max(i-4,0),:,:,None],3,axis=2).copy()
            image[~gate[i]]=(.3*image[~gate[i]]+.7*np.array([255,30,30])).astype('u1')
            canvas.paste(Image.fromarray(image).resize((320,96),Image.Resampling.NEAREST),(960,65));draw.text((966,40),'Gate deletion mask',font=font,fill='white')
            ref=refs[max(i-4,0)];base=Image.fromarray(pixels[max(i-4,0)]).convert('RGB').resize((320,96),Image.Resampling.NEAREST)
            canvas.paste(base,(960,210));draw.text((966,183),'Image reference (not ground truth)',font=font,fill='white')
            for py in range(4,h-3,4):
                for px in range(4,w-3,4):
                    if eligible[max(i-4,0),py,px]:reference.arrow(draw,960+px*2,210+py*2,ref[py,px],(255,210,0),length=7)
            draw.text((10,330),'Same saved V1. Continuous MT evidence, NOT spike rates. Fixed lag4 view; no optimized timing.',font=font,fill='white')
            process.stdin.write(canvas.tobytes())
        process.stdin.close();code=process.wait(timeout=60)
        if code:raise RuntimeError('ffmpeg failed')
    except BaseException:
        process.kill();raise
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',
        parent_run_ids=[run.name],stimulus_ids=[dat.parent.name],input_paths=[str(dat.relative_to(ROOT)),args.run],
        input_sha256=protocol['stimulus_sha256'],notes='Frozen saved MT field audit, image-flow reference not GT; direction/strength/gate attribution; all timings retained.')
    register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
