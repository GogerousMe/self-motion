"""Reproducible image fixtures and sampled V1 features for independent decoding."""
import json
from pathlib import Path
import numpy as np
from .calibration import file_sha256,write_stimulus,inspect_stimulus
from .v1_recording import dump_json,iter_stimulus
from .v1 import MotionEnergyV1
from .readout_pooling import SpatialReadoutPool
from .localization import sample_field

def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def protocol(profile):
    if profile not in ('smoke','full'):raise ValueError('profile must be smoke/full')
    smoke=profile=='smoke'
    return dict(profile=profile,width=32 if smoke else 80,height=32 if smoke else 80,frames=24 if smoke else 40,
        warmup_frames=20,frame_ms=50,feature_center_delay_frames=4,border=7 if smoke else 10,
        samples_per_frame=24 if smoke else 64,radii=[0,2],speeds=[.125,1.] if smoke else [.0625,.125,.25,.5,1.],
        seeds=dict(train=[101] if smoke else [101,102],validation=[201],test=[301]),
        train_directions=list(range(0,360,45)),
        validation_offset=15,test_offset=30,regularizations=[.0001,.01,1.],static_loss_fraction=.25,
        static_validation_quantile=.95,acceptance=dict(direction_mae_deg=22.5,coverage=.95,static_false_motion=.05))

def make_cases(p):
    cases=[]
    for split,seeds in p['seeds'].items():
        directions=p['train_directions']
        if split!='train':directions=sorted(set(directions+[(a+p[split+'_offset'])%360 for a in directions]))
        for seed in seeds:
            for kind in ['texture','dots']:
                for speed in p['speeds']:
                    for angle in directions:
                        cases.append(dict(split=split,seed=seed,kind=kind,moving=True,speed_px_frame=speed,angle_deg=angle,photometric='steady'))
                for photo in ['steady','contrast','brightness']:
                    cases.append(dict(split=split,seed=seed,kind=kind,moving=False,speed_px_frame=0.,angle_deg=None,photometric=photo))
    for i,c in enumerate(cases):
        c.update(index=i,id=f'c{i:04d}_{c["split"]}_{c["kind"]}')
    return cases

def render_case(p,c):
    """Larger source plane prevents wrap seams; point motion is analytical."""
    w,h,n=p['width'],p['height'],p['frames'];margin=n+12
    rng=np.random.default_rng(np.random.SeedSequence([c['seed'],0 if c['kind']=='texture' else 1]))
    shape=(h+2*margin,w+2*margin)
    y,x=np.indices((h,w));theta=np.radians(c['angle_deg'] or 0)
    displacement=np.array([np.cos(theta),np.sin(theta)])*c['speed_px_frame']
    if c['kind']=='texture':
        texture=rng.uniform(20,235,size=shape)
        for _ in range(2):
            texture=(np.roll(texture,1,0)+2*texture+np.roll(texture,-1,0))/4
            texture=(np.roll(texture,1,1)+2*texture+np.roll(texture,-1,1))/4
        texture=np.clip(127.5+(texture-127.5)*2.5,0,255)
    else:
        points=rng.uniform([0,0],[shape[1],shape[0]],size=(int(np.prod(shape)*.025),2))
        offsets=np.arange(-3,4);oy,ox=np.meshgrid(offsets,offsets,indexing='ij')
    images=[];masks=[]
    interior=(x>=p['border'])&(x<w-p['border'])&(y>=p['border'])&(y<h-p['border'])
    for t in range(n):
        dx,dy=displacement*t
        if c['kind']=='texture':
            positions=np.column_stack(((x+margin-dx).ravel(),(y+margin-dy).ravel()))
            image=sample_field(texture,positions).reshape(h,w)
            # Input-only support rule, independent of model predictions.
            gy,gx=np.gradient(image);energy=gx*gx+gy*gy
            support=energy>4
        else:
            centers=points-[margin,margin]+[dx,dy]
            centers=centers[(centers[:,0]>-4)&(centers[:,0]<w+4)&(centers[:,1]>-4)&(centers[:,1]<h+4)]
            xx=np.floor(centers[:,0]).astype(int)[:,None,None]+ox
            yy=np.floor(centers[:,1]).astype(int)[:,None,None]+oy
            value=180*np.exp(-((xx-centers[:,0,None,None])**2+(yy-centers[:,1,None,None])**2)/(2*1.1**2))
            valid=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
            signal=np.zeros((h,w));np.add.at(signal,(yy[valid],xx[valid]),value[valid])
            image=np.minimum(20+signal,255);support=signal>=8
        if c['photometric']=='contrast':image=127.5+(image-127.5)*(1+.25*np.sin(2*np.pi*t/16))
        if c['photometric']=='brightness':image=image+20*np.sin(2*np.pi*t/16)
        images.append(np.clip(np.floor(image+.5),0,255).astype(np.uint8))
        masks.append(interior&(support if c['moving'] else True))
    return np.stack(images),np.stack(masks),displacement

def prepare_suite(folder,p,progress_every=0):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);cases=make_cases(p)
    for c in cases:
        images,masks,displacement=render_case(p,c);dat=folder/(c['id']+'.dat')
        write_stimulus(dat,p['width'],p['height'],(image.tobytes() for image in images))
        info=inspect_stimulus(dat);assert info['frames']==p['frames']
        maskfile=folder/(c['id']+'.masks.npz');np.savez_compressed(maskfile,eligible=masks)
        truthfile=folder/(c['id']+'.truth.jsonl')
        rows=[dict(frame=f,input_timestamp_s=f*p['frame_ms']/1000,
                   displacement_to_current_px=displacement.tolist() if f else None,moving=c['moving']) for f in range(p['frames'])]
        truthfile.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
        difference=np.diff(images.astype(np.float64),axis=0)
        changed=float((difference!=0).mean());rms=float(np.sqrt((difference*difference).mean()))
        if c['moving'] and changed==0:raise ValueError('motion produced identical quantized frames')
        if not c['moving'] and c['photometric']=='steady' and changed!=0:raise ValueError('static renderer changed frames')
        c.update(stimulus=dat.name,stimulus_sha256=file_sha256(dat),masks=maskfile.name,masks_sha256=file_sha256(maskfile),
            truth=truthfile.name,truth_sha256=file_sha256(truthfile),displacement_px=displacement.tolist(),
            changed_pixel_fraction=changed,frame_difference_rms=rms,scene_id=f'{c["kind"]}_s{c["seed"]:04d}')
        dump_json(dat.with_suffix('.dat.json'),dict(schema='v1mt-readout-stimulus-v1',**p,**c,channels=1,coordinates='x-right_y-down'))
        if progress_every and (c['index']%progress_every==0 or c['index']==len(cases)-1):
            print(f'[stimuli] {c["index"]+1}/{len(cases)} cases',flush=True)
    manifest=dict(schema='v1mt-readout-calibration-v1',id=folder.name,protocol=p,cases=cases,
        reset='Reset V1 per case; do not concatenate cases without resets.',
        timing='Feature at processed frame f uses support mask at f-4; output available at (f+1)*dt. Constant direction targets, no future frames.')
    dump_json(folder/'manifest.json',manifest);return manifest

def verify_suite(manifest_path):
    manifest_path=Path(manifest_path);m=load(manifest_path);p=m['protocol'];folder=manifest_path.parent
    if m['schema']!='v1mt-readout-calibration-v1':raise ValueError('unsupported calibration bundle')
    seeds={split:set(p['seeds'][split]) for split in ('train','validation','test')}
    if any(seeds[a]&seeds[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):raise ValueError('scene seed leakage')
    for c in m['cases']:
        for name in ['stimulus','masks','truth']:
            if file_sha256(folder/c[name])!=c[name+'_sha256']:raise ValueError(f'{c["id"]} checksum mismatch: {name}')
        info=inspect_stimulus(folder/c['stimulus'])
        if (info['width'],info['height'],info['frames'])!=(p['width'],p['height'],p['frames']):raise ValueError('stimulus geometry mismatch')
        with np.load(folder/c['masks']) as a:
            if a['eligible'].shape!=(p['frames'],p['height'],p['width']):raise ValueError('support shape mismatch')
    return m

def extract_features(manifest_path,output,backend,device,progress_every=10):
    manifest_path=Path(manifest_path).resolve();m=verify_suite(manifest_path);p=m['protocol'];folder=manifest_path.parent
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    names=['x_r0.f32','x_r2.f32','targets.f32','case_ids.i32','frame_xy_center.i32']
    streams={name:(output/name).open('xb') for name in names};count=0;case_rows=[]
    try:
        model=MotionEnergyV1(p['width'],p['height'],p['frame_ms']/1000,backend,device);op=model.ops
        pool=SpatialReadoutPool(op,p['width'],p['height'],2)
        for c in m['cases']:
            model.reset();start=count
            with np.load(folder/c['masks']) as a:masks=a['eligible']
            for frame,pixels in iter_stimulus(folder/c['stimulus']):
                rates=model.step(pixels,frame*p['frame_ms']/1000)
                if frame<p['warmup_frames']:continue
                center=frame-p['feature_center_delay_frames'];yy,xx=np.nonzero(masks[center])
                rng=np.random.default_rng(np.random.SeedSequence([c['index'],frame,877]))
                choose=rng.choice(len(xx),min(p['samples_per_frame'],len(xx)),replace=False)
                xx,yy=xx[choose],yy[choose];n=len(xx)
                if not n:continue
                summed=rates.sum(dim=0) if op.torch else rates.sum(axis=0)
                for radius,values in [(0,summed),(2,pool(summed))]:
                    if op.torch:
                        tx=op.torch.as_tensor(xx,device=op.device);ty=op.torch.as_tensor(yy,device=op.device)
                        values=op.host(values[:,ty,tx]).T
                    else:values=values[:,yy,xx].T
                    if not np.isfinite(values).all():raise ValueError('nonfinite V1 features')
                    streams[f'x_r{radius}.f32'].write(np.asarray(values,dtype='<f4').tobytes())
                theta=np.radians(c['angle_deg'] or 0);target=np.array([np.cos(theta),np.sin(theta)]) if c['moving'] else np.zeros(2)
                streams['targets.f32'].write(np.broadcast_to(target,(n,2)).astype('<f4').tobytes())
                streams['case_ids.i32'].write(np.full(n,c['index'],dtype='<i4').tobytes())
                index=np.column_stack((np.full(n,frame),xx,yy,np.full(n,center))).astype('<i4')
                streams['frame_xy_center.i32'].write(index.tobytes());count+=n
            if count==start:raise ValueError('case has no eligible samples')
            case_rows.append(dict(case_index=c['index'],start=start,stop=count))
            if c['index']%progress_every==0 or c['index']==len(m['cases'])-1:print(f'[features] {c["index"]+1}/{len(m["cases"])} cases; {count} samples',flush=True)
    finally:
        for stream in streams.values():stream.close()
    metadata=dict(schema='v1mt-sampled-features-v1',complete=True,samples=count,features=28,manifest=str(manifest_path),manifest_sha256=file_sha256(manifest_path),
        protocol=p,cases=m['cases'],case_rows=case_rows,backend=backend,device=device,v1_provenance=model.provenance(),
        source_hashes={name:file_sha256(Path(__file__).parent/name) for name in ['v1.py','readout_calibration.py','readout_pooling.py']},
        execution=dict(numpy_version=np.__version__,torch_version=op.torch.__version__ if op.torch else None,
            cuda_version=op.torch.version.cuda if op.torch else None,
            gpu_name=op.torch.cuda.get_device_name(op.device) if op.torch and op.device.startswith('cuda') else None),
        layouts={'x_r0.f32':[count,28],'x_r2.f32':[count,28],'targets.f32':[count,2],'case_ids.i32':[count],'frame_xy_center.i32':[count,4]},
        index_columns=['processed_frame','x','y','feature_center_frame'],units='x: V1 Hz summed over scales; targets: unit direction evidence',
        file_hashes={name:file_sha256(output/name) for name in names})
    dump_json(output/'metadata.json',metadata);return metadata

def open_features(folder):
    folder=Path(folder);m=load(folder/'metadata.json')
    if not m.get('complete') or m['schema']!='v1mt-sampled-features-v1':raise ValueError('complete feature store required')
    arrays={}
    for name,shape in m['layouts'].items():
        if file_sha256(folder/name)!=m['file_hashes'][name]:raise ValueError('feature checksum mismatch')
        arrays[name]=np.memmap(folder/name,mode='r',dtype='<i4' if name.endswith('.i32') else '<f4',shape=tuple(shape))
    return m,arrays
