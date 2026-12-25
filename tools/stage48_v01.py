"""Stage 4.8 offline continuous RGB inference. Run the zipapp from mstd/code."""
import os,sys,subprocess,zipfile,json,io,time,hashlib,argparse
from pathlib import Path
from continuous_air_common_v01 import artifact,stamp,sha,dump

DATA='20261223_174555_116936__road090_continuous__v01'
CAP='20261223_133615_649395__road090_continuous_640x192_f002685__airsim_rpc__r01'
RUN='20261223_174143_843719__continuous_160x48_f002685__py_rate_cpu__r01'
HASH='f15f14cb6632af21077ca880edea4c9f663bc8097a34cbbfe47f5828d1932985'
RESULT='d0ab0c2301afa1f9d80f4b719062b307226c0524c71e73c4517366285c6a9763'
FX=92.02946662902832*4
MODELS={
    'metric3d':'94b0d504fc4692ba8da2e23f7bf8b1329c0ca8401d52296487bfec9630c27404',
    'depthpro':'4583d4d2c329a6096ef25f163b879f1bee4f7f31561ce63d5c5763fcbf13e613',
    'da3':'43179d3555ccef0527c71d7d1bdd0225f1ab2d7df2d2804ac662599a56195cd5',
    'pi3':'81d6ffa291eff5afa71bf8c7a45d455ea25d63e85a430b1f219344e401398f4a'}
CASES=('static','straight_5','straight_10','straight_20','straight_30','turn_0_left','turn_0_right',
       'turn_10_left','turn_10_right','turn_30_left','turn_30_right','start_stop','switch')
LENGTHS=(193,)*11+(321,241)
ROWS=[(i,j) for i,n in enumerate(LENGTHS) for j in range(16,n-16)]
SMOKE=[(i,n//2) for i,n in enumerate(LENGTHS)]
SCALE=12.08914723525431


def read_rgb(archive,i,j,pi):
    import numpy as np
    from PIL import Image
    def frame(t):
        path=f'{CAP}/{CASES[i]}/frames/f{t:06d}/scene.png'
        with Image.open(io.BytesIO(archive.read(path))) as im:
            if im.size!=(640,192):
                raise ValueError(path)
            return np.array(im.convert('RGB'))
    if not 16<=j<LENGTHS[i]-16:
        raise ValueError((i,j))
    return [frame(t) for t in range(j-16,j+1,4)] if pi else frame(j)


def environment(model,base):
    if model=='pi3':
        repo=base/'Pi3MOS-SLAM-main'
        weight=repo/'checkpoints/model.safetensors'
        if sha(weight)!='3a44be5ba52912e590b8669928c84500b8c9fca4760a551062f8f973486c735f':
            raise ValueError(weight)
        return repo,['-n','mstd_pi3']
    work=base/'airsim_metric_v02/work'/model
    marker={'da3':'src/depth_anything_3/api.py','depthpro':'src/depth_pro/depth_pro.py',
            'metric3d':'hubconf.py'}[model]
    matches=[p for p in (work/'source').rglob(Path(marker).name) if p.as_posix().endswith('/'+marker)]
    if len(matches)!=1 or not (work/'env/bin/python').is_file():
        raise FileNotFoundError((work,matches))
    repo=matches[0].parents[len(Path(marker).parts)-1]
    if model=='metric3d':
        home=base/'weights/metric3d'
        ck=home/'hub/checkpoints/metric_depth_vit_large_800k.pth'
        if sha(ck)!='15328ffc42b528b95f188687418f6f03b3f123eb34ccdbd686c112abbea6d972':
            raise ValueError(ck)
        os.environ['TORCH_HOME']=str(home)
    if model=='da3':
        for name in ('config.json','model.safetensors'):
            p=base/'weights/DA3METRIC-LARGE'/name
            if not p.is_file():
                raise FileNotFoundError(p)
    if model=='depthpro' and not (repo/'checkpoints/depth_pro.pt').is_file():
        raise FileNotFoundError(repo/'checkpoints/depth_pro.pt')
    return repo,['-p',str(work/'env')]


def worker(model_name,stage,root,base):
    import numpy as np
    from PIL import Image
    source=root/'exports'/DATA/'capture.zip'
    app=Path(sys.argv[0]).resolve()
    if sha(source)!=HASH:
        raise ValueError('capture.zip SHA256 mismatch')
    sys.path.insert(0,str(Path.cwd()))
    import torch
    import torch.nn.functional as F
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if model_name=='pi3':
        repo = base/'Pi3MOS-SLAM-main'
        sys.path.insert(0,str(repo))
        from pi3.models.pi3 import Pi3
        from pi3.utils.basic import preprocess_tensor_for_pi3
        from safetensors.torch import load_file
        model_id='pi3'
        model=Pi3()
        weight=repo/'checkpoints/model.safetensors'
        model.load_state_dict(load_file(str(weight),device='cpu'),strict=True)
        model.eval().cuda()
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        def infer(rgb):
            frames=[preprocess_tensor_for_pi3(torch.from_numpy(im.copy()).permute(2,0,1)) for im in rgb]
            with torch.autocast('cuda',dtype=dtype):
                result=model(torch.stack(frames)[None].cuda())
            return result['local_points'][0,-1,:,:,2].float()
    elif model_name=='da3':
        from depth_anything_3.api import DepthAnything3
        model_id = 'depth-anything/DA3METRIC-LARGE'
        model = DepthAnything3.from_pretrained(str(base/'weights/DA3METRIC-LARGE')).to('cuda').eval()
        def infer(rgb):
            # Both 560 and 168 are multiples of 14, preserving the camera aspect.
            image = Image.fromarray(rgb).resize((560,168),Image.Resampling.BILINEAR)
            output = model.inference([image],process_res=560,process_res_method='upper_bound_resize')
            if output.depth.shape!=(1,168,560):
                raise ValueError('unexpected DA3 geometry')
            return torch.as_tensor(output.depth[0],dtype=torch.float32)*(FX*560/640/300)
    elif model_name=='depthpro':
        import depth_pro
        model_id = 'apple/ml-depth-pro'
        model,transform = depth_pro.create_model_and_transforms(device=torch.device('cuda'))
        model.eval()
        focal = torch.tensor([FX],device='cuda')
        def infer(rgb):
            output = model.infer(transform(Image.fromarray(rgb)),f_px=focal)
            if tuple(output['depth'].shape)!=(192,640):
                raise ValueError('unexpected Depth Pro geometry')
            return output['depth'].float()
    else:
        import cv2
        model_id = 'Metric3D-v2/ViT-Large'
        model = torch.hub.load(str(Path.cwd()),'metric3d_vit_large',source='local',
                               pretrain=True).to('cuda').eval()
        mean = torch.tensor([123.675,116.28,103.53])[:,None,None]
        std = torch.tensor([58.395,57.12,57.375])[:,None,None]
        def infer(rgb):
            scale = 1064/640
            h = int(192*scale)
            top = (616-h)//2
            resized = cv2.resize(rgb,(1064,h),interpolation=cv2.INTER_LINEAR)
            image = (torch.from_numpy(resized).permute(2,0,1).float()-mean)/std
            image = F.pad(image,(0,0,top,616-h-top))[None].cuda()
            z = model.inference({'input':image})[0].squeeze()
            if tuple(z.shape)!=(616,1064):
                raise ValueError('unexpected Metric3D geometry')
            z = z[top:top+h,:].float()
            return (z*(FX*scale/1000)).clamp(0,300)
    fingerprint = hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        fingerprint.update(name.encode())
        fingerprint.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())

    state=fingerprint.hexdigest()
    if state!=MODELS[model_name]:
        raise ValueError(('stage3 weight mismatch',model_name,state))
    pi=model_name=='pi3'
    out=root/'exports'/f'{stamp()}__stage48_{model_name}_{stage}__v01'
    inputs={source.relative_to(root).as_posix():HASH,app.relative_to(root).as_posix():sha(app)}
    with artifact(out,'export',[CAP,RUN],inputs,f'stage48 {stage} {model_name}, image-only CUDA'), \
            zipfile.ZipFile(source) as archive, torch.inference_mode():
        info=dict(model=model_id,state_sha256=state,runner_sha256=sha(app),capture_sha256=HASH,
                  fx_px=FX,cases=CASES,unit='relative' if pi else 'm',gpu=torch.cuda.get_device_name(),
                  torch_version=str(torch.__version__),history_ms=104 if pi else 0)
        def run(label,rows):
            depth=[]
            seconds=[]
            for i,j in rows:
                rgb=read_rgb(archive,i,j,pi)
                torch.cuda.synchronize()
                start=time.perf_counter()
                z=infer(rgb)
                z=F.interpolate(z[None,None],(48,160),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
                torch.cuda.synchronize()
                seconds.append(time.perf_counter()-start)
                if not np.isfinite(z).all() or (z<=0).any():
                    raise ValueError((CASES[i],j,'invalid depth'))
                depth.append(z)
                if len(depth)%50==0 or len(depth)==len(rows):
                    print(model_name,label,len(depth),'/',len(rows),flush=True)
            depth=np.stack(depth)
            with (out/(label+'.npz')).open('xb') as f:
                np.savez_compressed(f,**info,rows=rows,depth=depth,seconds=seconds,
                                    peak_bytes=torch.cuda.max_memory_allocated())
            return depth
        trial=run('smoke',SMOKE)
        if stage=='full':
            full=run('full',ROWS)
            repeated=full[[ROWS.index(r) for r in SMOKE]]
            print('Smoke/full max difference',abs(repeated-trial).max())
            np.testing.assert_allclose(repeated,trial,rtol=1e-4,atol=1e-5)
    print('RETURN',out,flush=True)


def main():
    if sys.argv[1:2]==['_worker']:
        _,_,name,stage,repo,base=sys.argv
        root=Path.cwd()
        sys.argv[0]=str(Path(sys.argv[0]).resolve())
        os.chdir(repo)
        worker(name,stage,root,Path(base))
        return
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['check','smoke','full'])
    parser.add_argument('models',nargs='+',choices=list(MODELS))
    args=parser.parse_args()
    root=Path.cwd()
    app=Path(sys.argv[0]).resolve()
    base=root.parents[1]
    source=root/'exports'/DATA/'capture.zip'
    if not (root/'experiments/registry.csv').is_file() or app.parent!=root/'exports':
        raise ValueError('Run from mstd/code with zip in exports/')
    if sha(source)!=HASH:
        raise ValueError(source)
    print('CAPTURE_OK',source,len(ROWS),'centers')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1')
    for model in args.models:
        repo,env=environment(model,base)
        print(model,repo,env,flush=True)
        cmd=[os.environ.get('CONDA_EXE') or 'conda','run','--no-capture-output',*env,'python','-B','-u']
        if args.stage=='check':
            cmd+=['-c',"import torch;print(torch.__version__,torch.cuda.get_device_name())"]
        else:
            cmd+=[str(app),'_worker',model,args.stage,str(repo),str(base)]
        subprocess.run(cmd,check=True)
    print('DONE',args.stage,*args.models)


if __name__=='__main__':
    main()
