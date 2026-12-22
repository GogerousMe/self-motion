"""Run from the model source directory. No motion or reference inputs."""
import argparse, hashlib, time, sys, json, io, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
FX=92.02946662902832*4

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=['da3','depthpro','metric3d','pi3'])
    parser.add_argument('stage',choices=['check','smoke','full'])
    args=parser.parse_args()
    meta=json.loads((HERE/'manifest.json').read_text())
    path=HERE/'rgb.zip'
    if sha(path)!=meta['rgb'] or sha(__file__)!=meta['runner']:
        raise ValueError('input or runner mismatch')
    archive=zipfile.ZipFile(path)
    def read(c,i):
        with Image.open(io.BytesIO(archive.read(f'{c}/{i}.png'))) as im:
            if im.size!=(640,192):
                raise ValueError(im.size)
            return np.array(im.convert('RGB'))
    windows=meta['windows']
    smoke=[0,1,3,4,213,215]
    rows=[(c,int(ms)) for c in range(216) for ms in (windows if args.model=='pi3' else ['0'])]
    if args.stage=='check':
        for c,i in (map(int,n[:-4].split('/')) for n in archive.namelist()):
            read(c,i)
        print(len(rows),'predictions planned')
        return
    if args.stage=='smoke':
        rows=[r for r in rows if r[0] in smoke]
    dst=HERE/(args.model+'_'+args.stage+'.npz')
    trial=HERE/(args.model+'_smoke.npz')
    if dst.exists():
        raise FileExistsError(dst)
    if args.stage=='full' and not trial.exists():
        raise FileNotFoundError(trial)
    import torch
    import torch.nn.functional as F
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if args.model=='pi3':
        repo = HERE.parent.parent/'Pi3MOS-SLAM-main'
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
    elif args.model=='da3':
        from depth_anything_3.api import DepthAnything3
        model_id = 'depth-anything/DA3METRIC-LARGE'
        model = DepthAnything3.from_pretrained(str(HERE.parent.parent/'weights/DA3METRIC-LARGE')).to('cuda').eval()
        def infer(rgb):
            # Both 560 and 168 are multiples of 14, preserving the camera aspect.
            image = Image.fromarray(rgb).resize((560,168),Image.Resampling.BILINEAR)
            output = model.inference([image],process_res=560,process_res_method='upper_bound_resize')
            if output.depth.shape!=(1,168,560):
                raise ValueError('unexpected DA3 geometry')
            return torch.as_tensor(output.depth[0],dtype=torch.float32)*(FX*560/640/300)
    elif args.model=='depthpro':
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

    identity=dict(model=model_id,input_sha256=meta['rgb'],runner_sha256=meta['runner'],
                  state_sha256=fingerprint.hexdigest(),fx_px=FX,manifest_sha256=sha(HERE/'manifest.json'))
    if args.model=='pi3':
        identity['weights_sha256']=sha(weight)
    if args.stage=='full':
        trial=np.load(trial,allow_pickle=False)
        for key,value in identity.items():
            np.testing.assert_equal(trial[key].item(),value)
    depth,seconds=[],[]
    with torch.inference_mode():
        for c,ms in rows:
            rgb=[read(c,i) for i in windows[str(ms)]] if ms else read(c,8)
            torch.cuda.synchronize()
            start=time.perf_counter()
            z=infer(rgb)
            z=F.interpolate(z[None,None],(48,160),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
            seconds.append(time.perf_counter()-start)
            if not np.isfinite(z).all() or (z<=0).any():
                raise ValueError((c,ms,'invalid depth'))
            depth.append(z)
            if len(depth)%18==0:
                print(len(depth),len(rows),flush=True)
    depth=np.stack(depth)
    if args.stage=='full':
        idx=[j for j,r in enumerate(rows) if r[0] in smoke]
        np.testing.assert_array_equal(np.array(rows)[idx],trial['rows'])
        print('Smoke/full max difference',abs(depth[idx]-trial['depth']).max())
    with dst.open('xb') as f:
        np.savez_compressed(f,**identity,rows=rows,depth=depth,seconds=seconds,
            unit='relative' if args.model=='pi3' else 'm',gpu=torch.cuda.get_device_name(),
            peak_bytes=torch.cuda.max_memory_allocated(),torch_version=str(torch.__version__))
    print(dst,sha(dst))


if __name__=='__main__':
    main()
