"""Portable image-only runner. Run in the selected model's own environment."""
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np

IMAGE_HASH = 'd4494702cdec7166cd0c70acfb34f62ca5182562868496b28fd19af57149e58c'
FX = 92.02946662902832 * 4


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('images',type=Path)
    parser.add_argument('--model',choices=['da3','depthpro','metric3d'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if sha(args.images)!=IMAGE_HASH:
        raise ValueError('expected original road090 image archive')
    with np.load(args.images,allow_pickle=False) as data:
        images = data['rgb']
        np.testing.assert_array_equal(data['source_frames'],np.arange(100))
    if images.shape!=(6,100,192,640,3) or images.dtype!=np.uint8:
        raise ValueError('unexpected image layout')
    if args.check:
        print('Verified 600 frames and input hash')
        return
    if not args.model or not args.output:
        parser.error('provide --model and --output')
    if args.output.exists():
        raise FileExistsError(args.output)
    import torch
    import torch.nn.functional as F
    from PIL import Image
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if args.model=='da3':
        from depth_anything_3.api import DepthAnything3
        model_id = 'depth-anything/DA3METRIC-LARGE'
        model = DepthAnything3.from_pretrained(model_id).to('cuda').eval()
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
    rows,depth,seconds = [],[],[]
    with torch.inference_mode():
        for case in range(6):
            for t in ([20] if args.smoke else range(16,96)):
                torch.cuda.synchronize()
                start = time.perf_counter()
                z = infer(images[case,t].copy())
                z = F.interpolate(z[None,None],(48,160),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
                torch.cuda.synchronize()
                if not np.isfinite(z).all() or np.any(z<=0):
                    raise ValueError(f'nonpositive or nonfinite depth at case {case}, frame {t}')
                seconds.append(time.perf_counter()-start)
                rows.append((case,t+4,t))
                depth.append(z)
            print(case,len(rows),flush=True)
    with args.output.open('xb') as handle:
        np.savez_compressed(handle,rows=rows,depth_m=depth,seconds=seconds,model=model_id,
            state_sha256=fingerprint.hexdigest(),runner_sha256=sha(Path(__file__)),input_sha256=IMAGE_HASH,
            fx_px=FX,gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
            peak_bytes=torch.cuda.max_memory_allocated())


if __name__=='__main__':
    main()
