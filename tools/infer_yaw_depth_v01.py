"""Portable image-only depth probe. No poses, labels, reference depths or V1 inputs."""
import argparse
import hashlib
import sys
import time
from pathlib import Path
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def select(images,p,backend):
    # Response p is centered four frames in the past. No future input.
    t = p-4
    if not 20<=t<=27 or images.shape!=(32,48,160):
        raise ValueError('unexpected source frame')
    start = t-4 if backend=='pi3mos' else t
    return np.repeat(images[start:t+1,:,:,None],3,axis=-1)


def make_model(args):
    import torch
    sys.path.insert(0,str(args.repo.resolve()))
    if args.backend=='pi3mos':
        from pi3.models.pi3 import Pi3
        from pi3.utils.basic import preprocess_tensor_for_pi3
        from safetensors.torch import load_file
        net = Pi3()
        net.load_state_dict(load_file(str(args.weights),device='cpu'),strict=True)
        net = net.eval().to(args.device)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        def predict(rgb):
            frames = [preprocess_tensor_for_pi3(torch.from_numpy(im).permute(2,0,1)) for im in rgb]
            with torch.autocast('cuda',dtype=dtype):
                out = net(torch.stack(frames)[None].to(args.device))
            depth = out['local_points'][0,-1,:,:,2].float()
            return torch.nn.functional.interpolate(depth[None,None],(48,160),mode='bilinear',align_corners=False)[0,0]
    else:
        # DROID-W's Metric3D preprocessing and inference function. Require a
        # local Metric3D checkout so no remote Python is fetched at runtime.
        from src.utils.mono_priors.metric_depth_estimators import predict_metric_depth
        cfg = dict(device=args.device,mono_prior=dict(depth=args.variant),cam=dict(fx=92.02946662902832))
        net = torch.hub.load(str(args.metric_repo.resolve()),args.variant,source='local',pretrain=False)
        state = torch.load(args.weights,map_location='cpu',weights_only=True)
        net.load_state_dict(state.get('model_state_dict',state),strict=True)
        net = net.eval().to(args.device)
        def predict(rgb):
            x = torch.from_numpy(rgb).permute(0,3,1,2).float().to(args.device)/255.
            return predict_metric_depth(net,0,x,cfg,args.device,save_depth=False).reshape(48,160)
    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('images',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--backend',choices=['pi3mos','droid_metric'],required=True)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--metric-repo',type=Path)
    parser.add_argument('--variant',choices=['metric3d_vit_small','metric3d_vit_large','metric3d_vit_giant2'],default='metric3d_vit_small')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.weights.is_file() or not args.repo.is_dir():
        parser.error('missing official checkout or weights')
    if args.backend=='pi3mos' and args.device!='cuda':
        parser.error('Pi3MOS path requires CUDA')
    if args.backend=='droid_metric' and not args.metric_repo:
        parser.error('--metric-repo is required')
    import torch
    with np.load(args.images,allow_pickle=False) as pack:
        images = pack['images']
        xy = pack['xy']
        frames = pack['source_frames']
    np.testing.assert_array_equal(frames,np.arange(20,28))
    assert images.shape==(108,32,48,160) and images.dtype==np.uint8
    predict = make_model(args)
    gpu = args.device=='cuda'
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    depths,times = [],[]
    with torch.inference_mode():
        for idx,seq in enumerate(images[:1] if args.smoke else images):
            for f in frames:
                if gpu:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                depth = predict(select(seq,int(f)+4,args.backend)).float().cpu().numpy()
                if depth.shape!=(48,160):
                    raise ValueError('bad depth dimensions')
                depths.append(depth)
                times.append(time.perf_counter()-start)
            print(idx+1,flush=True)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream,depths=np.stack(depths),seconds=times,xy=xy,
            frame=np.tile(frames,len(depths)//8),sequence=np.repeat(np.arange(len(depths)//8),8),
            backend=args.backend,variant=args.variant if args.backend=='droid_metric' else 'pi3mos',
            input_sha256=sha(args.images),weight_sha256=sha(args.weights),device=args.device,
            torch_version=str(torch.__version__),peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else 0)


if __name__=='__main__':
    main()
