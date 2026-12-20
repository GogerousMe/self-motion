"""Portable image-only AirSim Pi3 runner. Results do not include reference data."""
import argparse,time,sys,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--check-inputs',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/'image_manifest.json').read_text())
    src=root/'airsim_images.npz'
    for name,h in manifest['sha256'].items():
        if sha(root/name)!=h: raise ValueError('hash mismatch '+name)
    with np.load(src,allow_pickle=False) as f:
        if f['rgb'].shape!=(6,100,192,640,3) or f['rgb'].dtype!=np.uint8:
            raise ValueError('unexpected image layout')
        np.testing.assert_array_equal(f['source_frames'],np.arange(100))
        images=f['rgb']
    print('Image checks passed, 6 x 100 RGB frames',flush=True)
    if args.check_inputs: return
    if not args.repo or not args.weights: parser.error('--repo and --weights required')
    if not args.weights.is_file(): raise FileNotFoundError(args.weights)
    import torch
    sys.path.insert(0,str(args.repo.resolve()))
    from pi3.models.pi3 import Pi3
    from pi3.utils.basic import preprocess_tensor_for_pi3
    from safetensors.torch import load_file
    dst=root/('airsim_pi3_smoke.npz' if args.smoke else 'airsim_pi3_results.npz')
    if dst.exists(): raise FileExistsError(dst)
    net=Pi3()
    net.load_state_dict(load_file(str(args.weights),device='cpu'),strict=True)
    net=net.eval().to('cuda')
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    keys,depths,seconds,shapes,raw_shapes=[],[],[],[],[]
    with torch.inference_mode():
        for case in range(6):
            for p in ([24] if args.smoke else range(20,100)):
                t=p-4
                frames=[preprocess_tensor_for_pi3(torch.from_numpy(im.copy()).permute(2,0,1))
                        for im in images[case,t-4:t+1]]
                torch.cuda.synchronize()
                start=time.perf_counter()
                with torch.autocast('cuda',dtype=dtype):
                    result=net(torch.stack(frames)[None].to('cuda'))
                d=result['local_points'][0,-1,:,:,2].float()
                raw_shapes.append(list(d.shape))
                d=torch.nn.functional.interpolate(d[None,None],(48,160),mode='bilinear',align_corners=False)[0,0]
                d=d.cpu().numpy()
                torch.cuda.synchronize()
                keys.append([case,p,t,*range(t-4,t+1)])
                depths.append(d)
                shapes.append(list(frames[0].shape))
                seconds.append(time.perf_counter()-start)
            print(manifest['cases'][case],len(keys),'windows complete',flush=True)
    with dst.open('xb') as f:
        np.savez_compressed(f,rows=np.array(keys),depth=np.array(depths),seconds=seconds,
            input_sha256=sha(src),weights_sha256=sha(args.weights),cases=np.array(manifest['cases']),
            preprocessed_shape=shapes,raw_depth_shape=raw_shapes,torch_version=str(torch.__version__),
            gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated(),
            repo=str(args.repo.resolve()),runner_sha256=sha(__file__))
    print(dst,sha(dst),flush=True)

if __name__=='__main__': main()
