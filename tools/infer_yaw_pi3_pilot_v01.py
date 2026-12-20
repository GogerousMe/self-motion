"""Run in the same Pi3 environment as infer_yaw_depth_v01.py."""
import argparse
import time
from pathlib import Path
import numpy as np
from infer_yaw_depth_v01 import make_model, sha


def windows(smoke=False):
    for width in (160, 320, 640):
        for stride in (1, 2, 4):
            for scene in range(1 if smoke else 8):
                for t in range(20, 21 if smoke else 28):
                    yield width, stride, scene, t, np.arange(t-4*stride, t+1, stride)


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.backend, args.device = 'pi3mos', 'cuda'
    root = Path(__file__).resolve().parent
    src = root/'pilot_inputs.npz'
    dst = root/('pi3_pilot_smoke.npz' if args.smoke else 'pi3_pilot_results.npz')
    if dst.exists():
        raise FileExistsError(dst)
    if sha(src) != (root/'inputs.sha256').read_text().strip():
        raise ValueError('Input hash mismatch')
    predict = make_model(args)
    from pi3.utils.basic import preprocess_tensor_for_pi3
    rows, maps, elapsed, shapes = [], [], [], []
    with np.load(src, allow_pickle=False) as data, torch.inference_mode():
        current = None
        for w, d, s, t, idx in windows(args.smoke):
            if current != w:
                images = data[f'w{w}']
                current = w
                shape = tuple(preprocess_tensor_for_pi3(torch.from_numpy(
                    np.repeat(images[0,0,:,:,None], 3, axis=-1)).permute(2,0,1)).shape)
                print('input width', w, 'preprocessed', shape, flush=True)
            rgb = np.repeat(images[s, idx, :, :, None], 3, axis=-1)
            start = time.perf_counter()
            depth = predict(rgb).float().cpu().numpy()
            elapsed.append(time.perf_counter()-start)
            if depth.shape != (48,160):
                raise ValueError(depth.shape)
            rows.append([w,d,s,t,*idx])
            maps.append(depth)
            shapes.append(shape)
            if len(rows)%64 == 0:
                print(len(rows), 'windows complete', flush=True)
    with dst.open('xb') as f:
        np.savez_compressed(f, rows=np.asarray(rows), depth=np.stack(maps),
                            input_sha256=sha(src), weights_sha256=sha(args.weights),
                            preprocessed_shape=shapes, seconds=elapsed,
                            peak_bytes=torch.cuda.max_memory_allocated(),
                            gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    print(dst, len(rows), sha(dst))


if __name__ == '__main__':
    main()
