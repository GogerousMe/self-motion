#!/usr/bin/env bash
# Read-only inventory, followed by a verified extraction to a fresh cache directory.
set -eu
root=/data/workspace/WYQ
code="$root/mstd/code"
pi="$root/Pi3MOS-SLAM-main"
dw="$root/DROID-W-main"
cd "$code"
if test -f AGENTS.md; then cat AGENTS.md; fi
if test -f docs/FILE_ORGANIZATION.md; then cat docs/FILE_ORGANIZATION.md; fi
git status --short 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv || true
df -h .
command -v nvcc && nvcc --version
command -v conda && conda env list
for f in "$pi/pi3/models/pi3.py" "$pi/checkpoints/model.safetensors" "$dw/src/utils/mono_priors/metric_depth_estimators.py" "$dw/thirdparty/depth_anything_v2/metric_depth/depth_anything_v2/dpt.py"; do
    if test -s "$f"; then ls -lh "$f"; else echo "missing $f"; fi
done
find "$root" -maxdepth 5 -type f \( -name 'metric_depth*.pth' -o -name 'model.safetensors' -o -ipath '*/metric3d*/hubconf.py' \) -print
py=$(command -v python3 || command -v python)
"$py" - <<'PY'
import hashlib,importlib.util,pathlib,sys,tempfile,zipfile
print(sys.executable,sys.version)
for name in ('torch','numpy','torchvision','mmcv','timm','safetensors','einops','huggingface_hub'):
    print(name, bool(importlib.util.find_spec(name)))
try:
    import torch
    print(torch.__version__,torch.version.cuda,torch.cuda.is_available())
except Exception as exc:
    print(exc)
def sha(data):
    return hashlib.sha256(data).hexdigest()
root=pathlib.Path('exports')
expected={'images.npz':'d3aa414bc9f089e25719a95fbad5b1a2c3c56ca60bbd2f6b9d4bff76e0ec752f',
          'infer_yaw_depth_v01.py':'bffa506e9efa2e14452e31c2879011479ba3432dfc65d736b857788702867095'}
for z in root.rglob('yaw_depth_bridge_v01.zip'):
    if sha(z.read_bytes())=='fee38596798d634b20fee6796326ccea42d8485c759ffcff81bf028b64980816':
        pathlib.Path('cache').mkdir(exist_ok=True)
        loc=pathlib.Path(tempfile.mkdtemp(prefix='depth_bridge_',dir='cache'))
        with zipfile.ZipFile(z) as archive:
            for name in expected:
                (loc/name).write_bytes(archive.read(name))
        break
else:
    loc=next((file.parent for file in root.rglob('images.npz') if sha(file.read_bytes())==expected['images.npz']),None)
if loc is None or not all(sha((loc/k).read_bytes())==v for k,v in expected.items()):
    sys.exit('Package missing or hash mismatch')
print('verified:',loc.resolve())
PY
