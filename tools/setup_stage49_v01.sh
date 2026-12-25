#!/usr/bin/env bash
set -euo pipefail
test -f experiments/registry.csv
mkdir -p cache/stage49
case "${1:-}" in
  classic)
    conda create -y -n mstd49_cpu python=3.10 pip
    conda run -n mstd49_cpu python -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86
    ;;
  vo)
    conda run -n mstd49_cpu python -m pip install numpy==1.26.4 open3d==0.19.0
    ;;
  gpu)
    conda create -y -n mstd49_flow python=3.11 pip
    conda run --no-capture-output -n mstd49_flow python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0 --timeout 900 --retries 15
    conda run --no-capture-output -n mstd49_flow python -m pip install torch==2.6.0 torchvision==0.21.0 numpy==1.26.4 opencv-python==4.11.0.86 ptlflow==0.4.2
    conda run -n mstd49_flow python -c "import torch,ptlflow; print(torch.cuda.get_device_name());print([m for m in ptlflow.get_model_names() if m in ('sea_raft_m','dpflow')])"
    ;;
  weights)
    cd cache/stage49
    base=https://github.com/hmorimitsu/ptlflow/releases/download/weights1
    wget -c "$base/sea_raft_m-kitti-e51f7603.ckpt" -O sea_raft_m.ckpt
    wget -c "$base/dpflow-kitti-4e97eac6.ckpt" -O dpflow.ckpt
    sha256sum *.ckpt
    ;;
  waft)
    conda run -n mstd49_flow python -m pip install wandb
    cd cache/stage49
    git clone --depth 1 --branch main https://github.com/princeton-vl/WAFT.git WAFT
    git -C WAFT rev-parse HEAD
    test -f tar-c-t-kitti.pth || echo 'Download tar-c-t-kitti.pth to cache/stage49 before running WAFT'
    ;;
  *) echo 'classic | vo | gpu | weights | waft'; exit 2 ;;
esac
