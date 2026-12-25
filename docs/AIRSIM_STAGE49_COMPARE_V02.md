# 4.9 对比模型逐个运行

本版替代旧安装步骤。只上传 [stage49_v02.zip](../exports/20261223_201915_546687__stage49__v02/stage49_v02.zip) 至 /data/workspace/WYQ/mstd/code/exports/。已上传旧文件可保留。以下指令在同一 Bash 终端执行，后续每条成功后再继续。

```bash
cd /data/workspace/WYQ/mstd/code
conda activate mstd
echo '3f5b0e15a59ef36191b6da22654f22793c6273450ca7b8528112a48721f96ba1  exports/stage49_v02.zip' | sha256sum -c - &&
mkdir -p compare &&
mkdir compare/stage49_v02 &&
python -m zipfile -e exports/stage49_v02.zip compare/stage49_v02
python compare/stage49_v02/run.py check
```

只解压一次。里面的 stage49_v01.zip 是路径已更新的 Python 运行程序，保持压缩，run.py 自动调用。无需移动任何原数据。compare/envs 放独立环境，compare/weights 放权重，compare/sources 放外部源码，compare/cache 放模型缓存。conda 和 pip 自己的公共下载缓存维持原设置。结果写入 exports 下时间戳目录。

检查会读 exports/20261223_174555_116936__road090_continuous__v01/capture.zip 的 PNG 目录、核对 results.zip 和唯一完成的 exports/*__stage48_metric3d_full__v01/full.npz。4.7 共 2685 帧，按原始序号直接取图，不重采、不转 MP4。LK 从中心帧分别跟踪到前后各两帧。只用预测深度，真值用于评分。若缺 Metric3D，先确认 4.8 未在运行，按[4.8 执行单](AIRSIM_STAGE48_CONTINUOUS_DEPTH_V01.md)执行 `python -B -u exports/stage48_v01.zip full metric3d`。存在多个完成目录时在 check、smoke、full 命令末尾加 `--depth exports/实际目录名`。

每组先 smoke，读 VALID 和 OUTPUT，13 个中心有缺失先检查原因。再 full。安装只做一次。新终端先 cd 到 code 并 conda activate mstd。无需手动切换各模型环境。

## B1 Lucas–Kanade

OpenCV 自带，创建 compare/envs/cpu，Python 3.10、NumPy 1.26.4、OpenCV 4.11.0.86。无需下载神经网络。

```bash
python compare/stage49_v02/run.py install lk
python compare/stage49_v02/run.py smoke lk
python compare/stage49_v02/run.py full lk
```

## B2 Farnebäck

与 LK 共用 cpu。若跳过 LK，先执行 install farneback。

```bash
python compare/stage49_v02/run.py smoke farneback
python compare/stage49_v02/run.py full farneback
```

## MSTD 双尺度

共用 cpu 和 4.7 运动响应，按 4.8 Metric3D 重新求解。B0 已本地完成，无需再跑。

```bash
python compare/stage49_v02/run.py smoke mstd
python compare/stage49_v02/run.py full mstd
```

## B7 Open3D Hybrid

独立 vo 环境安装 Open3D 0.19.0，不需要权重。位姿换算速度，正式最多 2217 个中心。

```bash
python compare/stage49_v02/run.py install hybrid
python compare/stage49_v02/run.py smoke hybrid
python compare/stage49_v02/run.py full hybrid
```

## B8 Open3D Color

共用 vo，若跳过 B7，先执行 install color。

```bash
python compare/stage49_v02/run.py smoke color
python compare/stage49_v02/run.py full color
```

## B3 SEA-RAFT-M

flow 环境安装 Torch 2.6.0 cu124、torchvision 0.21.0、PTLFlow 0.4.2。weights 自动下载 [KITTI 权重](https://github.com/hmorimitsu/ptlflow/releases/download/weights1/sea_raft_m-kitti-e51f7603.ckpt)。手动下载时放 compare/weights/sea_raft_m.ckpt。

```bash
python compare/stage49_v02/run.py install sea_raft_m
python compare/stage49_v02/run.py weights sea_raft_m
python compare/stage49_v02/run.py smoke sea_raft_m
python compare/stage49_v02/run.py full sea_raft_m
```

## B4 DPFlow

共用 flow，若跳过 B3，先执行 install dpflow。weights 下载 [KITTI 权重](https://github.com/hmorimitsu/ptlflow/releases/download/weights1/dpflow-kitti-4e97eac6.ckpt)。手动放 compare/weights/dpflow.ckpt。

```bash
python compare/stage49_v02/run.py weights dpflow
python compare/stage49_v02/run.py smoke dpflow
python compare/stage49_v02/run.py full dpflow
```

## B5 WAFT

安装会创建 waft 环境、拉取官方 main 到 compare/sources/WAFT。手动从[作者网盘](https://drive.google.com/drive/folders/1qimz12pIEwktiBYwYtPQcCrYykBHw-bX?usp=sharing)下载 tar-c-t-kitti.pth，放 compare/weights/ 下。weights 只检查文件，smoke 严格检查参数匹配。

```bash
python compare/stage49_v02/run.py install waft
python compare/stage49_v02/run.py weights waft
python compare/stage49_v02/run.py smoke waft
python compare/stage49_v02/run.py full waft
```

## 回传

每组下载 OUTPUT 指向的 full 整个文件夹至本机 code/exports/。评分口径见[原实验方案](AIRSIM_STAGE49_SYSTEMS_V01.md)。用 tools/compare_stage49_v01.py 指定同版 full 目录，每个方法只选一次。零组使用 20261223_201942_212754__stage49_zero_full__v01。B6 BEV-DWPVO 暂无 AirSim 适配。仅已本地验证读图索引、缺失深度检查和零组复现。Linux 环境、GPU 和真实预测深度结果待验证。
