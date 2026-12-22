# 服务器执行单 V02｜三款米制深度模型

**2026-12-21 更新**　[Depth Pro 和 DA3 已完成评分](AIRSIM_METRIC_RESULTS_V01.md)。本次服务器使用 Torch 2.6.0+cu124，默认安装曾选中无法初始化 GPU 的 CUDA 13。已有两环境无需重跑 setup 或 all。实际回传目录为 exports/airsim_metric_v02/returns。

适用用户已备好三个源码 ZIP 的情况，优先于旧的 V01 双模型手册。只在服务器做 RGB 推理，Windows 本地评分。命令按 Linux Bash 编写。没有连接服务器，以下路径来自用户，实际压缩包版本和环境需现场核对。

## 1. 上传一个文件

上传 [airsim_metric_v02.zip](../exports/airsim_metric__20261220_200637_282245__v02/airsim_metric_v02.zip) 到 /data/workspace/WYQ/airsim_metric_v02.zip。大小 138459593 字节。包内有 600 帧 RGB、运行工具、推理脚本、校验清单。无需另传 V1、真值、旧 π³mos 文件或整个项目。保留 ZIP 原始字节。服务器同目录已有以下用户提供的源码包。

|模型参数|服务器上的文件|识别标志|
|---|---|---|
|da3|Depth-Anything-3-main.zip|src/depth_anything_3/api.py|
|depthpro|ml-depth-pro-main.zip|src/depth_pro/depth_pro.py|
|metric3d|Metric3D-main.zip|hubconf.py|

ZIP 文件名匹配忽略大小写。工具在 ZIP 内寻找标志文件，不要求固定解压目录名。若三个源码 ZIP 不在同一目录，给每条运行命令追加 --sources /实际源码ZIP目录。请使用可信的官方源码和权重。

## 2. 解包与检查

在能执行 conda 的 Bash 终端中运行。只在首次执行时创建新目录，已有同名目录时不覆盖。需要 Python 3.9+、nvidia-smi、CUDA GPU、可用的 Conda 和充足磁盘空间。

```bash
cd /data/workspace/WYQ
echo "c233891560d056178731f3c6c2502b8a0591b77fa27295fa7a9b0ef72fcb1e8f  airsim_metric_v02.zip" | sha256sum -c - &&
mkdir airsim_metric_v02 &&
python -m zipfile -e airsim_metric_v02.zip airsim_metric_v02 &&
cd airsim_metric_v02 &&
python run_metric_server_v02.py check
```

检查 GPU、Conda、空间、文件哈希和三个源码 ZIP 的结构。检查输出中出现 NOT READY 说明该模型还未就绪，即使命令退出码为零也要查看。优先排查 da3，其他模型可以独立运行。校验失败不要跳过。若服务器已有工作目录，继续使用下面的 cd 命令，无需重新解包。

## 3. 分别运行

每次只运行一个，避免争抢显存。下面每个 all 会依次建立独立环境、安装依赖、加载权重、试算六帧、正式计算 480 帧和检查返回。建议在 tmux 等持久终端里执行。每个命令可在新 Bash 窗口单独运行。

### 第一优先 DA3METRIC-LARGE

```bash
cd /data/workspace/WYQ/airsim_metric_v02
set -o pipefail
python -u run_metric_server_v02.py all da3 2>&1 | tee -a da3.log
```

### 第二优先 Apple Depth Pro

```bash
cd /data/workspace/WYQ/airsim_metric_v02
set -o pipefail
python -u run_metric_server_v02.py all depthpro 2>&1 | tee -a depthpro.log
```

### 第三候选 Metric3D v2 ViT-Large

```bash
cd /data/workspace/WYQ/airsim_metric_v02
set -o pipefail
python -u run_metric_server_v02.py all metric3d 2>&1 | tee -a metric3d.log
```

Metric3D v2 的具体权重用户未指定，先采用 ViT-Large。三个模型并不需要同时成功才开始评分。每个模型最终应打印完整文件路径、哈希和 Smoke/full max depth difference。记录差异，有显著不一致时先排查再评价。旧成果不会自动覆盖。

## 4. 哪些东西还要下载

代码 ZIP 不能证明已有权重。服务器需能访问 Conda、PyPI 依赖源及权重托管站，或者已备妥对应离线资源。每个模型的环境为工作目录下 work/模型名/env，不改变 mstd_pi3 或 airsim_capture。运行工具通过 conda run 调用。以下为建议安装方案，未在服务器 GPU 上验证。

- DA3 使用 Python 3.11 及源码包声明的依赖。第一次推理由 from_pretrained 获取 [DA3METRIC-LARGE 权重](https://huggingface.co/depth-anything/DA3METRIC-LARGE)。按[官方说明](https://github.com/ByteDance-Seed/Depth-Anything-3)使用输入尺寸对应焦距乘网络深度再除 300。原图 640×192 缩到 560×168。不要用已换算的嵌套模型替换。
- Depth Pro 使用 Python 3.10。在该模型解压根目录查找 checkpoints/depth_pro.pt，没有时运行仓库自带的 [get_pretrained_models.sh](https://github.com/apple-aiml-research/ml-depth-pro/blob/main/get_pretrained_models.sh)，需要 wget。输入原图对应的焦距 368.1179 px。
- Metric3D 使用 Python 3.10，参考[依赖版本](https://github.com/YvanYin/Metric3D/blob/main/requirements_v2.txt)设置 Torch 2.0.1、torchvision 0.15.2、xformers 0.0.21 和 NumPy 1.23.1，使用 [hubconf 的 mmengine 入口](https://github.com/YvanYin/Metric3D/blob/main/hubconf.py)。从本地源码加载 metric3d_vit_large，首次下载 [metric_depth_vit_large_800k.pth](https://huggingface.co/JUGGHM/Metric3D/tree/main)。缩放补边至 1064×616，去补边后按缩放焦距/1000 恢复尺度。旧版 Torch 和新 GPU 未必兼容，实际按日志处理。

若无法联网，先返回 check 和出错日志，说明本机是否已有权重、路径与 GPU 类型。不要将访问令牌写入日志。只有代码时不能离线计算。下载失败后不应启动全量对比。

## 5. 出错与续跑

先查看日志最后 80 行。以下按 DA3 举例，把模型参数和日志名换成实际失败模型。

```bash
cd /data/workspace/WYQ/airsim_metric_v02
tail -n 80 da3.log
python run_metric_server_v02.py check
```

可以分步执行，已经成功的阶段无需重复。环境安装失败可修正后重跑 setup，已生成试算但正式推理失败且没有 full 文件可继续 full。full 不支持按帧断点续跑。若旧结果已存在，请保留，使用全新解包目录另跑，勿覆盖原文件。

```bash
cd /data/workspace/WYQ/airsim_metric_v02
python run_metric_server_v02.py setup da3
python run_metric_server_v02.py smoke da3
python run_metric_server_v02.py full da3
```

## 6. 回传与本地评分

将 /data/workspace/WYQ/airsim_metric_v02/returns/ 中对应的完整文件直接下载到 Windows 的 D:/A_Gorger/program/MSTD/code/exports/metric_depth_v02/。建议一起保留 smoke 文件、三个日志和 check 输出。只下载成功模型也可以。

- da3_full.npz
- depthpro_full.npz
- metric3d_full.npz

下载完把实际目录告诉新会话。以下是给新会话的本地命令，不在服务器执行。先检查工作区规则与 registry，在 code 根下只对存在且尚未登记的完整结果运行。系统 Python 若缺依赖，使用本工作区上次验证过的解释器和依赖目录。

```powershell
Set-Location D:/A_Gorger/program/MSTD/code
$env:PYTHONPATH='src;cache/time_acceptance_python_deps'
$python = 'C:/Users/Daxl/AppData/Local/Programs/Python/Python312/python.exe'
& $python tools/score_airsim_metric_depth_v01.py exports/metric_depth_v02/da3_full.npz
& $python tools/score_airsim_metric_depth_v01.py exports/metric_depth_v02/depthpro_full.npz
& $python tools/score_airsim_metric_depth_v01.py exports/metric_depth_v02/metric3d_full.npz
```

评分器保留 v01 名字，已支持 v02 推理脚本哈希。核对源图哈希、脚本哈希、焦距和行号，480 张深度应为 48×160。每行是组编号、响应帧、中心帧，中心帧为 16–95，响应帧为 20–99。检查模型名称和权重哈希以排除错放或重复文件。评分生成独立目录并登记。默认纯前进仅评后 40 个中心帧，以避开 π³mos 离线标定前 40 帧。其他组按静止 80、纯转 160、混合 160 计。所有候选都用原尺度 104 ms 的同一份局部运动。不同模型预处理和时间窗不同，只比较同目标帧的系统效果。

本地已通过压缩包、原图和脚本语法核对，模拟 ZIP 路径识别及准确深度评分回放。未在 Linux GPU 上执行安装或真实模型推理，不能提前声称模型已可用。
## 第三阶段对照记录

从 [平面逐窗归档](../experiments/validation/20261220_190649_974429__airsim_planar_160x48_f001128__numpy_cpu__r01/predictions.npz) 复核。固定 V1、160×48、104 ms。纯前进仅取中心帧 56–95，绝对偏航达到 0.3°/秒计误报。混合取左右共 160 帧，估计与真值同号计方向正确。

|深度|纯前进误报|最长连续误报（帧）|混合方向正确|混合 ω MAE（°/秒）|混合 Vz MAE（m/s）|
|---|---:|---:|---:|---:|---:|
|AirSim|26/40|9|143/160|0.537|4.572|
|π³mos 一次标定|27/40|6|141/160|0.721|4.415|

三款候选尚无本地回传证据。逐款核验后补表，另记录深度相对误差、逐帧尺度漂移、无效率、耗时和显存。若速度改善与深度精度冲突，用理想运动复核。各模型有评分或明确失败记录后，决定双时间尺度候选或保留基线。

