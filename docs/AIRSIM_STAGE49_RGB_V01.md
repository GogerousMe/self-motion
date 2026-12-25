# road090 同帧速度对比与服务器执行单

本单沿用 [4.9 V02](AIRSIM_STAGE49_COMPARE_V02.md)，增加单目 RGB 独立基线。先跑 LK、MSTD、DPFlow 和 MapAnything，再补 Farnebäck、Open3D、SEA-RAFT。WAFT 待核对版本。只用一条已见道路做开发对照，不能据此宣布跨路段泛化。

## 为什么这样选

[第三阶段](AIRSIM_STAGE3_RESULTS_V02.md) 216 条件中，Metric3D 短路移动 Vz MAE 为 0.260 m/s，Depth Pro 长路混合 ω MAE 为 0.306°/s，分别为四个预测来源中最低。[4.6](AIRSIM_STAGE4_PLATFORM_V01.md) 两例反向即便换成准确深度仍在，理想运动能恢复。[4.7](AIRSIM_STAGE47_RESULTS_V01.md) 准确深度连续回放全部中心 Vz/ω MAE 为 0.224 m/s、0.276°/s，混合 ω MAE/P95 为 0.338/1.015°/s，直行误报 227/644。先比较最终输出，检查高速直行和微转向。保留 [4.8](AIRSIM_STAGE48_CONTINUOUS_DEPTH_V01.md) 多深度实验，单列双模型分工成本。

|方法|原生输出及用途|安排|
|---|---|---|
|[MapAnything Apache](https://github.com/facebookresearch/map-anything)，[2025 论文](https://arxiv.org/abs/2509.13414)|多图米制相机位姿，三帧独立重建，不用外部深度|新增 RGB 组，检验极小基线的可用性，非专用车速网络|
|[DPFlow](https://github.com/hmorimitsu/ptlflow/tree/main/ptlflow/models/dpflow)，CVPR 2025|稠密光流，配 Metric3D 与几何求解|首选学习光流|
|[WAFT](https://github.com/princeton-vl/WAFT)，ICLR 2026|稠密光流，配相同深度|优先研究，当前安装路径有版本风险|
|LK、Farnebäck、[SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT)|稀疏跟踪或稠密光流，配相同深度|经典对照，SEA-RAFT 属于 2024|
|[Open3D](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_odometry.html) Hybrid、Color|两个端点的 RGB 与预测 Z 求相对刚体变换|检验另一种几何解法，Color 也需要深度|
|[BEV-DWPVO](https://github.com/WeiYuFei0217/BEV-DWPVO)、[BEV-ODOM2](https://github.com/WeiYuFei0217/BEV-ODOM2)|单目地面车辆平面里程计，任务契合，原生为位姿|第二批。须适配相机内外参、高度、地面坐标、时间配对、车体到相机转换。ODOM2 公布的 NCLT/Oxford 权重不能直接视作 AirSim 配置|
|[UFM](https://github.com/UniFlowMatch/UFM)，NeurIPS 2025|稠密对应，可转位移再接深度|与光流组功能重叠，暂缓|
|[DPVO](https://github.com/princeton-vl/DPVO)|单目轨迹有尺度歧义|先只比旋转，若用预测深度定尺度须另列，禁用测试真值拟合|

MSTD 为冻结的 V1 局部运动与平面求解组合。共享深度组仅统一深度来源，光流组采用自己的鲁棒几何拟合，输入分辨率、取点、时间窗均有差异，结果不能单独归因于 V1。V02 的 --depth 只用于指定 Metric3D 同版目录。切换 Depth Pro、DA3 需另改身份校验和配置并分表，π³mos 还需处理相对尺度及多帧输入。不要重命名 NPZ 绕过检查。

## 一次上传

本机将[新包](../exports/20261223_204009_873380__stage49_rgb__v01/stage49_rgb_v01.zip)传到服务器 /data/workspace/WYQ/mstd/code/exports/。包仅含程序。服务器已有 code/experiments/registry.csv 和 mstd 环境。数据在 [4.7 原目录](../exports/20261223_174555_116936__road090_continuous__v01)，缺哪个补传哪个，保持 exports 下同名子目录。没有完成的 4.8 Metric3D 时另传 [4.8 包](../exports/20261223_185408_691399__stage48__v01/stage48_v01.zip) 到 exports/。

以下均在同一 Bash 终端按段执行，失败先停止。模型安装、源码、缓存与日志集中在 compare，运行返回包按原协议进入 exports。

~~~bash
cd /data/workspace/WYQ/mstd/code
conda activate mstd
set -o pipefail
export PYTHONNOUSERSITE=1 HF_HOME="$PWD/compare/cache/hf" TORCH_HOME="$PWD/compare/cache/torch"
D=exports/20261223_174555_116936__road090_continuous__v01
A=compare/stage49_v02
R=$A/run.py
ls -lh "$D"/{capture,results}.zip experiments/registry.csv
nvidia-smi
mkdir -p compare/{weights,sources,envs,cache,logs}
echo '0cba816ed33c11008cd312a65ea5462a420915f7fae6bc70b2dcb98e8ce9712f  exports/stage49_rgb_v01.zip' | sha256sum -c - &&
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile
dst=Path('compare/stage49_v02')
dst.mkdir(exist_ok=True)
with ZipFile('exports/stage49_rgb_v01.zip') as z:
    for name in ['run.py','stage49_v01.zip','stage49_mapanything_v01.py']:
        f=dst/name
        data=z.read(name)
        if f.exists():
            if f.read_bytes()!=data: raise RuntimeError(f)
        else:
            with f.open('xb') as out: out.write(data)
PY
python "$R" check zero
ls -lh exports/*__stage48_metric3d_full__v01/full.npz
~~~

check zero 只核对两包哈希和图像索引。capture.zip 中 <采集ID>/<段名>/frames/f000096/scene.png 为示例，段名有 static、straight_30、turn_30_left、start_stop、switch 等，实际由脚本按序生成。13 段 2685 帧 640×192，每段去掉首尾各 16 帧，得到 2269 个中心。results.zip 中 continuous.csv 为评分真值，分段 NPZ 提供 MSTD 运动响应。无需启动 AirSim 或解压视频。轨迹步长 26 ms，不能用 PNG 时间或 MP4 播放速度代替。

## 共享深度组

只有在缺少完成的 Metric3D 且无同一任务运行时才执行本块。沿用 4.8 服务器原深度模型环境。
~~~bash
echo 'dfbf1ea7b5f442887499131e2e7fc07401626a34c1caf6db22b3051b2aef3657  exports/stage48_v01.zip' | sha256sum -c - &&
python -B -u exports/stage48_v01.zip check metric3d &&
python -B -u exports/stage48_v01.zip full metric3d
~~~

以下默认唯一完成目录。多个完成目录时将 depth=() 改为 depth=(--depth exports/所选完整目录名)。每组先检查 VALID 13 / 13 和 summary.json，再手动运行对应 full。环境已安装即可跳过安装。
~~~bash
depth=()
python "$R" check "${depth[@]}"
smoke() { python "$R" smoke "$1" "${depth[@]}"; }
full() { python "$R" full "$1" "${depth[@]}"; }

# cpu，Python 3.10、NumPy 1.26.4、OpenCV 4.11，无权重
python "$R" install lk
smoke lk
full lk
smoke mstd
full mstd
smoke farneback
full farneback

# flow，Python 3.11、torch 2.6 cu124、torchvision 0.21、PTLFlow 0.4.2
python "$R" install dpflow
python "$R" weights dpflow
smoke dpflow
full dpflow
python "$R" weights sea_raft_m
smoke sea_raft_m
full sea_raft_m

# vo，Python 3.10、Open3D 0.19，无权重
python "$R" install hybrid
smoke hybrid
full hybrid
smoke color
full color
~~~

自动下载失败时手动下载 [DPFlow KITTI](https://github.com/hmorimitsu/ptlflow/releases/download/weights1/dpflow-kitti-4e97eac6.ckpt) 和 [SEA-RAFT-M KITTI](https://github.com/hmorimitsu/ptlflow/releases/download/weights1/sea_raft_m-kitti-e51f7603.ckpt)，分别放 compare/weights/dpflow.ckpt 和 sea_raft_m.ckpt，再执行 weights 校验。安装依赖仍需可用的 conda、pip 源。

## RGB 组，可先于 4.8 运行

用 [官方源码](https://github.com/facebookresearch/map-anything) 与 [Apache 权重目录](https://huggingface.co/facebook/map-anything-apache/tree/main)。下列为首次安装，复跑从定义 M 和 maprun 开始。离线时可在联网机克隆含 .git 的完整仓库并传到同一路径，另将 config.json 和 model.safetensors 实体文件放到 compare/weights/map-anything-apache/，跳过 clone 和 snapshot_download。首次初始化可能仍需骨干缓存。CUDA 轮子按服务器驱动选用，以下为 cu124 示例。

~~~bash
M="$PWD/compare/envs/mapanything"
maprun() { conda run --no-capture-output -p "$M" python -B -u "$@"; }
git clone --depth 1 https://github.com/facebookresearch/map-anything.git compare/sources/map-anything
conda create -y -p "$M" python=3.12 pip
maprun -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
maprun -m pip install -e compare/sources/map-anything
maprun -m pip check
maprun -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
maprun -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/map-anything-apache',local_dir='compare/weights/map-anything-apache',allow_patterns=['config.json','model.safetensors'])"
maprun "$A/stage49_mapanything_v01.py" check
maprun "$A/stage49_mapanything_v01.py" smoke
# 检查 13 个有效中心及速度量级后再继续
maprun "$A/stage49_mapanything_v01.py" full
~~~

模型只接收 t−2、t、t+2 的 RGB，采用官方图像预处理。三帧同时推理，取 OpenCV 相机到世界位姿。两端位置差投到中心光轴再除 0.104 s，端点相对旋转 R=R前转置×R后，atan2(R[0,2],R[2,2]) 转度后除 0.104 s。右转为正。输出是短区间平均估计，1°/s 在此仅转 0.104°，位姿噪声可能主导。保留 poses_c2w.npy，不用真值缩放或修正符号。

## WAFT 版本检查

V02 预期旧布局 config/tar-c-t-kitti.json 和同名 .pth。[当前官方示例](https://github.com/princeton-vl/WAFT) 使用 config/a2/twins/tar-c-t-kitti.json 与 ckpts/twins/kitti.pth、Python 3.12、torch 2.7、CUDA 12.8 和 xformers，和现有安装器不同。先检查，不建议盲目下载或改名。只有确认代码、[权重](https://drive.google.com/drive/folders/1qimz12pIEwktiBYwYtPQcCrYykBHw-bX?usp=sharing) 与旧接口配套才尝试下列 V02 路径。若不符暂跳过，需独立适配。

~~~bash
test -d compare/sources/WAFT || git clone --depth 1 https://github.com/princeton-vl/WAFT.git compare/sources/WAFT
git -C compare/sources/WAFT rev-parse HEAD
find compare/sources/WAFT/config -name '*kitti*.json'
test -f compare/sources/WAFT/config/tar-c-t-kitti.json &&
test -f compare/weights/tar-c-t-kitti.pth &&
python "$R" install waft && python "$R" weights waft && smoke waft
# 仅 smoke 通过后执行 full waft
~~~

## 回传和评分

将各组 OUTPUT 或 RETURN 的完整 full 文件夹传回本机 code/exports/。保留时间戳、artifact、checksums、config、continuous.csv、summary.json 和原生位姿。下例在本机 code 目录执行，每组只允许一项完成记录，重复时手工指定。B0 已选与 V02 相同程序哈希的版本。可按实际完成情况调整模型列表。

~~~powershell
$folders = @('exports/20261223_201942_212754__stage49_zero_full__v01')
foreach ($model in 'mstd','lk','dpflow','mapanything') {
    $matchesForModel = @(Get-ChildItem exports -Directory -Filter "*__stage49_${model}_full__v01" | Where-Object {
        (Get-Content (Join-Path $_.FullName 'artifact.json') -Raw | ConvertFrom-Json).status -eq 'completed'
    })
    if ($matchesForModel.Count -ne 1) { throw $model }
    $folders += $matchesForModel[0].FullName
}
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -B tools/compare_stage49_v01.py @folders
~~~

比较表在 outputs/comparisons/airsim/。先看 all_available 覆盖率，再看 paired 同中心误差。straight 统计四档直行 |ω|≥0.3°/s 误报，mixed 统计转向方向及 MAE/P95。单列静止、纯转、启停、切换与 33 m 附近误报。Open3D 端点深度限制令上限为 2217，建议另表以免改变主表样本。MSTD 需未来 416 ms，三帧法需 52 ms。缓存计时、硬件与预处理不同，不可当作实时端到端排名。

本地已核对原包、三帧涉及的 2321 张唯一 PNG、真值序号与位姿换算单测。没有在服务器安装或执行神经网络，正式排名待回传。
