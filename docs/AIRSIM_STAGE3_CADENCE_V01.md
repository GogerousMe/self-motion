# 第三阶段扩展实验与服务器执行单

先补齐 Metric3D v2 ViT-Large 的连续 480 帧，再完成 road090 多速度对照，最后选第四阶段候选。沿用旧 V02 工作目录及其原始脚本。以下为 Bash 命令。仅在本地验证打包、帧序、图片和评分回放，服务器安装与推理待实测。

## 准备文件

上传 [stage3_v01.zip](../exports/airsim_stage3__20261221_144208_746611__v01/stage3_v01.zip) 到 /data/workspace/WYQ/airsim_metric_v02/。在服务器中执行一次。

```bash
conda activate mstd
cd /data/workspace/WYQ/airsim_metric_v02
set -o pipefail
echo '5c01c68986b067329ec5e3210fa3d20bc4fe2b04b0c3418111c601f7f26cc632  stage3_v01.zip' | sha256sum -c - &&
mkdir stage3_v01 &&
python -m zipfile -e stage3_v01.zip stage3_v01 &&
python run_metric_server_v02.py check
mkdir -p /data/workspace/WYQ/weights/metric3d/hub/checkpoints
```

检查 metric3d 行能找到源码。另将 [官方权重](https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_large_800k.pth?download=true) 放入上面创建的 checkpoints 目录，保持原名。脚本按 [官方 SHA256](https://huggingface.co/JUGGHM/Metric3D/blob/main/metric_depth_vit_large_800k.pth) 校验并设置 TORCH_HOME。安装期间可传权重。

## 独立安装和连续对照

沿用 V02 的 Python 3.10、Torch 2.0.1、torchvision 0.15.2、xformers 0.0.21 组合，参考 [原项目依赖](https://github.com/YvanYin/Metric3D/blob/main/requirements_v2.txt)。只安装 Metric3D。每条命令成功再执行下一条。

```bash
cd /data/workspace/WYQ/airsim_metric_v02
set -o pipefail
python -u stage3_v01/run_stage3_v01.py setup metric3d 2>&1 | tee -a metric3d_setup.log
python -u stage3_v01/run_stage3_v01.py continuous metric3d smoke 2>&1 | tee -a metric3d_smoke.log
python -u stage3_v01/run_stage3_v01.py continuous metric3d full 2>&1 | tee -a metric3d_full.log
```

保留并回传 returns/metric3d_smoke.npz、returns/metric3d_full.npz 和日志。检查最大差异。已有结果跳过相应步骤。安装若失败，保留日志末尾 80 行。连续结果用 tools/score_airsim_metric_depth_v01.py 评分。

## 多速度对照

在同一工作目录执行。每次只运行一个模型。也可先跑已部署的模型。以下循环遇到失败停止，重启时将列表改为尚未完成的模型，已有 smoke 时仅运行 full。若失败后留下同名输出，请保留现场。

```bash
cd /data/workspace/WYQ/airsim_metric_v02
set -o pipefail
for m in metric3d da3 depthpro pi3; do
    python -u stage3_v01/run_stage3_v01.py cadence "$m" smoke 2>&1 | tee -a "stage3_v01/${m}_smoke.log" || break
    python -u stage3_v01/run_stage3_v01.py cadence "$m" full 2>&1 | tee -a "stage3_v01/${m}_full.log" || break
done
```

回传 stage3_v01/ 下的 npz 和 log 至 code/exports/airsim_metric_v02/stage3_v01/。连续结果另放 returns/。本地核对服务器输出哈希、权重与旧结果一致性，逐款运行 tools/score_cadence_depth_v01.py，传入完整文件路径，保留同目录试算文件。检查 π³mos 权重与标定模型对应，若不一致则暂停米制解读。

## 评估规则

复用 12 位置 × 6 档速度 0、1、5、10、20、30 km/h × 3 档偏航 0、±1°/s。每组 17 帧中取原始索引 0–8，合计 1944 张 RGB，涵盖所有五帧历史。模型包不含真值。三款单帧模型各处理 216 张索引 8 的中心图。π³mos 取各间隔截至中心的五帧，共 648 个窗口。位置、车速及帧序均来自原采集。V1 使用已归档九帧响应，按 26、52、104 ms 与 160×48、80×24 共六种配置逐一独立评分。

主表固定 π³mos 的 104 ms 五帧，使用旧标定 12.08914723525431 m/单位，不再拟合。补表让其五帧间隔跟随 V1，检查尺度迁移。静止或微小基线时若结果异常单独记录。预测深度均以同一 160×48 网格的 32 个位置输入。AirSim 参考与四个模型共 30 个主配置，同中心重复测量不增加独立样本数。

报告前进与混合偏航 MAE、偏差、P95、误报、方向、纯转虚假前进、深度 AbsRel、尺度、有效率与计算开销。对照原26前进、半104偏航。先确认各速度退步和缺失，再按精度及耗时选候选，无须在本阶段达到应用验收。第四阶段才组合两个输出，按中心对齐并记录可用时间。若目标未达，先区分尺度、采样或分解误差，再确定有限调整方案。
