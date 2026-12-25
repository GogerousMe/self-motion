# 4.8 真实预测深度连续对比

目标是隔离深度来源变化对自运动估计的影响。沿用 [4.7](AIRSIM_STAGE47_RESULTS_V01.md) 的 road090、同一组位姿、13 段 2685 帧及 2269 个输出中心。服务器仅推理深度。本地复用两路 V1 的 flow、q 和冻结求解器。每个中心分别求两组参数，短路取 Vz，长路取 ω。无须重采、训练、重新标定或修改默认主线。

## 服务器步骤

上传 [stage48_v01.zip](../exports/20261223_185408_691399__stage48__v01/stage48_v01.zip) 至 /data/workspace/WYQ/mstd/code/exports/，不解压。保留服务器原有 exports/20261223_174555_116936__road090_continuous__v01/capture.zip。若缺失，将本地原文件传到同名目录。用 tmux 执行以下 Bash 命令。

```bash
cd /data/workspace/WYQ/mstd/code
conda activate mstd
mkdir -p cache
set -o pipefail
echo 'dfbf1ea7b5f442887499131e2e7fc07401626a34c1caf6db22b3051b2aef3657  exports/stage48_v01.zip' | sha256sum -c - &&
python -B -u exports/stage48_v01.zip check metric3d depthpro &&
python -B -u exports/stage48_v01.zip full metric3d depthpro 2>&1 | tee "cache/stage48_ab_$(date +%Y%m%d_%H%M%S).log"
```

确认 cache/ 存在，可提前执行 mkdir -p cache。check 检查采集包、源码位置、相应权重文件及 CUDA。full 自动为每个模型先试算每段中间一个中心，共 13 个，再推理 2269 个，复核重复中心，容差 rtol 1e-4、atol 1e-5。可选 smoke 模式只跑 13 个。每个模型独立运行，顺序执行。模型权重指纹与第三阶段不符、深度无效或重复中心不一致均停止，不擅自换权重。已完成的模型不用重跑。失败后单独指定未完成的模型，重跑会新建目录，从该模型开头计算。需要排错时保留报错末尾 80 行。

```bash
python -B -u exports/stage48_v01.zip check da3 pi3 &&
python -B -u exports/stage48_v01.zip full da3 pi3 2>&1 | tee "cache/stage48_de_$(date +%Y%m%d_%H%M%S).log"
```

导出包只包含运行代码，沿用 /data/workspace/WYQ/airsim_metric_v02/work 下三个环境、原模型源码与本地权重。π³mos 沿用 mstd_pi3 和 Pi3MOS-SLAM-main。服务器需已有 mstd/code/experiments/registry.csv。每个成功的 full 以 RETURN 打印新目录，下载整个目录至本地 code/exports/，保留时间戳和文件名，包括 smoke.npz、full.npz、artifact.json 和 checksums.json。

## 评分与结束条件

从 code 根目录用以下命令检查参考组。第二行是 PowerShell 示例，假定只存在本次同版本、每个模型各一份成功的 full 回传。重复或失败时只明确传入所选成功目录。

```powershell
python -B tools/score_stage48_v01.py --reference
$folders = (Get-ChildItem exports -Directory -Filter '*__stage48_*_full__v01').FullName
python -B tools/score_stage48_v01.py exports/20261223_185408_691399__stage48__v01/stage48_v01.zip @folders
```

- 单图模型输入原始 640×192 RGB，π³mos 输入索引 j−16、j−12、j−8、j−4、j，沿用 12.08914723525431 m/单位。仅传 RGB 给模型。预测深度按第三阶段投影和缩放到 160×48，取相同 32 个位置。参考为 4.7 光轴深度。保留分辨率、插值方式和时间上下文的模型差异。
- 本地输出 outputs/comparisons/airsim 下新目录。continuous.csv 保留中心、到帧时间、两路参数、真值、有效性和推理计时。summary.csv 按段、直行、混合、纯转、整体、32–34 m 统计。后缀 _paired 表示所提供各模型共同有效中心，near33 仅看 20、30 km/h 直行和启停，属于事后诊断。误报要求真值绝对值低于 0.01 且估计至少 0.3°/s。不得将重叠窗口视为独立重复。
- Metric3D 短路和 Depth Pro 长路直接组合，计时为两次独立推理之和，不代表实际并行延迟。深度推理时间不含 PNG 解码、V1 和队列。分路组合无唯一深度，故不报组合 AbsRel。CPU 和参考深度不能计作实时基线。
- 首轮拿到 Metric3D、Depth Pro 即对照参考与组合，再补齐 DA3、π³mos。按相同中心检查有效率、Vz/ω MAE、偏差、P95、方向、持续误报、切换曲线、深度 AbsRel 和耗时，给出候选和失败范围后结束。开发筛选线沿用 4.7，不为 33 m 位置单独调参。新道路验收另行开展。
- 本地已读完 2269 个中心图并抽查 13 组五帧输入，复算两路四个参数最大绝对差 2.50×10⁻¹⁴。临时测试验证分路组合和错帧拦截。服务器 CUDA 实测与模型结论待回传。
