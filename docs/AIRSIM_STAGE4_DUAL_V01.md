# 第四阶段｜同中心双时间尺度离线估计 V01

已完成 Windows 和 Linux CPU 的试算与 216 组全量回放，见[跨平台复核](AIRSIM_STAGE4_PLATFORM_V01.md)。本次不重新预测深度，保留所有第三阶段候选。输入包括已归档的 3672 张 160×48 灰度图、分组时间戳、相机内参和每组中心 32 点的光轴深度（米）。AirSim 深度仅为参考组，π³mos 使用固定 104 ms 五帧与旧标定。速度、位姿、单尺度答案均未打入输入数组。

## 实现和输出

调用 [predict](../tools/prototypes/dual_planar_v01.py) 时传入单序列灰度帧、严格递增整数毫秒、中心时间及按序列、中心毫秒和来源索引的米制深度。连续输入可对不同中心反复调用。两个窗口独立按时间精确寻找九帧，不补帧，不跨序列。17 帧原始组中，短路索引 4–12，长路 0、1、2、4、8、12、14、15、16。中心索引 8，时间 416 ms，两个窗口分别在 520、832 ms 收齐。时间为采集计划定义的相对时间。ready_ms 记录帧到齐时间，不含运算或等待深度的时间。

短路 160×48，26 ms。长路在 7×7 高斯平滑后按各采样点奇偶位置对齐到 80×24，104 ms。每路提取 32×9×28 V1 响应、质量和局部运动，统一成原网格 px/s。沿用冻结七轮加权求解，每路同时拟合右移、前进和偏航。短路提供 Vz，长路提供 ω。缺帧、缺深度、无效深度、无支持或秩不足时保留分支原因，任一路无效时联合值留空。中心错配拒绝合并。仅使用已分配的整数时刻，尚无硬件时钟漂移和实测曝光抖动处理。

[单路输出](../outputs/comparisons/airsim/20261221_200556_236320__road090__dual_planar__v01/branches.csv) 每组 10 行。[联合输出](../outputs/comparisons/airsim/20261221_200556_236320__road090__dual_planar__v01/dual.csv) 每组 6 行，分别为同一深度供两路的五组和 split（短路 Metric3D、长路 Depth Pro）。每条记录包括来源、中心、两路帧到齐时间、有效标志及原因。两种深度各自进入求解，不平均深度图。split 是离线分工对照，不能由两项单独成绩推断额外协同收益。

## 本地结果

下表每格为移动 Vz MAE（180 个，m/s）与混合 ω MAE（120 个，°/s）。误报按纯前进 60 个中绝对偏航 ≥0.3°/s 计。

|深度来源|单短|单长|双时间尺度|双路误报|
|---|---|---|---|---:|
|AirSim|0.241 / 0.537|1.114 / 0.291|0.241 / 0.291|15|
|Metric3D|0.260 / 0.684|1.158 / 0.374|0.260 / 0.374|26|
|Depth Pro|0.355 / 0.627|1.077 / 0.306|0.355 / 0.306|20|
|π³mos|0.402 / 0.754|1.131 / 0.329|0.402 / 0.329|22|
|DA3|0.623 / 0.700|1.546 / 0.318|0.623 / 0.318|21|
|Metric3D + Depth Pro|见各自分支|见各自分支|0.260 / 0.306|20|

split 前进 P95 0.703 m/s，偏差 +0.019 m/s。纯转虚假前进 0.105 m/s，高于单长 Metric3D 的 0.027。混合偏航方向 118/120，P95 1.092°/s，静止误报 0/12，纯转偏航 MAE 0.091°/s。偏航均值、P95、误报 33.3% 未达 0.25、0.8、15% 的筛选线。双路只改变输出选择，不修复长路误报。暂不决定最终部署深度来源。

本地 [核对结果](../outputs/comparisons/airsim/20261221_200556_236320__road090__dual_planar__v01/verification.json) 覆盖 2160 个分支及 1296 个有效联合输出。两路 V1 响应、速度和质量均与第三阶段一致。AirSim 运动输出最大绝对差 1.12×10⁻¹⁴ 以内，其余完全相同。试算 6 组与全量对应输出一致。Windows CPU 每组串行重算两路 V1 及全部来源的中位耗时 107 ms，预计算深度。两路 V1 含局部读出分别约 47 和 54 ms。此为离线测量，不能作为端到端延迟。70 个相关测试通过。

[分车速与总体统计](../outputs/comparisons/airsim/20261221_200556_236320__road090__dual_planar__v01/summary.csv) · [本地评分器](../tools/score_stage4_v01.py) · [服务器包](../exports/airsim_stage4__20261221_200418_869756__v01/stage4_v01.zip)

## Linux 服务器执行单

仅需将上面的 stage4_v01.zip 上传到 /data/workspace/WYQ/。使用已有 DA3 环境中的 Python、NumPy 和 OpenCV，CPU 运行。无须联网下载权重。首次解包执行以下命令，已有目录时跳过解包。

```bash
cd /data/workspace/WYQ
echo 'd76dc61f078915497e4c87d358c3e04b8eb57949512be29d65e1da364e94e2a3  stage4_v01.zip' | sha256sum -c - &&
mkdir stage4_v01 &&
python -m zipfile -e stage4_v01.zip stage4_v01
```

下列命令每次可从新终端执行。成功后自动进入下一步。

```bash
cd /data/workspace/WYQ/stage4_v01
set -o pipefail
PY=/data/workspace/WYQ/airsim_metric_v02/work/da3/env/bin/python
"$PY" -B tools/run_stage4_v01.py check &&
"$PY" -B tools/run_stage4_v01.py smoke 2>&1 | tee -a smoke.log &&
"$PY" -B tools/run_stage4_v01.py full 2>&1 | tee -a full.log
```

预期试算 36 对、全量 1296 对。每次生成新目录。请保留 returns 下的两次输出和日志。回传到 code/exports/airsim_stage4_returns_v01/，在 code 下运行 python tools/score_stage4_v01.py 后接完整 full 目录，核查与本地差异。Linux 数值结果待实测。如果有无效值，先查 branches.csv 与 dual.csv 中的原因。下一项是验证连续输入下的时间与可用性、确定速度验收容差，再开展新道路变速验证。
