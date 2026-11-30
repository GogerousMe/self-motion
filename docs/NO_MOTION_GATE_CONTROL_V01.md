# 完全关闭旧运动门控：单因素对照

本轮直接回答：当前方向修正+可靠性版本，能否直接去掉旧运动门控。主配置保持不变，仅独立候选 `configs/model_no_motion_gate_control_v01.json` 设置 `mt_direction_readout.motion_gate_enabled=false`，补回分类器关闭。

关闭的是硬掩码（不再按旧运动概率阈值将MT向量置零），并且不添加替代强度门槛。旧JSON仍包含当前幅度配方和可靠性特征所需参数；移除其硬筛选不等于删除整个文件或重训练权重。实际全图总证据随支持变化，单位置幅度配方不变。

## 本机运行

输入沿用 `configs/steady_translation_scope_v01.json` 中3m/s的12组pilot，80×80/50ms、seed13001，平面/地面/随机点三类，各−7°/0°/+7°及静态。源实验：

```text
experiments/validation/20261124_125104_875__steady_scope_pilot_80x80_f000480__py_rate_cpu__r01
```

新实验：

```text
experiments/validation/20261124_134836_096__no_gate_controls_80x80_f000480__py_rate_cpu__r01
```

严格回放同一V1，模型运行完成后才读局部GT评分；原V1、方向读出、模长配方、可靠性概率、MSTd模板/动力学/有效性阈值冻结。20帧预热，20–39帧主评分；局部固定补偿V1延迟4帧。该种子曾被观察，不称全新盲测。

相关检查24项全部通过，包含原幅度数学参照、旧保留向量相等、旧补回功能、正常图像入口与回放、Torch CPU兼容。CUDA未在本机复核。正式无效帧不当作0°，全帧候选误差与正式有效数一起报告，共同有效帧的配对误差另存。

## 产物

每组 `no_gate/model_config.json`、`model_report.json`、`estimates.jsonl`、完整MT及MSTd监视器；`no_gate/no_gate_metrics.json` 是本实验无门控指标，父目录 `summary.json`/`aggregate.json`/`REPORT.md` 汇总。

为了复用原配对核对，部分监视器和底层审计文件沿用 `rescue` 名称；本配置没有运行rescue分类器。`mt_rescue_added`在这里是旧门控拒绝区的二值标记（包括可能仍无幅度的点），`mt_rescue_probability`是旧门控概率，`mt_legacy_vectors`保留旧门控下的向量，`mt_vectors`是硬门控关闭后的方向场。以原生config和metadata为准，不把命名误当作新的补回实验。

可视化分析命令：

```bash
python tools/analyze_no_gate_controls.py --run experiments/validation/20261124_134836_096__no_gate_controls_80x80_f000480__py_rate_cpu__r01
```

图表/报告写入全新 `outputs/comparisons/localization/<时间>__no_gate_controls__v01`，保存CSV、JSON及三行配对图；运行与对照均登记registry/artifact。历史输出不覆盖。

## 如需服务器复现

先同步当前源码；本次新增/修改项是：

```text
src/mstd/learned_mt.py
src/mstd/monitors.py
configs/model_no_motion_gate_control_v01.json
tools/run_no_gate_controls.py
tools/analyze_no_gate_controls.py
tests/test_no_gate.py
```

运行器还复用已有 `run_motion_rescue_controls.py`/`run_steady_translation_scope.py`/`run_residual_entry_controls.py`/`run_mt_spatial_controls.py`及其依赖。保留现有冻结权重、模型配置、原刺激包和配套元数据，无需上传训练数据或训练新权重。

如果服务器没有本机CPU源实验，先在GPU生成同协议基线及V1，再回放该GPU V1。不要把本机CPU基线标成CUDA配对基线：

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
python tools/run_steady_translation_scope.py --suite pilot --backend torch --device cuda --record-v1
python tools/run_no_gate_controls.py --reuse-scope experiments/validation/<上一步打印的实际scope运行ID>
python tools/analyze_no_gate_controls.py --run experiments/validation/<无门控实际运行ID>
```

此复现为可选，当前结论先依据本机完整配对，不要求立即重跑所有KITTI。

## 本机实测结论（2026-11-24）

12组已完成，图表与完整前后表位于 `outputs/comparisons/localization/20261124_140027__no_gate_controls__v01/REPORT.md`。

九组运动条件等权候选MAE1.858→2.188°，正式有效180→132/180。三个静止组（包括预热）误发布0→0/120。旧保留像素被删除0，原可靠性概率最大差0。主版本未修改、无门控候选未启用。

地面−7°、0°、+7°候选MAE分别4.48→6.17°、3.88→5.17°、1.40→1.51°；正式有效分别20→2、20→3、20→7/20。局部覆盖约73%→94%，局部平均方向误差分别19.27→19.27°、19.90→19.36°、19.46→18.71°。局部均值稍改善并不等于完整场适合航向估计。

三地面组被拒绝的18/17/13帧，原因全部是geometry_excess，不是证据不足、活动覆盖不足或模板绝对分数不足。该指标检查当前径向模板相对同向运动解释的优势。关闭门控后，这项优势不足；水平展开斜率仍仅约0.72/0.72/0.75，未恢复到1。该现象定位到MT完整方向场/投票对几何判据的支持不足，不独立证明MSTd模板算法有错。

平面三组候选误差均小幅下降，随机点三组两组改善、一组退化。因此旧门控会误删可用信息，也筛掉了一部分影响全局估计的投票，不能概括为所有场景都应该保留或删除。静止组未出现新增正式误报，本轮不能以防静止误报作为保留旧门控的实验证据；局部静态MT证据仍存在，不能将未发布航向写成MT零响应。

**当前固定模型不宜直接整体删除旧门控。** 这不是新权重训练退步，方向权重没有改；它是暴露旧拒绝区后的单因素对照结果。先保留主配置，停止将简单补回/全开当作已通过改进。后续若开发新版方向可靠性软投票，应在独立训练/校准数据上建立，保留完整MT场，不用GT实际选点，不降低MSTd阈值，并要求地面三个航向同时改善误差和有效率。

## 判断规则

覆盖增加不能单独证明改进。需同时检查：三个航向的候选/正式误差及有效率、静止误报、局部方向误差、水平展开斜率和不同位移区间。直接删除失败，只说明在当前固定方向/幅度/可靠性/MSTd设置下整体去掉硬掩码不能改善结果，不能据此声称旧门控最佳、也不能归咎于MSTd自身。真值不用于实际选点，不调整MSTd门槛，不按测试集挑门控阈值。
