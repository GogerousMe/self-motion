# 第四阶段 MSTd→MT 航向反馈

2026-11-17。开发前版本已提交并推送到 main，提交为 b387932a55664d1367953f04d9c50b79c00a0081。

## 实现及参数

本阶段使用当前连续活动 MSTd 群体调节脉冲 MT-E。MSTd 每个神经 tick 更新一次。反馈进入独立的快兴奋性电导状态，随后参与 MT-E 的 Izhikevich 膜电位更新。

每个航向模板在每个位置的二维单位向量与八个 MT 方向单位向量做点积，负值截为零，得到 W[h,d,y,x]。模板中心的零向量对应零反馈亲和度。方向坐标沿用图像 x 向右、y 向下及 projection 配置的顺序。

当前 MSTd 活动乘以逐模板几何支持掩码，再归一化为 q[h]。群体反馈 F[d,y,x] 为 q 加权的 W。winner 模式只保留当前 MSTd 活动最大模板。并列活动使用首个索引。

反馈门控复用 geometry_support 的四个检查，输入强度、活跃位置比例、当前竞争胜者的模板分数及超过均匀运动解释的几何支持。持续有效时间默认 0ms，也提供 100ms 候选。任何一 tick 无效即重新计时。门控依据当前模型响应。

每 tick 的电导增量按以下公式计算。

```text
generated = dt_ms * min(gain_per_ms * F, max_increment_per_ms) * gate
```

默认增益为 0.001/ms，上限为 0.01/ms，均为工程候选。gain_per_ms 与 max_increment_per_ms 采用项目有效电导单位每毫秒。W 和 q 为无量纲。所保存 generated 的单位为每 tick 的有效电导增量。反馈电导沿用 spiking.tau_exc_ms，默认 5ms。

反馈在 tick 末、MSTd 更新之后生成，进入现有 spiking.feedback_delay_ticks 延迟线。延迟为 1 时，tick k 产生的信号最早在 k+1 到达。无效时停止生成，队列中已生成的信号继续到达，已有电导指数衰减。现有 set_feedback 回调与该通路可叠加，arrived 和 conductance 记录两者合计。

heading_feedback.enabled 默认 false。启用需使用 python_spiking、开启 MT/MSTd 和 geometry_support。无相机内参时仍可检查像素空间反馈，标定航向的报告沿用既有内参要求。gain=0 保留设备侧门控与监控，作为开关复现对照。MT 方向竞争仍按本轮参考关闭，MSTd 动态参数沿用第三阶段 reference。

反馈与门控的 tick 计算停留在 NumPy 或 torch 选定设备。内置反馈沿用 CUDA 数值检查的帧末汇总机制。现有通用 Python 回调保持原接口。

## 同步到服务器

从 code 根目录同步以下修改文件及新增文件，保留现有 src、configs、tools、tests 的目录结构。

```text
src/mstd/heading_feedback.py
src/mstd/model.py
src/mstd/tensor_pipeline.py
src/mstd/validity.py
src/mstd/monitors.py
src/mstd/v1.py
configs/model_python_spiking_feedback32_v01.json
configs/model_python_spiking_spatial_feedback32_v01.json
tools/run_heading_feedback_controls.py
tools/run_heading_feedback_end_to_end.py
tools/render_heading_feedback.py
tests/test_heading_feedback.py
docs/MSTD_MT_FEEDBACK_STAGE4_V01.md
```

Python 依赖沿用当前模型环境，MP4 渲染使用 Pillow 与系统 ffmpeg。首次先运行机制检查。

```bash
cd /data/workspace/WYQ/mstd/code
PYTHONPATH=src python -m unittest discover -s tests -p 'test_heading_feedback.py' -v
```

## 第一轮理想场验证

```bash
python tools/run_heading_feedback_controls.py --backend torch --device cuda --plan-only
python tools/run_heading_feedback_controls.py --backend torch --device cuda
```

脚本创建全新 experiments/validation/<北京时间>__heading_feedback_ideal_32x32_f000100__py_rate_cuda__r01。检查 static、random、hold、step、sweep、occlusion、uniform 和 noise_stop，包含零增益、群体小增益、持续有效 100ms 及 winner 对照。每帧 50ms，内部逐 1ms 更新，保留所有 tick 的门控、生成、到达和电导状态。

这组实验的 MT 向量是给定的理想场，检查映射、门控和传输时序。完整反馈对 MT 神经元及航向的影响由下面的正常模型对照测量。static 在这里表示零运动证据，静止纹理必须另用真实静止图像经过 V1 与 MT 检查。

summary.json 的 passed 汇总增量上限、零增益静默、无航向条件门控关闭，以及受支持航向能够产生非零反馈。延迟、持续门控、停止后衰减与开关复现另由 test_heading_feedback.py 检查。成功完成的 artifact.status 与 passed 分别记录运行完整性及这些机制检查。

## 第二轮同一 V1 输入的闭环对照

先用已有 KITTI04 的基线 V1 录制，保证所有反馈条件接收相同 V1 帧序。以下命令在原目录完整存在时可直接执行。

```bash
python tools/run_heading_feedback_end_to_end.py \
  --v1-recording experiments/validation/20261117_131001__mstd_temporal_image__py_spike_cuda__s0043__r01/baseline/reference/monitors/v1 \
  --config configs/model_python_spiking_feedback32_v01.json \
  --intrinsics input/stimuli/natural/kitti/kitti04_f000153_f000232__160x48__f000080__dt104ms__gray_resize__v01/intrinsics.json \
  --frame-ms 104 --backend torch --device cuda \
  --parent-run-id 20261117_131001__mstd_temporal_image__py_spike_cuda__s0043__r01 \
  --stimulus-id kitti04_f000153_f000232__160x48__f000080__dt104ms__gray_resize__v01 \
  --plan-only
```

核对计划后去掉 --plan-only 运行。脚本默认比较 baseline、spatial_only 两个 MT 分支与 off、zero_gain、population_g001、population_hold100 四种反馈设置，共 8 个子运行。substeps=32、seed=43，MSTd 动力学与其他参数在分支内保持相同。

若希望直接从 DAT 开始，可将 --v1-recording 换成 --stimulus 和实际 DAT 路径。首个 off 运行计算并保存 V1，其余条件重放同一份 V1。V1 的帧间隔与 frame-ms 必须一致。原始 V1 录制须包含每一帧。

输出保存到 experiments/validation/<北京时间>__heading_feedback_image_<宽>x<高>_f<六位帧数>__py_spike_cuda__s0043__r01，子目录按 <MT分支>/<反馈条件>。每个子目录保留完整 config、report、estimates、原生监视器与 artifact。summary.json 记录稳定窗口有效帧数、MT 实际平均放电率、逐 tick 门控占比、反馈峰值和响应哈希。zero_gain 必须与对应 off 的 MT 活动及 MSTd estimates 逐字节一致。

重复该流程覆盖已冻结的 KITTI 静止帧、八方向不同速度纹理、受控非零航向，以及 KITTI01/08。选择参数后冻结，在独立种子和片段复验。通过 --variants 可额外指定 population_g005、winner_g001。比较条件必须包含 off。

## 需要分析的结果

- 静止图像是否出现新增误报，门控有无短暂开启，以及已有电导何时消退。
- 动态 MT 的局部方向误差、覆盖率、方向选择性及实际放电率，与同一输入、同一 MT 分支的 off 配对比较。
- MSTd 有效输出率、共同有效帧的航向误差、全部候选误差、切换及恢复延迟。KITTI 真值仅用于独立评价。
- 反馈是否增加错误航向偏好，以及增益、持续门控和 winner 模式的差异。
- 16/32 子步的数值敏感性与执行开销。首轮批处理固定 32 子步，其他积分设置可通过正常入口配置单独检查。

真实片段接近直行，仍需同时报告恒 0° 参考误差。当前控制脚本汇总的有效率与放电率需要结合航向真值及局部方向诊断完成效果判断。

## 原生监视器与 MP4

开启 monitors.heading_feedback 后新增以下原生数组。

| 监视器 | 含义 |
|---|---|
| heading_feedback_ticks | 每个神经 tick 的门控、输入强度、胜者、生成增量、到达增量和电导统计 |
| heading_feedback_support | 当前支持模板群体的八方向亲和度混合 |
| heading_feedback_weights | 支持模板的归一化活动 q |
| heading_feedback_generated | 帧末 tick 生成的八方向电导增量 |
| heading_feedback_arrived | 帧末 tick 到达的八方向电导增量 |
| heading_feedback_conductance | 帧末反馈兴奋性电导状态 |

帧监视器遵从 every_n_frames，ticks 监视器始终保存全部神经 tick。其 metadata 保存字段名、逐字段单位、tick 时间戳与索引。可视化时需区分帧内平均放电率与帧末反馈快照。

```bash
python tools/render_heading_feedback.py \
  --run experiments/validation/<本轮运行ID>/baseline/population_g001
```

可追加 --stimulus <原DAT路径> 展示匹配输入，脚本核对实际刺激 SHA256。MP4、抽帧 PNG、video_config.json 和 artifact.json 保存在 outputs/visualizations/feedback/<子运行ID>/<北京时间>__feedback__v01。视频展示 MSTd 活动、按 projection 顺序排列的八方向 MT 实际 Hz、反馈生成增量和反馈电导，各行使用固定色标，保留实际帧号和时间。

## 当前验证边界

本机机制检查已覆盖 NumPy 与 torch CPU。服务器 CUDA、真实纹理及 KITTI 的闭环收益需要本轮新增对照输出确认。MSTd 继续采用连续活动方程，当前功能目标为改善局部运动表示与航向稳定性，速度和完整位姿估计沿用后续开发计划。

## 本机实测记录

- 完整项目回归运行 155 项，结果 OK，其中 2 项 CUDA 检查因本机无可用 GPU 跳过。第四阶段专项包含 15 项，涵盖时序、方向映射、门控、数值范围、监控被动性、零增益复现和实际 MT 膜电位改变。设备侧胜者分数通过 gather 读取，CPU profiler 检查 tick 内没有标量提取操作。V1 只读录制缓冲在转换为 torch 数组前建立自有存储。
- NumPy 理想场运行保存于 experiments/validation/20261117_171615__heading_feedback_ideal_16x16_f000080__py_rate_cpu__r01，八类输入、四种设置共 32 组完成。静止、随机方向、均匀运动及停止窗口的门控关闭。该理想场静止条件使用零运动证据。
- torch CPU 独立种子 44 的复查保存于 experiments/validation/20261117_173011__heading_feedback_ideal_16x16_f000080__py_rate_cpu__r01，覆盖 hold、uniform、noise_stop，共 12 组。
- 正常图像入口保存于 experiments/validation/20261117_172110__heading_feedback_image__py_spike_cpu__s0043__r01，共 8 组。输入为 19×19、12 帧、10ms 间隔的平移光栅小夹具。两个 MT 分支的零增益与 off 的 MT 活动和 MSTd estimates 哈希均一致。该夹具的反馈门控保持关闭。
- 修复只读 V1 缓冲后的 torch CPU 重放检查保存于 experiments/validation/20261117_173930__heading_feedback_image_19x19_f000004__py_spike_cpu__s0043__r01，包含 off、zero_gain、population_g001。三组完成，零增益配对复现通过。
- 小夹具用于检查图像入口、V1 重放、配对输出和展示流程。KITTI 航向误差是否降低，需要上述服务器真实片段对照结果确认。
