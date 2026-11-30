# 下一轮MT验证与局部WTA诊断

2026-11-18。以下路径均相对项目的code目录。当前执行顺序为320×96完整回路对照，再分析同一份MT活动的不同方向读出。

## WTA在当前模型中的位置

MT在每个像素位置保留八个方向通道。已有mt_competition实现了局部跨方向E/I竞争，包含兴奋、抑制及延迟。此前参数的纹理对照中，竞争分支的局部方向误差在32个条件中的31个条件增大，静态放电率约降低4.49%。继续加强竞争需要同时检查动态方向选择性。

硬WTA在每个位置选出一个最强方向。获胜通道正确时，方向图可能更集中。获胜通道有偏差时，误差也会被保留。八方向硬选择还会将角度量化到45°间隔。连续运动方向可由多个相邻通道共同编码。

本轮新增src/mstd/mt_wta.py和tools/analyze_mt_wta.py，从已录制的MT活动计算群体向量、局部硬WTA和置信门控WTA。神经元级WTA的实现及其闭环航向收益属于后续实验。本轮读出诊断评估获胜通道的可靠性。

## 已有KITTI04的试算

源运行是20261118_001404__heading_feedback_image_160x48_f000080__py_spike_cuda__s0043__r01/baseline/off。预热20帧，参照为冻结参数的相邻图像Farneback方向，保留MT原有因果滤波延迟。

| 共同位置上的读出 | 平均方向差 | 像素样本数 |
|---|---|---|
| 群体向量 | 62.3450° | 153595 |
| 硬WTA | 67.1197° | 153595 |
| 门控位置上的群体向量 | 63.0534° | 96218 |
| 门控WTA | 67.2025° | 96218 |

硬WTA对参考有效位置的覆盖率87.88%，门控WTA为55.05%。门控基于原始八方向活动的证据、一致性、峰值占比及前两名间隔，默认阈值分别为0.05、0.2、0.25、0.05。并列最大及静默位置拒绝读出。阈值是固定的诊断候选。

该诊断参照自身包含光流估计误差。结果支持继续检查最强通道的准确性，后续结合已知运动刺激及稠密流真值判断方向编码。MSTd航向改善需要完整回路评分。

## 立即运行的实验

先跑两个320×96片段，每段运行baseline和spatial_only两个分支，共四个子运行。

| 刺激 | 帧数 | 目的 |
|---|---|---|
| KITTI00 1453–1530 | 78 | 增加一个真实近直行场景，观察分辨率敏感性 |
| KITTI04 153–232 | 80 | 与已有160×48同源响应比较 |

每个片段先从图像计算V1，第二分支重放同一份V1。两分支使用相同seed43、32子步、104ms帧间隔、20帧预热。mt_competition关闭，heading_feedback使用off。MSTd使用现有连续活动处理。模型配置为configs/model_python_spiking_feedback32_v01.json。

分辨率翻倍时，同一物理运动的像素位移也增大。当前空间核按像素定义，这轮记录固定参数下的分辨率敏感性。后续速度覆盖和感受野尺度校准单独登记。

### 上传清单

本机根目录D:/A_Gorger/program/MSTD/code，服务器根目录/data/workspace/WYQ/mstd/code。直接复制以下相对路径到服务器对应位置。

运行脚本及配置依赖沿用已完成第四阶段实验的代码版本。同步以下三个入口文件和配置，可核对服务器运行参数。

```text
tools/run_mt_resolution_baselines.sh
tools/run_heading_feedback_end_to_end.py
tools/run_mt_spatial_controls.py
configs/model_python_spiking_feedback32_v01.json
```

两个刺激目录整目录复制，包含DAT、.dat.json、intrinsics.json、truth.jsonl、frame_map.csv、artifact.json和预览。

```text
input/stimuli/natural/kitti/kitti00_f001453_f001530__320x96__f000078__dt104ms__gray_resize__v01/
input/stimuli/natural/kitti/kitti04_f000153_f000232__320x96__f000080__dt104ms__gray_resize__v01/
```

在服务器执行离线WTA诊断时，再同步以下文件。

```text
src/mstd/mt_wta.py
tools/analyze_mt_wta.py
examples/compare_mt_flow_regions.py
tests/test_mt_wta.py
docs/NEXT_MT_VALIDATION_RUN_V01.md
```

### GPU命令

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
bash tools/run_mt_resolution_baselines.sh --plan-only
bash tools/run_mt_resolution_baselines.sh
```

计划命令打印两份运行方案。正式命令依次处理两段图像，各生成一个带北京时间的父目录。目录名沿用现有heading_feedback_image运行器，具体variants在plan.json中记录为off。

```text
experiments/validation/<时间>__heading_feedback_image_320x96_f000078__py_spike_cuda__s0043__r01/
experiments/validation/<时间>__heading_feedback_image_320x96_f000080__py_spike_cuda__s0043__r01/
```

每个父目录包含baseline/off和spatial_only/off。运行结束打印OUTPUT及实际路径。复制这两个完整父目录回来，保留plan.json、summary.json、artifact.json，以及子运行的配置、报告、估计和监视器数据。

### 离线WTA诊断命令

可在服务器运行，也可以在响应复制回本机后运行。需要numpy、Pillow和OpenCV。运行环境缺少cv2时执行python -m pip install opencv-python-headless Pillow。

下例RUN填正式命令打印的KITTI04父目录路径。SID是上传的对应刺激目录名。

```bash
RUN=experiments/validation/实际的KITTI04父目录名
SID=kitti04_f000153_f000232__320x96__f000080__dt104ms__gray_resize__v01
for BRANCH in baseline spatial_only
do
  python tools/analyze_mt_wta.py \
    --recording "$RUN/$BRANCH/off" \
    --stimulus "input/stimuli/natural/kitti/$SID/$SID.dat"
done
```

KITTI00使用其父运行目录及kitti00_f001453_f001530__320x96__f000078__dt104ms__gray_resize__v01。诊断输出自动写入outputs/comparisons/mt_wta/<时间>__mt_wta_readout_320x96_f帧数__v01，含REPORT.md、metrics.json、per_frame.json、readout_directions.png和artifact.json。

## 回来后检查什么

1. 先检查完整性、输入哈希、源帧与内参、原生形状、帧数，以及两分支V1重放哈希一致性。
2. MT同时看八方向活动、局部方向差与覆盖率、平均放电率。比较群体读出与WTA时固定同一批位置，另报拒绝比例。
3. MSTd同时看正式有效航向MAE、有效覆盖率、全帧候选、恒0°基线和时间曲线。这两段属于近直行开发片段，非零航向能力继续依靠有覆盖的刺激验证。
4. 分辨率对照的图像参考质量也随尺寸变化。各尺寸WTA与群体读出可做内部配对，跨尺寸结论结合统一参考和GT进一步确认。
5. 若获胜方向本身不可靠，继续定位V1/MT速度覆盖、空间尺度和E/I时序。获得稳定方向证据后，再用静态纹理、八方向多速度及连续切换验证神经竞争候选，最后评价完整MSTd航向。

本轮代码验证覆盖五项WTA单元测试和正常入口计划检查。320×96完整GPU响应待服务器运行后评分。
