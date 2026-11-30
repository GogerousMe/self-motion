# MT方向读出5×5候选与本轮CUDA基线

2026-11-18。原运行20261118_205709__layer_localization_r1__py_spike_cuda__s0043__r01是六条件的逐层定位基线。空间整合、附加方向竞争和反馈关闭，MT方向读出半径为0。该运行提供本轮候选的配对来源。

## 已确认的结果

| 条件 | 基线正式航向MAE | 基线航向接受率 |
|---|---|---|
| +7° | 1.121° | 100% |
| −7° | 1.264° | 100% |
| 0° | 1.707° | 100% |
| 静止 | 无定义 | 0% |

理想MSTd的±7°误差约0.098°，0°误差为0。两组平行纹理的航向接受率为0。

两组随机纹理的V1连续投影局部误差约42.69°、46.41°，MT迹线局部误差约40.94°、43.70°。同窗口采样输入与MT输出的共同位置误差变化分别约+0.80°、−0.41°。最早的大局部方向偏差位于连续投影读出。

## 同一批真实MT活动的离线5×5检查

| 条件 | 原局部MAE | 5×5局部MAE | 原覆盖率 | 5×5覆盖率 |
|---|---|---|---|---|
| 右向纹理 | 40.94° | 15.76° | 97.15% | 99.99% |
| 右下纹理 | 43.70° | 16.53° | 96.58% | 99.78% |
| +7°图像点位置 | 34.95° | 16.17° | 90.18% | 86.47% |
| −7°图像点位置 | 34.48° | 16.32° | 89.92% | 86.58% |
| 0°图像点位置 | 37.21° | 16.29° | 89.46% | 83.50% |

静止点位置的局部方向误报比例从76.72%降至3.75%。静止的航向接受率单独评价。点云条件的局部覆盖率有所下降，后续同时评价方向误差与覆盖率。

离线比较使用保存的MT活动，候选MSTd结果待逐tick重放。纹理的局部开发目标为MAE≤22.5°且覆盖率≥95%。

## 实际接入的位置

每个神经tick按以下顺序执行。

1. MT-E/I更新并生成脉冲。
2. 更新原有20ms指数放电迹线。
3. 将迹线归一化为八方向活动。
4. 对每个方向活动做固定5×5均值，边界按实际支持像素数归一化。
5. 用整合后的活动生成向量和证据，送入MSTd的时间竞争与有效性判据。

配置字段mt_readout_radius为0时采用原读出，为2时采用5×5候选。该字段默认为0。源神经元放电率与原生迹线单独记录，候选额外保存mt_unpooled_readout_activity。mt_readout_activity保存实际送给MSTd的方向活动。

回归检查覆盖常量场、边界、旋转与通道置换等变性、NumPy/torch CPU，以及正常模型入口中MT放电和整合前活动的逐值一致性。MSTd模板分数由实际整合后向量复算核对。

## 上传文件

本机根目录D:/A_Gorger/program/MSTD/code，服务器根目录/data/workspace/WYQ/mstd/code。

```text
src/mstd/readout_pooling.py
src/mstd/spiking_mt.py
src/mstd/model.py
src/mstd/monitors.py
tools/run_mt_readout_pooling_controls.py
tools/run_layer_localization.py
docs/MT_READOUT_POOLING_V01.md
```

服务器沿用刚执行第一轮时的其他源码、配置及输入包。候选重放原运行每个条件的monitors/v1。包含KITTI时需要之前两次320×96运行的baseline/off/monitors/v1及对应输入包。KITTI局部方向使用已有Farneback诊断依赖opencv-python-headless。

执行前可用python -c "import cv2"核对该依赖。缺少时先执行python -m pip install opencv-python-headless。工具会在启动模型前检查KITTI参考依赖。

## 一次配对运行

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code

python tools/run_mt_readout_pooling_controls.py \
  --source-run experiments/validation/20261118_205709__layer_localization_r1__py_spike_cuda__s0043__r01 \
  --include-kitti \
  --plan-only

python tools/run_mt_readout_pooling_controls.py \
  --source-run experiments/validation/20261118_205709__layer_localization_r1__py_spike_cuda__s0043__r01 \
  --include-kitti \
  --backend torch --device cuda
```

该命令覆盖原六条件以及KITTI00、04两个320×96片段，共八个条件。默认复用本次半径0的实际录制，逐tick运行半径2候选。

执行器核对候选和基线的MT-E/I帧内放电率、原生迹线及整合前活动的哈希。源录制出现环境或版本差异时，自动在同一环境重新生成半径0基线，再执行身份检查。summary.json记录baseline_recomputed及neural_identity。

## 返回内容与验收

输出为experiments/validation/<时间>__mt_readout_pool_r0_r2__cuda__s0043__r01，终端打印OUTPUT。将完整父目录复制回来。

REPORT.md和summary.json给出原读出与候选的局部误差、覆盖率、静态误报、正式航向误差、有效率，以及共同有效帧的航向误差。候选的实际MSTd活动和估计保存在各条件readout_r2子目录。

首项验收是两组纹理的局部MAE与覆盖率，随后检查±7°、0°、静止和KITTI航向。KITTI同时报告恒0°基线与候选全帧误差。候选的默认启用决策依完整配对结果。

## 本机代码核对

六项回归通过，覆盖正常模型输入、边界及等变性、NumPy/torch CPU一致性和监视器语义。另通过正常模拟入口执行了21帧CPU短检，评价帧为1帧，仅用于检查运行链路。CPU短检自动重建同环境半径0基线后，MT-E/I放电率、原生迹线及整合前活动的四项身份核对全部为真。

候选完整CUDA逐tick重放仍待服务器执行。已有八条件离线报告的候选航向列明确标为待重放。
