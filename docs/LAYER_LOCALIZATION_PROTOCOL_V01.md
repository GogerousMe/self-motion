# 三轮逐层运动编码定位

2026-11-18。本轮冻结现有32积分子步基础配置，先定位偏差来源，再安排候选修改的配对验证。

## 固定条件

- 输入帧、内参、外部真值、配置和关键源码均保存哈希。
- MT基础E/I保持现有实现。空间整合、附加方向竞争、MSTd反馈关闭。
- 首轮种子43，积分dt为1ms、每tick32子步。关键条件随后用44和45复核。
- 受控图像50ms/帧，KITTI沿用104ms/帧。评价剔除前20帧，方向切换另列瞬态统计。
- CPU与CUDA使用各自实际后端和随机采样实现记录。跨后端的样本序列另行解释。

## 五个观测位置对应四步检查

| 检查 | 保存内容 | 评价 |
|---|---|---|
| 理想平移光流进入MSTd | 同内参0.5强度满场向量、逐tick竞争、帧末候选和有效性 | 几何、动态及读出自洽性 |
| 图像经过V1后连续投影 | 带符号驱动、整流归一化活动 | 局部方向、位移分组、瞬时模板候选 |
| 同一实际V1采样事件进入投影与MT | 采样帧内投影、20ms迹线投影、实际MT帧内率和帧末迹线 | 采样与神经转换的配对误差 |
| 实际MT进入MSTd | 瞬时模板分数、实际动态活动和发布结果 | 输入偏差、峰值保留与门控拒绝 |

五个方向读出依次为v1_continuous、v1_sampled_frame、v1_sampled_trace、mt_frame、mt_trace。

连续投影保留加权带符号中间量。方向评分使用其整流后活动，投影输入增益沿用当前MT的输入权重。采样分支使用正常模型实际抽取的V1事件，保留每bin多事件计数。

新增simulate(settings, spike_observer_factory=...)连接正常模型已有的被动脉冲观测器。没有设置工厂时沿用原有入口。已有脉冲文件记录与外部观察可以同时使用。回归测试逐字节比较监视器、估计和脉冲事件。

## 真值、位置与时间

相机航向为atan2(Tx,Tz)，局部图像方向为atan2(dv,du)。静止条件的方向与航向记为无定义，评价活动残留及有效航向误报。

点云图像通过持久点ID建立前一帧到当前帧的位移对应，在当前点的投影位置对各层双线性采样。新生点、离场点与无对应点剔除。首轮边界为6像素，位移小于0.05像素的位置从运动方向评分剔除。严格零位移样本计入静态误报，低于阈值的非零运动单独排除。

第二轮在160×48的共同视野坐标上取样。320×96的坐标按(u+0.5)×2−0.5映射，位移门槛同步扩大到0.1像素。点云的采样点ID、视野边界及角运动门槛匹配。平移纹理采用同一160网格位置在两种活动场中采样。位移分组仍记录原生像素单位。

MT帧内率覆盖整个输入帧。MT帧末迹线具有20ms指数记忆。MSTd按1ms tick接收实际MT活动。保留原生滤波及神经延迟，记录input_timestamp_s和available_timestamp_s。

## 输入包

```text
input/stimuli/selfmotion/layer_localization__mixed__dt50ms__v01/
  manifest.json
  artifact.json
  verification.json
  <case>.dat
  <case>.dat.json
  <case>.truth.jsonl
  preview/plus7_scale_pair.mp4
```

DAT沿用25字节VisualStimulus头与uint8灰度像素。字幕和真值保存在外部文件。

### 第一轮共6条件

- r1_cloud_right7与r1_cloud_left7复用场景211的严格镜像80×80刺激，80帧。
- r1_cloud_zero与r1_cloud_static复用场景97的0°和静止刺激，80帧。
- r1_texture_d000_s1与r1_texture_d045_s1采用既有seed0周期平移纹理生成规则，80×80、1像素/帧、40帧。

不同场景分别与自身真值比较。镜像条件共享场景。第一轮以重现旧条件、定位转换步骤为目标。

### 第二轮共66条件

- 同一场景211的0°、±7°、静止图像，在160×48和320×96各生成一份，共8条件。通过同一320主场景渲染后采样，记录匹配内参、点ID与位移。
- 同一主纹理的八方向、三档角运动速度、静止、连续方向切换，两种分辨率共52条件。160尺寸速度为0.5、1、2像素/帧，320对应1、2、4像素/帧。
- 额外6条件让320尺寸保持与160相同的像素位移，覆盖0°和45°、三档速度，用于检查像素速度调谐。

整包共72条件。批处理脚本的第二轮优先运行9个定位条件，包含+7°配对、静止配对、两档右向运动和相同像素位移对照。完整66条件在定位后用于范围验证。

### 第三轮

重放已收到KITTI00和04的320×96 V1响应。每层读出沿用同一批实际V1采样事件。航向使用外部位姿参考，局部方向使用Farneback诊断。其来源及局限单独记录。

## 上传到服务器

以服务器已经运行第四阶段源码为基础，同步以下相对路径到/data/workspace/WYQ/mstd/code。

```text
src/mstd/localization.py
src/mstd/simulation.py
tools/run_layer_localization.py
tools/run_layer_localization_stages.sh
tools/review_layer_localization.py
tools/verify_layer_localization.py
tools/run_mt_spatial_controls.py
examples/compare_mt_flow_regions.py
configs/model_python_spiking_feedback32_v01.json
configs/v1_projection.json
docs/LAYER_LOCALIZATION_PROTOCOL_V01.md
input/stimuli/selfmotion/layer_localization__mixed__dt50ms__v01/
```

输入包整目录复制。prepare_layer_localization.py与verify_layer_localization.py保存制作及核对逻辑，复制已生成输入包后可直接运行模型。第三轮需要已有KITTI输入包及两次320×96父运行的baseline/off/monitors/v1。

## 执行顺序

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
python tools/verify_layer_localization.py
bash tools/run_layer_localization_stages.sh 1 --plan-only
bash tools/run_layer_localization_stages.sh 1
```

第一轮返回后，先看逐层误差和采样误差增量，再安排第二轮重点条件。

```bash
bash tools/run_layer_localization_stages.sh 2 --plan-only
bash tools/run_layer_localization_stages.sh 2
```

需要完整第二轮矩阵时使用以下入口。

```bash
python tools/run_layer_localization.py --phase 2 --backend torch --device cuda
```

第三轮复核KITTI。

```bash
bash tools/run_layer_localization_stages.sh 3 --plan-only
bash tools/run_layer_localization_stages.sh 3
```

第三轮局部图像参考需要opencv-python-headless。可视化工具需要matplotlib，响应也可以复制回本机生成曲线。

```bash
python tools/review_layer_localization.py --run experiments/validation/实际父目录
```

关键条件换种子时追加--seed 44或--seed 45，保留新输出目录及配置。

## 输出与评测

```text
experiments/validation/<时间>__layer_localization_r<阶段>__py_spike_cuda__s0043__r01/
  plan.json
  artifact.json
  summary.json
  localization.csv
  <case>/
    model_config.json
    model_report.json
    estimates.jsonl
    localization.json
    monitors/
    diagnostics/
      per_frame.jsonl
      v1_signed_drive/
      v1_continuous/
      v1_sampled_frame/
      v1_sampled_trace/
      mt_frame/
      timing/
```

mt_trace使用正常监视器mt_readout_activity保存。timing记录每tick的E/I脉冲总数、E/I电导均值、I输入驱动、MSTd模板分数和竞争活动。

每个条件分别报告局部误差、覆盖率、正确且有效比例、像素位移分组、瞬时航向、实际动态候选和正式输出有效率。共同位置比较至少包含连续投影对采样帧投影、采样迹线对MT迹线、MT帧内对MT迹线。

恢复延迟的诊断条件为切换后连续3帧局部MAE≤22.5°、覆盖率≥80%，延迟按实际可用时间计算。正式航向验收目标继续参见HEADING_VALIDATION_PROTOCOL_V01.md。

review工具在outputs/comparisons/localization创建每条件一张曲线图与REPORT.md。固定阈值触发项用于下一次检查，因果归属通过多种子与单因素配对消融确认。

本机CPU子集、服务器CUDA复核与完整矩阵各自记录完成状态。父运行部分完成时，仅对具有完整报告的子条件生成选定分析。

## 本机已完成的首批定位

完整+7°条件使用torch/cpu、种子43、32子步，80帧。原运行20261118_195220__layer_localization_r1__py_spike_cpu__s0043__r01中的r1_cloud_right7已完成，父目录标为partial，保留被中断的left7部分记录，其余首轮条件由CUDA复核。

剔除前20帧后，实际MT→MSTd正式航向MAE为1.163°，有效率100%。同内参理想满场输入MAE为0.098°。当前CPU配置下的+7°条件获得了正确符号与较小航向误差。历史4子步CUDA结果与本轮32子步CPU结果的差异，需要同后端配对进一步核对。

两个完整平移纹理条件使用numpy/cpu、种子43、32子步，每条件40帧。原运行20261118_201140__layer_localization_r1__py_spike_cpu__s0043__r01已完成。

| 已知图像方向 | V1连续投影局部MAE | MT帧内局部MAE | MT迹线局部MAE | MT迹线整幅方向MAE |
|---|---|---|---|---|
| 0° | 42.693° | 43.628° | 40.912° | 0.341° |
| 45° | 46.407° | 46.038° | 43.488° | 1.181° |

采样迹线与MT迹线的共同位置比较，0°条件从39.975°变为40.696°，45°条件从43.759°变为43.218°。两组平行纹理在稳态的MSTd接受比例均为0。

较大的逐位置方向差已在连续投影输出出现。整幅平均方向较准确，后续通过第二轮的配对尺度和速度条件进一步检查V1尺度覆盖、投影读出及局部空间整合。当前证据支持优先检查这些环节。

第一轮复现原80×80条件，第二轮在新的共同相机视场中开展160×48与320×96配对。跨轮误差报告各自几何条件。

输入72个条件的原生头、像素/真值哈希、静止像素一致性与镜像关系均已核对，解析位移最大残差约1.71e−13像素。11项诊断和正常入口回归通过，包括UTF8/BOM及中文文件名的正常命令入口。第二、三轮的CUDA响应仍待运行。
