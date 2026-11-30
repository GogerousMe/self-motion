# AirSim时间补偿：冻结候选与新轨迹独立验收

2026-11-30修订。AirSimNH运行在服务器上，采集、DAT转换和神经模型运行都可在服务器执行；无需把AirSim迁移到Windows本机。只回答：修复时间接口后，能否在新的运动变化中减少延迟和尖峰，同时保持稳态表现。正常模型入口暂不变。

## 当前完成到哪里

- 候选为 `tools/prototypes/time_aware_rotation_v02.py`，原补偿参照为 `tools/prototypes/rotation_constrained_mt_v02.py`。旋转观察器仍为image_relative_yaw_v03。
- 候选在变化不明显时保留中位数去噪；变化超过残差噪声代理时，按照4帧观察窗口的有效时间拟合角速度。分别积分到中心图像c的前后区间c→c−1、c→c+1，使用有限旋转投影，与对称图像位移使用同一空间起点和时间窗口。局部线性变化仍是近似，不能声称完全消除任意非线性变化误差。
- c=p−4不变；观测端点最多p−1，输入均在输出p时可用；保留神经延迟。原生MT模长、可靠性、空间支持、V1/MT权重、MSTd和发布门槛冻结。
- 推理只使用图像估计旋转、图像像素运动尺度及原MT响应；不接收运动标签、深度、真值速度、航向或旋转。角速度敏感度和拟合残差不是校准概率。
- 开发回归：`experiments/validation/20261129_225320__time_aware_rotation_v02__numpy_cpu__r01`。左/右反向中心MAE约0.943°/0.991°，当前MAE约1.306°/1.490°；原补偿当前为2.293°/2.239°。移动组80/80有效，静止及纯旋转0误发布。+7°纯平移0.568°→0.653°，仍有尖峰，完整数字留在该运行。
- 独立数值轨迹中，匀速噪声MAE原0.0373°/s、候选0.0412°/s；平滑反向0.3415°/s→0.0631°/s。保留去噪不等于每个噪声样本都更优。
- 8项测试和采集预检通过；没有新采集、新模型响应或独立精度结论。旧九组和此前反向片段均只作开发回归。

部署冻结记录：`configs/prototypes/time_interface_freeze_v02.json`，88项SHA及快照：`experiments/validation/20261130_110332__time_interface_freeze__numpy_cpu__r01`。v02仅修正Windows/Linux路径兼容和冻结文件引用；候选、参照、模型、参数、轨迹及验收阈值与首次冻结相同，已经逐项验证。原v01冻结和快照保留，未覆盖。8项原测试、2项路径测试、全部文件哈希及采集预检通过。任何文件哈希不符应停止核对，不能改哈希绕过。未提交或推送Git。

## 服务器先同步哪些内容

沿用直接复制源码的方法，无需zip。将本次项目中的`src/`、`tools/`、`configs/`、`tests/`四个目录同步到服务器`/data/workspace/WYQ/mstd/code/`下，保持相对路径。这样会包含冻结校验要求的模型文件、工具、配置和测试；已有同哈希文件无需重复替换。

精确文件/哈希清单为`docs/time_interface_server_sync_v01.json`，共91个所需文件（含冻结合同和路线依赖）。不要覆盖服务器现有`experiments/registry.csv`、`input/registry.csv`，也不要删除服务器输入、响应或采集目录。

沿用原来成功采集AirSim的Python环境；它可以不同于跑模型的mstd环境。预检依赖的旧路线证据目录应保留在服务器：

- `experiments/validation/20261126_204459_670847__airsimnh_road090_s30kmh_probe__airsim_rpc__r01`
- `experiments/validation/20261125_222213_410350__airsimnh_height_compare__airsim_rpc__r01`

它们不是新验收视频，只用于复用已核验路线/相机锚点。旧probe会逐文件校验，因此若目录不完整，不能只补一个成功标志；应同步相应完整证据。

## 新输入确实改变了什么

路线仍使用已核验road090，平移30km/h、104ms/帧，每条件100帧；原始观察图像640×192，神经输入320×96，内参按缩放匹配。11条件共1100帧。原始曝光时间戳保留；104ms是指定序列时间，不是RPC耗时。

| 条件 | 变化 |
|---|---|
| static_h000 | 静止控制 |
| translation_hm009 / translation_hp009 | 新的−9°/+9°纯平移 |
| rotation_smooth_left / rotation_linear_right | 无平移，分别使用新的平滑/线性加速偏航 |
| mixed_hm006_yp065 / mixed_hp006_ym065 | 初始−6°/+6°，恒定+0.65/−0.65°/s偏航 |
| mixed_smooth_hm003_right / mixed_smooth_hp003_left | 初始−3°/+3°，平滑加速、反向及停止 |
| mixed_linear_hm009_left / mixed_linear_hp009_right | 初始−9°/+9°，非对称线性加速、反向及停止 |

平滑轨迹节点帧为`0,24,37,53,67,79,91,99`，角速度幅值为`0,0,1.25,1.25,−1.25,−1.25,0,0`，使用smoothstep过渡，另一方向镜像。线性轨迹节点帧为`0,27,34,46,58,75,88,99`，角速度为`0,0,2,2,−1.6,−1.6,0,0`，另一方向镜像。

旧轨迹节点`0,20,30,50,60,80,90,99`未复用。变化时刻、速度幅值、加速形状及初始航向都已改变。配置为`configs/airsim/airsimnh_road090_time_acceptance_v01.json`。相机平移沿世界直线，叠加相机偏航；这是同地图新运动条件，不是车辆实际弯曲轨迹或跨地图验证。

## 采集前写定的验收线

机器判据以`configs/prototypes/time_interface_acceptance_v01.json`为准。原版和候选使用同一批输入，全部回退帧计入；不搜索最佳GT时延，不删错误位置或异常帧。

| 范围 | 固定要求 |
|---|---|
| 整段20–99帧 | 中心与当前MAE均≤2°，P95均≤5°；正式有效≥76/80 |
| 短窗口 | 每次启动/反向/停止的开始帧后8帧、结束帧后8帧，均完整评分；中心与当前MAE均≤3°，正式有效≥7/8 |
| 尖峰 | 整段最大误差中心与当前均≤6°；连续超过5°均≤2帧 |
| 恢复 | 变化段结束后，首次连续3帧正式有效且当前误差≤2°，恢复延迟≤8帧（0.832秒）；比原版恢复最多晚1帧。未恢复判失败 |
| 静止与纯旋转 | 全部100帧误发布平移航向为0；不为无定义航向填写0°真值 |
| 纯平移及恒定偏航混合 | 每条件MAE比原版增加≤0.2°，有效率下降≤2.5个百分点；整段绝对要求仍须同时满足 |
| 四组变化混合的配对收益 | 当前MAE的条件平均值，候选/原版≤0.85，即至少降低15%；不能抵消某一条件的失败 |
| 旋转观察器 | 4帧窗口角速度MAE≤0.2°/s、P95≤0.5°/s、有效≥95%；窗口真值绝对值≥0.3°/s的符号正确率≥95% |

所有条件、短窗口、尖峰、恢复和观察器检查共同决定总判定。即使整段平均通过，只要其他必需项失败，总判定仍失败；原版参照自身不被要求通过新候选门槛。

## 第一步：AirSim所在服务器采集

先在服务器启动上次使用的AirSimNH，保持原有地图与相机配置。在运行AirSimNH的同一台服务器上执行采集脚本，RPC的127.0.0.1:41451就指向这台服务器。无需把地址改成Windows本机IP。若AirSim和Python在不同容器/主机网络中，必须使用实际可达的RPC网络，不能假设它们共享127.0.0.1。

```bash
cd /data/workspace/WYQ/mstd/code
# 先激活此前成功采集AirSim所用的Python环境
python -c "import airsim, cv2, numpy; print('AirSim collection imports OK')"
python -u tools/collect_airsim_time_acceptance.py --plan-only
python -u tools/collect_airsim_time_acceptance.py
```

plan应显示11条件、1100帧、104ms。实际采集会保留PNG、深度、原始时间戳、实际相机位姿、配置与冻结合同，并自动生成MP4预览和恢复场景。预览不是模型输入。输出：

`experiments/validation/<时间>__airsimnh_road090_time_acceptance_v01_capture__airsim_rpc__r01/`

采集后先检查`completion.json`和`restore.json`；二者须分别complete=true、ok=true。可以先将此目录发回分析，不必直接开始长模型运行。

## 第二步：服务器核验并生成DAT

把下面占位路径换成实际采集目录：

```bash
python tools/prepare_airsim_time_acceptance_stimuli.py --capture "experiments/validation/<实际采集目录>" --plan-only
python tools/prepare_airsim_time_acceptance_stimuli.py --capture "experiments/validation/<实际采集目录>"
```

转换器核验所有源文件校验值、实际相邻位姿真值、指定旋转区间、光心平移路径与冻结合同，然后从原始PNG生成DAT。无MP4转码、插帧或删帧。输出整目录：

`input/stimuli/selfmotion/airsimnh_road090_time_acceptance__320x96__f000100__dt104ms__gray_resize__v01/`

目录内11个DAT、sidecar、truth、frame_map、intrinsics、manifest、verification及预览一起保留。不能只上传DAT。

## 第三步：服务器只录制一次冻结神经响应

如果采集和模型都在这台服务器，DAT已在正确位置，无需先下载再上传。如果模型位于另一台GPU服务器，则向该模型服务器同步两项，沿用相对路径：

1. `tools/run_airsim_time_acceptance_baseline.py`。
2. 上述完整刺激目录。

模型环境保持冻结src、主配置和三项权重；模型录制阶段不调用AirSim。若为另一台模型服务器，则无需向它上传AirSim源PNG/深度，也无需在那里安装airsim。哈希不符时停止核对，不用重写配置规避。V1监视器约11.35GB，建议可用空间至少25GB。

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python tools/run_airsim_time_acceptance_baseline.py --backend torch --device cuda --plan-only
python -u tools/run_airsim_time_acceptance_baseline.py --backend torch --device cuda
```

正式运行不要指定`--cases`或`--smoke-frames`。plan须为11条件、320×96、104ms、CUDA、GT_inference=false。V1/MSTd使用CUDA，现有学习方向读出及可靠性仍按原NumPy实现；不把本轮称为脉冲实现。

输出：`experiments/validation/<时间>__airsim_road090_time_acceptance_baseline_320x96_f001100__py_rate_cuda__r01/`。

这个服务器入口不启用两个补偿版本；其REPORT不是本轮独立验收结论。两版补偿将共享这一次神经响应，避免重复运行引入差异。

## 第四步：同一批响应配对评估

若采集和神经响应都在服务器，可以直接在服务器执行以下命令；服务器上须同时具备原始采集目录、神经运行目录及完整冻结源码。若交回Windows本机分析，再按下一段复制。两种执行位置使用相同算法、参数和验收线。

优先复制完整父目录的小文件，以及每个条件下的`estimates.jsonl`、`model_report.json`、`model_config.json`、`readout_artifacts`和以下完整监视器目录：`mt_vectors`、`heading_weighting_confidence`。为后续展示保留`heading_weighting_vectors`、`mstd_activity`、`mstd_scores`、`mt_normalization`。V1大文件可随后复制，服务器原始记录保留。

观察器需要本次原始640×192采集图像，神经补偿使用320×96响应。执行前进入相应机器的项目code目录，替换两处占位路径后运行：

```bash
python tools/evaluate_time_interface_acceptance.py --run "experiments/validation/<实际神经运行目录>" --capture "experiments/validation/<实际采集目录>" --plan-only
python -u tools/evaluate_time_interface_acceptance.py --run "experiments/validation/<实际神经运行目录>" --capture "experiments/validation/<实际采集目录>"
```

脚本先估计并保存图像旋转观测，再分别回放原版和冻结候选，最后使用真值评分；还核验无补偿MSTd重放与服务器估计相符。总输出：

`experiments/validation/<时间>__time_interface_independent_acceptance__numpy_cpu__r01/`

随后生成比较表和曲线：

```bash
python tools/report_time_interface_acceptance.py "experiments/validation/<实际配对评估目录>"
```

对照报告保存至`outputs/comparisons/airsim/<时间>__time_interface_independent_acceptance__v01/`。查看`REPORT.md`、`acceptance.json`、`per_condition.json`及`heading_curves.png`。红线为原版、青线为候选、金色实线为当前GT、金色虚线为固定中心GT。

通过后再决定正常入口接入；失败时保留失败条件和短窗口，只根据证据定位，不在这批新数据上改好后再宣布独立通过。
