# 第一轮旋转干扰：冻结模型，先确定能力边界

2026-11-27。当前两道路稳定纯平移基线已建立；road18030km/h按预登记检查线通过。下一轮不训练或改模型，只增加已知相机旋转，检查现有平移航向估计是否受到干扰。

## 六组输入，参数固定

复用road090已探查0–85.8m路径、原起点/内参/高度1.6m、原始640×192PNG、100帧/104ms，后续转换320×96。所有帧保留，静止和纯旋转固定同一相机光心；平移与混合组沿相同世界直线路径，以名义30km/h指定采样位置。

| 条件名 | 平移 | 相机世界偏航角速度 | 相机坐标平移航向真值 |
|---|---|---|---|
| static | 无 | 0 | 无定义 |
| translation | 世界道路前向 | 0 | 约0° |
| rotation_ym001 | 无 | −1°/s，向左转视角 | 无定义 |
| rotation_yp001 | 无 | +1°/s，向右转视角 | 无定义 |
| translation_rotation_ym001 | 世界道路前向 | −1°/s | 从0°到约+10.296° |
| translation_rotation_yp001 | 世界道路前向 | +1°/s | 从0°到约−10.296° |

这里正号是NED中相机向右的偏航角增量。摄像机朝向改变，而世界平移方向不变，因此相机坐标航向必须随时间变化。不能拿恒0°作混合段真值，也不能要求保持相同航向的同时偷偷改变平移道路。该测试是直线平移叠加相机旋转，不是车辆真实曲线转弯、转向动力学或完整六自由度测试。

本轮仍走已探查路径；朝向变化范围约±10.3°，位于此前±15°固定视角采集范围内，因此不要求重新探查位置。离散探查不保证样点间/动态状态无变化，继续保存全部深度/实际位姿，遇到返回位姿不符则保留证据并停止。

## 实现与真值

新增独立入口`tools/collect_airsim_rotation.py`，复用原Session的相机光心定位、PNG/DepthPlanar录制、返回位姿检查和现场恢复；原平移采集入口不改。`tools/render_airsim_preview.py`对新记录标注旋转率、逐帧目标航向；旧记录的预览行为保持不变，保存MP4。

以实际Scene相机相邻位姿计算位移在当前相机坐标中的方向，保存带符号相邻旋转角/指定时间间隔；首帧前向间隔、末帧后向间隔。静止及纯旋转的平移航向为null，不能当成0°。名义30km/h和±1°/s基于指定104ms，不是RPC曝光墙钟时间。原始时间戳保留，Scene/Depth动态表面流仍未认证。

所有GT只供采集核验和离线评分，后续推理仍只读图像。不得向模型输入角速度、相机位姿、运动类型或真值掩码。模型、权重、硬门控、可靠性、MSTd模板/竞争/反馈保持冻结。

## 上传三个文件

按项目相同相对位置上传：

1. `configs/airsim/airsimnh_road090_yaw1_v01.json`
2. `tools/collect_airsim_rotation.py`
3. 更新`tools/render_airsim_preview.py`

沿用服务器已用于road090采集的`collect_airsim_heading.py`、`survey_airsim_road.py`、`validate_airsim_capture.py`，不装新依赖。基准route配置和原85.8m探查目录需保留，入口会核对其哈希。

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code

python tools/collect_airsim_rotation.py \
  --config configs/airsim/airsimnh_road090_yaw1_v01.json --plan-only

python -u tools/collect_airsim_rotation.py \
  --config configs/airsim/airsimnh_road090_yaw1_v01.json
```

plan-only不连接AirSim。确认六条件/600帧、104ms、85.8m、纯旋转end_heading为null、两混合段终点为±10.296°。实际采集需AirSim在线。

输出：`experiments/validation/<北京时间>__airsimnh_road090_yaw1_capture__airsim_rpc__r01/`。
将整个原始目录复制回本机同相对位置，MP4预览另存`outputs/visualizations/airsim/<子条件ID>/capture_preview__vNN/`，可一并复制。不从MP4生成模型刺激。
收到后先核验相机光心、符号、真实角速度/航向、全部帧及现场恢复，再生成独立DAT和模型入口命令。**现有run_airsim_baseline.py不能用于这套动态航向输入；当前阶段仅采集。**

## 固定评分与决策出口

不回头挑选有利时延：主评分固定V1中心`max(0,p−4)`对应的GT，输出保留p帧实际可用时间；同时报告对当前p帧GT误差，不能用中心对齐掩盖实际响应延迟。两组混合旋转符号相反，任何固定角偏置都不能只在有利方向上评分。与纯平移相同输出帧20–99比较。

- 纯平移回归：逐段全部候选MAE≤2°、P95≤5°、正式有效至少76/80；静止100帧无正式误发布。
- 混合旋转目标：每段中心对齐全部候选MAE≤2°、P95≤5°、正式有效至少76/80；另报当前时刻MAE/P95、最大值、偏差、相对纯平移增量、拒绝原因和逐帧曲线。若未过，记录旋转鲁棒性失败，不降低门槛。
- 纯旋转：平移航向无定义，检查是否误发布有效平移航向；理想为稳定窗口0/80，另报含预热100帧误发布和MT/MSTd活动。不能用候选接近0°算通过。

初始瞬态和旋转阶段时序保留，纯平移测试成功不代表旋转已通过。本轮结果揭晓前不改权重、加WTA或补偿。若失败，先比较相同世界位置的MT方向变化和MSTd模板/候选/发布，区分旋转引起的输入场改变、模板不适配及拒绝机制；有证据后再确定旋转估计/补偿或多模式模板的开发范围。若通过，只说明本地图/路线/±1°/s温和旋转条件，不泛化到高速转弯。
