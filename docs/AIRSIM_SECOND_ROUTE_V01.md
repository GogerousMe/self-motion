# 第二条AirSim路线：先探查，后采集

当前原路线180°的五航向MAE约0.91°，静止0/100误报。保持原模型和采集条件，先检验跨路线适用范围，不训练或改阈值。

## 本轮已准备

新配置 `configs/airsim/airsimnh_road090_heading_v01.json`：复用已有1.6米高度勘察的direction_090候选，相同原点，沿世界NED90°移动。90°目前只是候选，尚未认证为可用/独立道路；需沿程图像和几何核对，不能由初始一帧宣布整段可用。

保持：1.6m、3m/s、104ms、640×192原图、六段各100帧、静止及−15/−7/0/+7/+15°。拟评分仍前20预热/后80，最终目标320×96。长度30.888米，探查11个位置。段内视向固定，非转弯；采集名义3m/s不是30km/h。

采集入口只增加可选route_id，默认仍airsimnh_road180，不改变原路线行为。新配置使用airsimnh_road090，使输出目录不再误标为road180。5项离线测试通过（原采集mock回归与新命名/路径约束），plan-only通过；没有连接或移动AirSim现场。

## 上传

从本机code同步到服务器code相同相对位置：

```text
configs/airsim/airsimnh_road090_heading_v01.json
tools/collect_airsim_heading.py
```

服务器保留第一轮已有的 `survey_airsim_road.py`、`validate_airsim_capture.py`、`render_airsim_preview.py`、原采集settings，以及：

```text
experiments/validation/20261125_222213_410350__airsimnh_height_compare__airsim_rpc__r01/
```

新配置按SHA256引用该高度勘察，不要改名/删除。无需上传模型训练数据；模型源码和权重此次没有改动。

## 现在执行的命令

在AirSim模拟器运行的原采集服务器上执行，客户端连接本机127.0.0.1:41451。沿用原地图/相机设置；不启动第二个模拟器实例。

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code

python tools/collect_airsim_heading.py \
  --route configs/airsim/airsimnh_road090_heading_v01.json \
  --mode probe --plan-only

python -u tools/collect_airsim_heading.py \
  --route configs/airsim/airsimnh_road090_heading_v01.json \
  --mode probe
```

实际输出：`experiments/validation/<时间>__airsimnh_road090_probe__airsim_rpc__r01/`。以终端打印为准。

此步骤移动相机采样11处前视/下视并保存RGB/深度/实际位姿，结束恢复原载体、相机与暂停状态。成功返回后核对 `completion.json.complete=true`、`restore.json.ok=true`，以及 `summary.json.geometric_flatness_passed`。

将整个实际probe目录复制回本机 `code/experiments/validation/`，名字不变。优先：`route_contact_sheet.png`、`summary.json`、`probe_samples.json`、`restore.json`、`completion.json`和`plan.json`。

几何检查只验证离散样点下方表面距相机接近1.6米，不做语义道路识别，不能保证样点之间无薄障碍。需要同时查看拼图是否是道路、是否穿建筑/草坪、前景是否适合。若几何失败或恢复失败，先返回记录，不采集；不临时改高度跟随路面，否则引入新运动变量。

## 通过后的后续步骤

确认候选路线适用后，再用同一新route配置和实际probe目录执行capture，采集六段600帧，之后制备对应road090的DAT并用同一主模型评分，与road180逐航向对照。探查或采集失败不覆盖已有成果。

**当前DAT制备器仍显式限定road180，模型批运行器也默认road180刺激包。不要将road090数据改名塞进road180目录。** 等本次探查返回、路线确认后，再准备独立命名的转换及模型运行入口，避免对尚未确认的道路提前采满并误用原数据。

若90°候选不合适，另选真实道路起点并重新勘察/探查；不能只将同一条路的反向采集称为独立道路验证。
