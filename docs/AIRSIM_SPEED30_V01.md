# 30km/h速度扩展与角度含义

## 已核对的角度事实

road090所有五条件沿同一世界90°路径运动，实际相机yaw分别105/97/90/83/75°，回算相机坐标平移航向−15/−7/0/+7/+15°。段内姿态固定，相邻旋转约0（最大数值误差约1.7e−6°）。相同帧号世界位置差0，因此可横向比较真实视角变化。没有连续偏航旋转，也没有转弯。

同位置实际PNG/姿态对照：outputs/comparisons/airsim/20261126_203243__road090_heading_pose_views__v01/REPORT.md。金点是实际位姿计算的平移FOE，青线是光学中心；不是图像算法检测的点。320宽画面中7°约22.6像素、15°约49.3像素的FOE偏移。

## 新速度条件

configs/airsim/airsimnh_road090_s30kmh_heading_v01.json 已准备。名义速度30/3.6=8.333333m/s，其他采集设置保持原road090协议：高度1.6m、104ms、100帧、原图640×192、五平移航向及静止。只新增独立route_id避免覆盖/混淆，探查增至31点，保持沿程约2.86m间距。

100帧的新路径长85.8m，不能用旧30.888m探查替代。新probe的plan-only本机已检查，不连接或移动AirSim现场，实际探查待服务器执行。相机角度审计只读取已有数据，未改变模型权重。

## 当前服务器步骤

仅追加新配置到服务器code相同相对位置，采集脚本沿用支持route_id的现有版本。

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code
python tools/collect_airsim_heading.py \
  --route configs/airsim/airsimnh_road090_s30kmh_heading_v01.json \
  --mode probe --plan-only
python -u tools/collect_airsim_heading.py \
  --route configs/airsim/airsimnh_road090_s30kmh_heading_v01.json \
  --mode probe
```

保持原AirSim实例/地图/相机设置。实际输出：experiments/validation/<时间>__airsimnh_road090_s30kmh_probe__airsim_rpc__r01/。返回整个目录到本机原相对位置，优先route_contact_sheet.png、summary、probe_samples、completion、restore、plan。几何或恢复失败先返回证据，不修改高度跟随路面，不直接采集。

通过探查再准备600帧采集、独立速度刺激ID与模型运行命令。当前转换器和--road090默认仍对应原3m/s包；不能把快速度数据改名覆盖原包，也不能重跑旧DAT就称30km/h测试。

## 评分时必须分开的范围

速度增加且104ms/100帧固定时，实际路径也增加。整段新视频是高速扩展基线，不能把平均误差差异全部归因于速度。另报告两速度共同物理区间（稳定窗交集约17.333..30.888m）及局部像素位移分布，样本数不同，不能称逐帧同位置配对。若需要严格速度归因，应另采同完整路径的低速对照，不用本轮改变帧率来偷换速度。

本阶段检验速度变化下的水平航向，尚不估计车速；偏航角速度/转弯是后续独立能力。视频/位姿真实值不进入模型推理。
