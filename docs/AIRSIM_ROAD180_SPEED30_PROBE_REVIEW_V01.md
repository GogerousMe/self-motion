# road180 30km/h探查复核：可进入采集

复核日期：2026-11-27。
来源：`experiments/validation/20261127_130056_006748__airsimnh_road180_s30kmh_probe__airsim_rpc__r01`。

199项文件SHA256一致；配置哈希与探查计划一致（`15639031afd3372594ad6b929bb245c8f5cc0a8de19918c89a516385b75b645a`）。31样点覆盖0–85.8m，几何平坦检查通过，最大地面高度记录偏差0.000390625m。采集complete、restore.ok和pause_ok均true，相机/载体恢复位置与旋转误差均0。

已查看全部31样点的正视画面拼图，道路沿途连续，未见样点进入建筑或草地。前段经过左侧车辆，后段接近右侧车辆，应保留为场景内容，不按模型输出删除；它们的动态状态和局部光流真值尚未认证。离散样点不能保证其间无薄障碍或动态变化。结论限于按当前配置继续直线采集，不扩展超过85.8m、不加入转弯。

本机实际`capture --plan-only`通过；这一步没有连接AirSim，也没有生成600帧或运行模型。

服务器沿用已使用的采集脚本及配置，无需上传新文件：

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code

python -u tools/collect_airsim_heading.py \
  --route configs/airsim/airsimnh_road180_s30kmh_heading_v01.json \
  --mode capture \
  --probe-run experiments/validation/20261127_130056_006748__airsimnh_road180_s30kmh_probe__airsim_rpc__r01
```

六条件：静止、−15°、−7°、0°、+7°、+15°，各100帧；高度1.6m、指定间隔104ms、名义30km/h，相邻平移约0.866667m。运动段固定相机朝向分别195°、187°、180°、173°、165°；±角为相机坐标平移航向，不是段内左转/右转。

输出：`experiments/validation/<北京时间>__airsimnh_road180_s30kmh_capture__airsim_rpc__r01/`。结束后整个目录按原相对位置复制回本机，包括原始Scene PNG、DepthPlanar、位姿、时间、哈希、completion及restore。预览保持MP4。

下一步先核验实际位姿及源文件，再转换320×96刺激并准备CUDA模型命令。当前尚无本条件DAT，不复用road090包。模型、门控、可靠性和MSTd参数冻结；验收与失败处理按`AIRSIM_ROAD180_SPEED30_PROTOCOL_V01.md`。
