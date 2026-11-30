# 30km/h探查复核：可进入采集

2026-11-26。源目录：`experiments/validation/20261126_204459_670847__airsimnh_road090_s30kmh_probe__airsim_rpc__r01`。

199项文件校验一致，31个位置覆盖0–85.8m，几何检查通过，最大记录高度偏差约0.39mm。completion.complete、restore.ok均true，记录的相机/载体位置与姿态恢复误差0，暂停恢复成功。route配置SHA256与探查计划一致。已查看全部样点拼图与关键原尺寸图，未见样点穿建筑或草地；末端接近路口，仍保持直线，不加入转弯，不超过已探查范围。离散样点不保证其间无薄障碍/动态变化。

本机实际capture计划检查通过，没有连接AirSim；服务器执行：

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code
python -u tools/collect_airsim_heading.py \
  --route configs/airsim/airsimnh_road090_s30kmh_heading_v01.json \
  --mode capture \
  --probe-run experiments/validation/20261126_204459_670847__airsimnh_road090_s30kmh_probe__airsim_rpc__r01
```

六段静止/−15/−7/0/+7/+15，各100帧。名义30km/h，104ms、1.6m高度，相邻位移约0.866667m，终点85.8m，段内相机方向固定，无偏航旋转。

输出：`experiments/validation/<时间>__airsimnh_road090_s30kmh_capture__airsim_rpc__r01/`。采集完脚本自动预览并恢复现场，将整个父目录按原相对位置复制回本机。

模型和权重不改。新速度需要独立DAT和运行入口，不覆盖原3m/s包。后续分别报告完整高速路径与两速度共同物理区间，不能把路径内容变化全部解释为速度影响。本轮尚未采集600帧，也没有模型验收成绩。
