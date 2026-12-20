# AirSim 理想局部速度与旋转分离实验

后续新采集使用 AirSim，不再生成随机点刺激。本次复用 road090 六组，原始数据每组 100 帧，间隔 104 ms，前进速度 30 km/h，偏航 ±1°/秒。每组计算 80 个相互关联的时刻，V1 响应帧 20–99 对应画面 16–95。相机位姿和深度只供离线诊断。

## 服务器复现

上传 exports/airsim_ideal__20261219_141728_900259__v01/airsim_ideal_v01.zip 到服务器 /data/workspace/WYQ/mstd/code/exports/ 下。只需 Python 3 和 NumPy。使用全新目录，重复运行请换目录名。

```bash
conda activate mstd_pi3
cd /data/workspace/WYQ/mstd/code/exports
echo '30dac04b07ed215342b64c53e822b823ddea9d7ffe323ac92108af669c646299  airsim_ideal_v01.zip' | sha256sum -c - &&
mkdir airsim_ideal_v01 &&
cd airsim_ideal_v01 &&
unzip ../airsim_ideal_v01.zip &&
python run_airsim_ideal_v01.py --check &&
python run_airsim_ideal_v01.py --out results_v01
```

结果为 results_v01/ideal_results.zip，内含汇总、逐帧偏航、理想速度和运行参数。本地已独立解压复跑，逐帧结果和汇总完全一致。准备脚本为 tools/prepare_airsim_ideal_v01.py，复用原始评分中的局部速度、位置、质量权重和两种深度。逐帧核对 A、D 与上次结果，允许误差 1e-7°/秒。

## 对照结果

本地运行 experiments/validation/20261219_141728_900259__airsim_ideal_160x48_f000480__numpy_cpu__r01。零速输出绝对值达到 0.3°/秒计误报。误差为左右混合运动的平均绝对误差，单位为度/秒。

|组别|速度来源|深度|纯平移误报|混合误差|混合转向正确|
|---|---|---|---:|---:|---:|
|A|V1 局部求解|AirSim|77/80|4.281|138/160|
|B|理想瞬时速度|AirSim|0/80|<0.001|160/160|
|C|理想瞬时速度|π³mos|65/80|0.886|111/160|
|D|V1 局部求解|π³mos|70/80|4.234|123/160|
|E|跨帧投影位移|AirSim|4/80|0.081|160/160|
|F|跨帧投影位移|π³mos|66/80|0.949|106/160|

按参考深度把中心帧 32 个点还原到三维。B、C 用相邻实际相机位姿估计三维运动，再求投影的瞬时速度。E、F 把相同三维点分别投影到前后帧，用坐标差的一半作为每帧位移。固定质量权重与求解方法。B、E 的速度生成和拟合共用参考深度，B 与求解器的几何假设一致，因此只说明理想条件下可以分离。未模拟遮挡、动态物体和神经响应时间窗，不代表真实图像性能。

优先用已采集的 AirSim 画面比较各位置水平和垂直速度误差随运动幅度的变化，并检查深度比例误差。现有实验不能把问题单独归因于 V1 滤波器。
