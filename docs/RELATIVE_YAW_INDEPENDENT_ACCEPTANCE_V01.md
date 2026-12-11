# 相对偏航独立验收v01：采集前协议与服务器入口

2026-11-30。范围仅为图像相对偏航角增量与窗口平均角速度，不是平移航向、绝对朝向、三轴姿态或SLAM。原平移补偿排错保持暂停，原观察器＋时间补偿v02仍为开发基线。

## 已完成与未完成

已完成：机器协议、11组新轨迹、独立采集入口、评分工具、11项测试、完整采集plan预检、99项源文件冻结及快照。未执行新采集，未得到独立精度结论；未验证当前服务器AirSim连接和评估环境。所有旧11条件及旧九组均为开发数据，不允许替代本轮输入。

- 协议：`configs/prototypes/relative_yaw_acceptance_v01.json`
- 轨迹：`configs/airsim/airsimnh_road090_relative_yaw_acceptance_v01.json`
- 新冻结：`configs/prototypes/relative_yaw_freeze_v01.json`
- 精确同步清单：`docs/relative_yaw_server_sync_v01.json`，99项源文件加冻结文件，共100项。

原time_interface_freeze_v01/v02原样保留。新冻结是独立阶段合同，不修改旧哈希绕过检查。

## 新输入

每条件100帧、104ms/帧，原始640×192，11组共1100帧。仍是已核验road090直线路径与同地图，不是跨地图或车辆转弯验证。

静止；初始−11°/+11°纯平移；新的平滑左旋转/线性右旋转；初始±4°、恒定±0.45°/s混合；初始±5°平滑变化混合；初始±10°线性变化混合。

平滑节点为0,22,35,47,63,77,89,99，速率幅值0.95°/s；线性节点0,26,33,49,61,76,90,99，速率幅值+1.7/−1.3°/s，另一方向镜像。与之前开发轨迹不同。指定序列时间用于离线运动真值，原始曝光时间戳保留，不能把RPC耗时当成104ms。

## 固定判据

| 项目 | 要求 |
|---|---|
| 输出区间 | 端点p对应p−4→p，0.416秒；不搜索GT延迟 |
| 整段20–99端点 | 角速度MAE≤0.2°/s、P95≤0.5°/s，有效≥76/80 |
| 对应角增量 | MAE≤0.0832°、P95≤0.208°；与上述速率限等价 |
| 非零旋转符号 | 真实窗口速率绝对值≥0.3°/s时，正确率≥95% |
| 固定短窗 | 每次变化开始/结束各8端点，速率MAE≤0.2°/s、有效≥7/8 |
| 恢复 | 变化段结束后8帧内，首次连续3帧有效且窗口速率误差≤0.2°/s |
| 尖峰 | 最大角误差≤原始图像2像素对应角度；连续速率误差>0.5°/s≤2帧 |
| 零旋转控制 | 静止与纯平移，全部完整窗口中估计速率绝对值≥0.3°/s的帧数为0 |
| 不重叠累计 | 起点0/1/2/3分别检查24个完整块，每条链均不得缺块或跨缺口累计 |
| 累计误差 | 每条9.984秒链的所有前缀及末端误差，均≤原始图像1像素对应角度 |

像素角预算按实际原始图像fx计算`atan(pixel_budget/fx)`，作为光轴附近的重投影角预算。现有相机fx约368px，1像素约0.156°，不是固定写死该数字。这是为后续图像几何接口设定的实验工程目标，不是已证实的SLAM需求或性能保证；不能按旧数据的约0.345°累计误差把门槛放宽到恰好通过。

累计要求意味着这组固定短序列的完整窗口实际上都要可用，比整段95%覆盖率更严格。两者分开报告，不能用平均有效率掩盖累计链中断；本协议可能拒绝原观察器。所有必需项同时通过才判总通过。没有通过也应完整保存结果，不在这批上调好后再称独立通过。

## 服务器执行

将本项目`src/`、`tools/`、`configs/`、`tests/`按相对路径同步到服务器项目，核对精确同步清单。不覆盖服务器的`experiments/registry.csv`或`input/registry.csv`，不删除输入、响应和旧采集。保留同步清单中两份完整路线probe证据。

在AirSimNH所在服务器启动原场景，使用此前成功采集的AirSim环境：

```bash
cd /data/workspace/WYQ/mstd/code
python tools/collect_airsim_relative_yaw_acceptance.py --plan-only
python -u tools/collect_airsim_relative_yaw_acceptance.py
```

输出全新的`experiments/validation/<时间>__airsimnh_road090_relative_yaw_acceptance_v01_capture__airsim_rpc__r01/`。保留PNG、深度、原始时间戳、实际位姿、冻结合同和场景恢复记录。无须运行DAT转换或V1/MT神经录制。

采集后可在服务器或Windows项目中评分。评估要求NumPy **2.5.5**、OpenCV **5.1.0**，冻结记录同时注明开发Python为3.12；评分工具校验前两项版本。采集环境可以不同，不要因此替换原可用AirSim环境。若版本不符，应准备匹配的独立评分环境，不更改冻结版本要求绕过检查。

```bash
python tools/evaluate_relative_yaw_acceptance.py --capture "experiments/validation/<实际新采集目录>" --plan-only
python -u tools/evaluate_relative_yaw_acceptance.py --capture "experiments/validation/<实际新采集目录>"
```

入口拒绝旧阶段目录，先检查冻结、采集完整性、校验值及恢复，再推理。图像推理结果先保存，实际位姿只用于随后评分。输出保存`REPORT.md`、`acceptance.json`、`per_condition.json`、每条件观测和无GT区间输出。总通过也只证明本协议下的相对偏航能力，仍不自动接入正常模型或SLAM。
