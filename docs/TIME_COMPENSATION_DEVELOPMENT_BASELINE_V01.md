# 时间补偿开发基线：time_aware_rotation_v02

2026-11-30。开发基线是 `tools/prototypes/time_aware_rotation_v02.py`，原补偿参照是 `rotation_constrained_mt_v02.py`。两者名称中的v02含义不同，不可混淆。

## 当前状态

模型参照为 `configs/model_constraint_residual_reliable_v01.json`，属于连续模型。旋转来自image_relative_yaw_v03图像几何观察器，补偿还使用图像像素运动尺度。不是脉冲MT/MSTd独立旋转估计，不输出绝对速度、地图绝对朝向或完整6DoF。

新11条件1100帧首次独立验收失败：10条件通过，mixed_smooth_hp003_left启动恢复12帧，超过8帧上限。四组变化混合当前MAE条件平均值原补偿1.858°、v02为1.178°，不能以平均收益代替恢复验收。

该批数据现在只能用于开发/回归。v03的稳态确认过于保守，引发大量回退；v04分离9端点趋势与5端点近期水平，原失败条件启动恢复改善，但出现新的尖峰和恢复失败。v03/v04保留为失败候选，不取代v02。

## 开发入口

在项目code目录和现有模型环境运行。需要NumPy、OpenCV；生成报告还需要Matplotlib。版本依赖按实际环境记录；仓库不携带Python环境或大数据。

```bash
python tools/run_time_compensation_development.py --baseline v02 --run "experiments/validation/<实际神经响应目录>" --capture "experiments/validation/<实际采集目录>" --plan-only
python -u tools/run_time_compensation_development.py --baseline v02 --run "experiments/validation/<实际神经响应目录>" --capture "experiments/validation/<实际采集目录>"
python tools/report_time_compensation_development.py "experiments/validation/<本次开发回放输出目录>"
```

此入口固定比较原补偿和time_aware_rotation_v02，不重新录制神经响应；复用冻结实现、参数、观察器与评分规则。输出使用全新 `time_interface_v02_development_replay` 目录，明确标记development_only和independent_acceptance=false。正常模型入口不变。原独立验收工具与freeze_v01/v02均保留，不修改哈希绕过检查。

本次11条件完整回放核对：原补偿与v02各1100帧，逐帧航向最大差为0°，有效标志完全一致。轻量证据见 `docs/time_compensation_development_entry_verification_v01.json`。全量测试372项，351项通过、21项因可选PyTorch环境等条件跳过。未进行GPU数值验证。`git diff --check`提示的历史脚本末尾空行保留，冻结字节不作格式化。

回放要求完整的原始采集、DAT包、神经响应及冻结源码；仅克隆仓库不会得到实验数据。采集必须在AirSimNH服务器进行。服务器项目根目录为 `/data/workspace/WYQ/mstd/code`。数据及响应沿用既有目录规范，不能覆盖旧运行。

## 后续流程

1. 固定v02开发参照，并验证开发入口逐帧复现既有v02输出。
2. 所有候选与v02使用同一输入和神经响应；报告整段、固定短窗、覆盖率、最大误差、连续超线、恢复及误发布，回退帧照常评分。
3. 优先定位变化边界的观测窗口、趋势判断与回退损失；不重训V1/MT、不加反馈、不降发布门槛。
4. 候选在开发集达标后，另行冻结并采集新轨迹独立验收；通过后再评估正常入口集成。

## Git与冻结合同

提交源码、配置、测试、文档和轻量索引。原始图像、深度、DAT、响应数组、实验目录、视频、缓存、构建及发布包不提交。

`.gitattributes`对服务器同步清单中的文件禁用换行转换，保证Git暂存/检出的字节与SHA256合同一致。此设置不修改合同哈希。后续若确需修改冻结文件，应新建版本并保留历史合同，不能直接刷新旧哈希。
