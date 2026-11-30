# 方向可靠性覆盖、校准与冻结验收 v01

本轮全部完成。权威报告：
`outputs/comparisons/localization/20261119_190931__direction_reliability_study__v01/REPORT.md`

主运行：`experiments/validation/20261119_183732_929__direction_reliability_study__py_rate_cpu__r01`

- confidence.json：统一的方向可靠性模型，只读12项观测特征，目标是方向误差≤22.5°，不是是否运动。
- freeze.json：保留种子验收前冻结的SHA256与统一应用方式。本轮因校准条件退化超限而保留native。
- state.json：训练、校准、保留验收和宽视场响应的完整路径。
- plan.json：运行前固定的种子、场景、速度、特征、应用选择约束。
- source_snapshot/ 与 source_manifest.json：源码快照及校验。

训练种子12001/12002；校准14001/14002；测试13001/13002/13003。三场景、三速度，训练／校准5航向、测试9航向，含±3/±12/±17网格外角度。合计504组输入、20160帧；另重放96组校准航向，实际V1处理24000帧。新输入、真值和元数据均按input/stimuli/selfmotion规则独立登记，没有覆盖旧实验。

独立验收：方向可靠性AUC0.821，优于单独模长0.592、运动门控0.653、邻域一致性0.507、跨尺度一致性0.498。原方向不变，置信度只改变空间投票权重。可靠性×原模长候选误差5.281°→4.690°，有效率仍66.7%，地面仍失败，未达到2°/95%目标；不替换默认模型。

KITTI04另存：`experiments/validation/20261119_190720_456__direction_reliability_kitti04__py_rate_cpu__r01`。真实静止0/60误报；可靠性×单位方向候选1.838°，但不能因它在KITTI好就事后按片段选择方式，且仍差于恒0°基线0.140°。

地面失败示例：`outputs/comparisons/localization/20261119_185419__ground_reliability_audit__v01/ground_field.png`。门控保留的局部方向平均约50°误差，放射几何支持不足；下一步定位此处的V1/方向读出与纹理、尺度问题，避免继续仅调整可靠性系数。

## 输入与报告字段

samples.npz的x仅含观测特征。error、displacement、case_id、position（含深度）是独立评分数组，不传入模型。解析真值来自reliability_scenes.samples；点场景是稀疏点真值，平面与地面是可见表面像素真值。

报告包括局部位移×场景×航向×物理速度分层、同条件内部AUC和共同位移区间标准化。采样与相邻帧相关，不能按像素数宣称独立场景数量。

宽视场为160×48的50/104ms两组冻结检查。40帧且预热20帧时，两者评分物理时段和路径长度不同；不称为单因素帧率实验，也不把80×80→160×48称为纯分辨率提升。

## 源码与可选复现

新增src/mstd/reliability_scenes.py、direction_reliability.py、reliability_replay.py；入口tools/run_direction_reliability_study.py、evaluate_direction_reliability_kitti.py、review_direction_reliability_study.py。本轮没有修改run_model.py默认脉冲链路。

```bash
# 新建完整研究：GPU用于V1，特征/可靠性/MSTd重放使用CPU
python tools/run_direction_reliability_study.py --backend torch --device cuda
# 未完成研究可继续，已完成阶段不会被覆盖
python tools/run_direction_reliability_study.py --resume experiments/validation/<研究ID> --backend torch --device cuda
# 已冻结模型复用现有KITTI V1，不重新处理视频
python tools/evaluate_direction_reliability_kitti.py --study experiments/validation/<研究ID>
```

以上仅为可选复现，本轮本机CPU已全部完成，无需用户重新跑服务器。若只做推理可同步当前src/mstd、相关tools、configs及confidence.json、freeze.json、gate.json和需要复用的父运行。不要把保留测试用于再次选参数；下一版需新验收种子。
