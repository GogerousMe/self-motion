# 地面方向读出修复候选状态

权威报告：outputs/comparisons/localization/20261123_162700__ground_readout_nonlinear__v01/REPORT.md

本轮从上次已完成的六组数据继续，没有覆盖旧结果。首先检验28维与84维线性读出，未通过；随后用相同归档训练数据拟合固定32隐藏单元tanh的84维连续读出，在校准25003选择后冻结，改用27001/27002验收。

状态：部分改善，未修复通过。原纹理局部方向43.226°→25.987°，MSTd候选7.494°→3.813°，正式有效0/120→35/120；原先两段失败0°片段仍0/40正式帧。默认保持旧模型。未见均匀平移19.609°→7.451°，说明此次候选没有只通过破坏平移基线换取原纹理改善。

模型与代码：
- src/mstd/multiscale_direction_candidate.py：显式可选的NumPy推理，不修改run_model默认脉冲链路。
- experiments/validation/20261123_162208__ground_readout_nonlinear__py_rate_cpu__r01/experimental_direction.json：候选及适用限制。
- tools/ground_readout_candidate.py：28/84线性对照。
- tools/ground_readout_nonlinear.py：复用归档训练数据的非线性候选与新种子验收。

原始六组刺激复现逐字节一致，候选冻结哈希未变，推理公式一致性已检查。解析真值只作训练标签与评分，不作为推理输入。当前结果不能宣称V1完全没有水平信息，也不能宣称MT修复完成；原纹理残留误差与有效率仍是下一步靶点。
