# KITTI冻结新读出重放：上传和运行

2026-11-19。本轮已有本机完整运行，不要求再次跑服务器。权威结果：

`experiments/validation/20261119_161212_330__kitti04_learned_replay_160x48__py_rate_cpu__r01/REPORT.md`

三条路线均复用同一份已存V1，不重新处理视频。旧连续读出正式MAE2.397°；新读出3.121°；新读出加门控3.040°。后两者有效59/60帧，旧路线60/60；共同59帧上旧路线2.429°。新路线尚未改善，恒0°基线0.140°。

## 可选服务器复现

按相同项目相对路径同步以下源码和冻结参数。直接复制源文件，不需要zip，不覆盖旧实验数据。

- `tools/replay_learned_kitti.py`
- `tools/check_learned_heading.py`
- `tools/run_mt_spatial_controls.py`
- `src/mstd/` 当前Python源码
- `configs/v1_projection.json`
- `experiments/validation/20261119_144053_104__v1mt_motion_gate_fit__py_rate_cpu__r01/fit/gate.json`

gate.json已经包含冻结方向权重，不要求重新训练或另行上传训练特征。

服务器需要保留原KITTI04运行的model_config.json、monitors/v1/metadata.json、monitors/v1/rates.f32（206438400字节）。原刺激包需要DAT、.dat.json及truth.jsonl，用于哈希核对和评分。

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
python tools/replay_learned_kitti.py --plan-only
python tools/replay_learned_kitti.py
```

默认源目录：
`experiments/validation/20261109_234047__kitti04_f000153_f000232_160x48_f000080__py_spike_cuda__s0043__r01`

若服务器源目录不同，两个命令都传入`--source <包含model_config.json和monitors的运行目录>`。请勿传monitors/v1本身。

只需要现有mstd环境的NumPy，使用CPU重放；这不是CUDA脉冲MT测试，不需要重新跑run_model.py。自动生成新的`experiments/validation/<时间>__kitti04_learned_replay_160x48__py_rate_cpu__r01/`目录，不覆盖旧结果。

输出：REPORT.md、summary.json、estimates.jsonl、三套八方向活动.f32及activity_metadata.json、配置/门控/源码快照和artifact.json。用于分析的活动是无量纲连续证据，不是神经元放电率。

## 下一步范围

先分析本轮真实输入下新方向场为什么未改善。保留无门控分支、完整候选及拒绝帧，联合检查方向、幅值和门控区域；不凭最终航向误差直接断定哪一层有错。新连续路线尚未在真实视频上验证成功，此时不把新权重直接替换正式脉冲MT连接。
