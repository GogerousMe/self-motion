# 航向与空间权重：配对验证及后续方案

本轮已完成，不要求用户重跑服务器。

- 报告：outputs/comparisons/localization/20261119_181705__paired_heading_reliability__v01/REPORT.md
- 完整响应：experiments/validation/20261119_181318_976__heading_reliability__py_rate_cpu__r01
- 新输入：input/stimuli/selfmotion/heading_reliability_paired__80x80__f000060__dt50ms__v01__t20261119_180932
- 预览：刺激包preview/paired_headings.mp4

## 假设与当前结论

不同航向可能通过FOE位置、位移分布和可见背景改变有效权重，但仍是纯平移，不是发生了旋转／转弯模式切换。旧0°与±7°的种子不同，不能据此归因。新同场景配对的0°三种子均为模长加权更好；同一非零角度也有场景间反转，不能建立按GT角度切换规则。部署没有GT，评估时也不能用GT选择较好模式。

## 本轮配置

11航向：0、±5、±7、±10、±15、±20°；新场景种子12001/12002/12003，每种子11段＋1段静止，共36段、2160帧。80×80、50ms、每段60帧，前20帧预热，速度3m/s、相机不旋转。每种子共享同一初始世界，点不重生，各航向首帧完全相同。点离开视野的差异记录于真值，不当作输入制作错误。

方向、门控、MSTd参数均冻结，比较旧连续投影、新模长、新等权、旧强度参照。等权只改变模板评分，真实支持量与证据阈值仍基于原响应。

局部真值是持久点解析投影，保留点ID、位置、深度、逐帧位移；不是全像素稠密真值。按V1中心延迟4帧对应，排除边界、过小位移，比较点间距3px和5px的结果。不是把输入点云直接送入V1，模型实际输入仍为灰度DAT图像。

## 下一步顺序

1. 先补局部可靠性覆盖：同场景的速度1.5/3/6m/s，以及纹理平面／地面和点场景。将当前方向输出冻结，用解析局部误差作为“方向可靠性”标签。对照模长、运动门控、邻域方向一致性和跨尺度一致性；不把真值速度、真值航向或深度当作模型输入。
2. 判断差异来自像素位移还是航向：先按局部位移区间、场景和航向分别报告。在可比位移范围内仍存在的差异，才能继续讨论几何信息量或条件化权重，不能只看每个航向的全图均值。
3. 使用开发／校准场景建立一个统一的可观测可靠性权重；运动门控仍只负责是否有运动。权重目标是局部方向是否可靠，不能用“是否运动”标签代替。候选需同时保留原模长和等权参照。
4. 参数冻结后才运行保留种子13001/13002/13003及额外网格外航向作为验收；再到160×48/104ms受控条件和KITTI真实片段。像素位移／帧率改变要单独登记，80×80→160×48还改变视场比例，不能称为单纯分辨率对照。

## 工程验收目标

预先登记于本轮manifest：每个航向候选及正式MAE≤2°，有效率≥95%，静止误发布≤5%；局部方向MAE≤22.5°、覆盖率≥95%。这些是当前工程目标，不是论文标准；每个种子／方向单独报告失败，拒绝帧不能当作0°。±20°恰在模板边界，需要独立处理饱和，不能因零误差宣布通过。

## 可选GPU复现

默认推荐直接查看本次结果。需要复现时同步tools/prepare_heading_reliability.py、tools/run_heading_reliability.py、tools/check_learned_heading.py、tools/run_heading_weight_controls.py、tools/run_mt_spatial_controls.py，当前src/mstd源码、configs/v1_projection.json、冻结gate.json，以及上面的新输入包。

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
python tools/run_heading_reliability.py \
  --manifest input/stimuli/selfmotion/heading_reliability_paired__80x80__f000060__dt50ms__v01__t20261119_180932/manifest.json \
  --backend torch --device cuda --plan-only
python tools/run_heading_reliability.py \
  --manifest input/stimuli/selfmotion/heading_reliability_paired__80x80__f000060__dt50ms__v01__t20261119_180932/manifest.json \
  --backend torch --device cuda
```

V1运行在GPU，冻结连续读出和小型MSTd计算在CPU；这是显式混合执行，不是全GPU脉冲网络。新输出自动保存在experiments/validation/<时间>__heading_reliability__py_rate_cuda__r01。各段独立重置V1和MSTd，不能把输入任意合并后不重置直接当成等价测试。
