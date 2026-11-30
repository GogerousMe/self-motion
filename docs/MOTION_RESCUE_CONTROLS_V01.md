# 旧门控误删：可关闭补回分支与验证规则

本轮只处理旧运动门控拒绝的方向。候选配置是 `configs/model_motion_rescue_candidate_v01.json`；原主配置 `configs/model_constraint_residual_reliable_v01.json` 不变。候选不是默认版本，也不是脉冲MT实现。

## 1. 运行时规则

旧保留掩码与补回掩码取 OR。旧保留位置的MT向量和模长逐像素保持原样。补回仅作用于旧拒绝区：使用V1可观测特征、与V1中心对齐的原图及过去图像变化，结合独立训练的运动分类器；原始未门控模长必须≥0.02。

时间索引固定为当前p帧对应的图像p−4、p−5、p−7；序列开始用首帧补足历史，不读取未来。两段局部图像差都为0时不补回。因此重复静态图像不会增加支持；这项保证不涵盖图像噪声、曝光变化或抖动。

运动分类器不判断“方向是否正确”。真值只用于离线训练的运动/静止标签及实验评分，不进入推理。方向错误标签没有用于本次运动分类器训练。旧可靠性模型及其旧特征配方不变。

## 2. 冻结与独立性

- 训练种子12001/12002，校准14001/14002。分类阈值0.5事先固定；没有用13001/13002/13003或KITTI选择阈值。
- 保持V1、方向修正、旧门控、原模长配方、可靠性权重、MSTd模板/竞争/有效性阈值不变。
- 新增支持会改变全图总证据，不能把“模长配方不变”写成“全图总证据不变”。
- 本轮运行80×80/50ms、3m/s、−7°/0°/+7°，平面/地面/随机点以及各自静态，共12组，每组40帧。主评分20–39帧。13001曾在项目开发中观察过，不称全新盲测。
- 旧模型与候选消费同一份V1，每个旧保留像素的向量及原可靠性概率核对相等后才分析真值。局部评分点、延迟和分母不随候选改变。

## 3. 修改文件与服务器复现

如果需要复现，将以下源码按项目原路径同步；不必重新上传训练数据或在服务器重新训练：

```text
src/mstd/motion_rescue.py
src/mstd/learned_mt.py
src/mstd/model.py
src/mstd/simulation.py
src/mstd/monitors.py
configs/readouts/motion_rescue_candidate_v01.json
configs/model_motion_rescue_candidate_v01.json
configs/steady_translation_scope_v01.json
tools/run_motion_rescue_controls.py
tools/analyze_motion_rescue_controls.py
tools/run_steady_translation_scope.py
tools/run_residual_entry_controls.py
tools/run_mt_spatial_controls.py
tools/inspect_direction_reliability.py
tests/test_motion_rescue.py
```

其余已有源码和冻结模型须保留。`tools/train_motion_rescue.py`用于审计和重建权重，正常复现无需执行。

复用已有刺激包，不生成新DAT。服务器保留协议中引用的：

```text
input/stimuli/selfmotion/reliability_coverage_test__80x80__f000040__dt50ms__v01__t20261119_185102_272/
```

至少包含本轮12个DAT及对应真值/元数据、manifest；路径与SHA256由协议核对。现有Python环境需NumPy、SciPy、OpenCV；GPU路径另需可用的PyTorch/CUDA，绘图需Matplotlib。

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code

# 只显示将执行的条件，不产生运行目录
python tools/run_motion_rescue_controls.py --backend torch --device cuda --plan-only

# 每组先算一次基线V1，再由候选回放同一份V1，避免两套输入不一致
python tools/run_motion_rescue_controls.py --backend torch --device cuda

# 使用上一步打印的实际新目录，勿照抄占位符
python tools/analyze_motion_rescue_controls.py --run experiments/validation/<实际运行ID>
```

运行结果自动写入全新 `experiments/validation/<时间>__motion_rescue_controls_80x80_f000480__py_rate_cuda__r01`，报告图表写入全新 `outputs/comparisons/localization/<时间>__motion_rescue_controls__v01`，均登记artifact和registry。

如已有同一后端/设备生成、完整保存V1的scope实验，可加 `--reuse-scope experiments/validation/<scope运行ID>`，直接回放。这个模式会核对设备和原图哈希；不能拿CPU基线冒充严格配对的CUDA基线。

## 4. 看哪些输出

- `summary.json`及每组`rescue/rescue_metrics.json`：局部方向误差、覆盖率、新增正确/错误、1–2和2–4像素/帧分组，以及候选/正式航向误差与有效数。
- `preservation`：旧保留位置删除数应为0，旧向量和可靠性概率最大差应为0。
- 三静态组：包括预热全40帧，补回像素数应为0，正式误发布应为0。
- `monitors/mt_legacy_vectors`：旧掩码输出；`mt_vectors`：补回后的未可靠性加权MT；`mt_rescue_added`：新增位置；`mt_rescue_probability`：运动概率；`heading_weighting_vectors`：实际送入MSTd的加权方向。
- 这些MT响应均为连续、无量纲方向证据，不是Hz或车辆速度。

不能只看新增覆盖。新增正确样本与错误样本必须同时报告；局部误差改善也必须传递到航向，并同时保持有效率。原定开发筛查的局部误差≤22.5°、覆盖≥95%仍不变。

若受控地面航向回归退化，候选继续关闭，不要求立即重跑整批KITTI。完整MT方向场保留与MSTd是否信任该位置投票是两件事；后续可在独立数据上验证新版方向可靠性的软权重，但不能用测试真值选点、不能将“检测到运动”当作“方向正确”。

## 5. 2026-11-24本机实测结论

已完成12组同V1配对：`experiments/validation/20261124_132118_281__motion_rescue_controls_80x80_f000480__py_rate_cpu__r01`。本机使用NumPy/CPU；CUDA尚未复核。报告与图：`outputs/comparisons/localization/20261124_133147__motion_rescue_controls__v01/REPORT.md`。

旧保留像素被删除数0，旧保留向量最大差0，原可靠性概率最大差0。三组重复静态共120帧，新增像素0、正式误发布0。22项相关代码检查通过。

地面0°、1–2像素/帧区间覆盖64.1%→92.0%，新增4373个像素×时间样本，3526个方向正确、847个错误，正确率80.6%。同场景2–4像素/帧补回3985个样本，只有1599个正确，正确率40.1%。方向正确指误差≤22.5°。

但地面−7°/0°/+7°全20帧候选航向MAE分别为4.48→5.52°、3.88→4.93°、1.40→1.35°；正式有效帧分别20→17、20→17、20→18。九组等条件平均候选MAE1.858→2.072°，总正式有效帧180→172/180。不能把补回覆盖提升称为航向改善。

**本候选不通过主模型替换验收，继续默认关闭。** 这个结果证明能补回先前读对但被拒绝的位置，也证明仅判断运动还会增加错误投票。旧输出没有变坏；新增方向改变了MSTd的全图整合。下一步限定为验证补回区域的新版方向可靠性软投票，保留完整原始方向场，不改V1或MSTd，不用测试真值选实际输出。该软投票尚未开发或验收。
