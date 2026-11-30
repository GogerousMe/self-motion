# 当前候选模型：方向修正＋可靠性×原模长

日期：2026-11-24。已接入正常 `run_model.py` / `simulate()` / `VisionModel.step()`。新主候选配置：`configs/model_constraint_residual_reliable_v01.json`。旧配置及旧脉冲后端保留；CLI不指定配置时的历史默认值未改，使用本候选必须显式指定新配置。

链路：图像→冻结V1→修正连续MT方向→冻结旧可靠性×原模长投票→原连续MSTd→正式航向/拒绝输出。

## 本次实现

- `heading_weighting.enabled=true`启用可靠性×原模长；改为false恢复原模长。不能自动按场景或真值选择策略。
- MT方向、活动和原模长不变。权重只影响送给MSTd评分的空间投票，MSTd输入强度、活动支持、模板、时间积分及发布阈值保持原方案。
- 旧可靠性模型和旧特征定义保持冻结；图像特征使用当前输出对应的过去中心p−4，前4帧沿用最早图像，不拟合延迟。不训练，不使用航向、速度、深度或局部真值作实际输入。
- 原可靠性模型针对旧线性方向训练，新方向上仍属于迁移候选。01/04有收益、08退步的现有结论不变，不宣称新概率已经校准。
- 正常图像入口自动维护5帧图像历史，reset时清空。原生V1回放也支持：按刺激哈希定位原图像DAT，可用`heading_weighting.stimulus_path`显式指定相同DAT，核对哈希/尺寸后逐帧同步。不能只给一份没有对应图像的V1而悄悄忽略图像特征。
- 灰度输入与已有实验精确对齐。RGB输入沿用V1原RGB转换权重生成可靠性图像特征，但属于未校准输入域，不能当成已验收RGB泛化。
- `VisionModel.step(raw,timestamp_s,image_for_weighting=image)`可用于V1回放/在线适配；图像输入直接`step(image,timestamp_s)`。两个参数图像都必须为原始uint8。

新增原生监视器：

| 目录 | 内容与单位 |
| --- | --- |
| `monitors/mt_vectors` | 原始修正MT向量，可靠性加权前，无量纲 |
| `monitors/mt_normalization` | 原始八方向MT活动，不是Hz |
| `monitors/heading_weighting_confidence` | 冻结旧方向可靠性概率，不是新版准确率真值 |
| `monitors/heading_weighting_vectors` | 实际送入MSTd的加权投票向量，无量纲 |

关闭`monitors.heading_weighting`只停止保存两份权重监视器，不改变计算。模型报告记录权重模式、权重文件SHA256、CPU执行位置及输出设备；可靠性权重文件保存原字节快照到`readout_artifacts/reliability.json`。不能把本模型输出称为实际MT放电率。

## 已完成验证

正常图像入口、权重关闭、MT方向/强度不变、参考加权公式、原生V1回放及图像配对、概率/投票监视器、reset、监视器被动性均有测试。选择的75项检查：74通过，1项原有CUDA反馈检查因本机无CUDA跳过；未宣称本机完成CUDA验收。

真实已有V1经正常模型入口重算当前MT及MSTd，核对服务器可靠性×模长专项：原场景、困难纹理、静态、KITTI04/160这4个条件全部复现，所有正式有效标记一致，稳定候选航向差均小于0.001°。对应运行：

```text
experiments/validation/20261124_111102_793__reliable_model_entry_mixed_f000200__py_rate_cpu__r01/
```

0.001°是数值接入容差，不是模型准确率验收线。尚未在本机完成全部8条件新入口CUDA验收。原8条件GPU权重实验的收益/退步数据保持不变，集成不等于08退步或困难条件已修好。

## 同步服务器

合并复制源码，不上传环境或全部历史实验，不删除服务器现有文件：

```text
src/mstd/heading_weighting.py          新增
src/mstd/model.py                     修改
src/mstd/simulation.py                修改
src/mstd/monitors.py                  修改
configs/model_constraint_residual_reliable_v01.json
tests/test_heading_weighting_entry.py
tools/check_reliable_model_entry.py
docs/RELIABLE_MODEL_INTEGRATION_V01.md
```

保留/同步先前版本依赖：整个`src/mstd/`的Python源码（排除__pycache__）、`configs/readouts/`（方向模型、门控、旧可靠性）、`tools/run_residual_entry_controls.py`和`tools/run_mt_spatial_controls.py`。此次没有新训练权重或新刺激。

服务器已有两个参照运行必须保留：

```text
experiments/validation/20261124_010933_851__residual_entry_mixed_f000520__py_rate_cuda__r01/
experiments/validation/20261124_102240_802__residual_reliability_mixed_f000520__py_rate_cuda__r01/
```

## 正常入口GPU验收命令

这次是接入验收：复用原V1、重新计算已集成MT和MSTd，不重新训练。默认8条件，仍用同一刺激/内参/真实帧间隔，与已完成的reliable_native回放逐帧比较。

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python -m unittest discover -s tests -p 'test_heading_weighting_entry.py' -v
python tools/check_reliable_model_entry.py --backend torch --device cuda --plan-only
python tools/check_reliable_model_entry.py --backend torch --device cuda
```

需要先小试可加`--cases kitti04_160`。默认全8条件自动新建：

```text
experiments/validation/<北京时间>__reliable_model_entry_mixed_f000520__py_rate_cuda__r01/
```

程序检查正式有效标记一致、活动最大差<2e−5、稳定窗候选角最大差<0.001°；失败立即停止并保留failed产物，不调参掩盖差异。完成后复制整个新运行目录回来。方向读出和可靠性目前仍在CPU，torch CUDA用于MSTd及图像入口的V1，不是整个模型已全GPU。

## 单次KITTI04图像入口

```bash
SID=kitti04_f000153_f000232__160x48__f000080__dt104ms__gray_resize__v01
RUN_ID=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)__kitti04_reliable_160x48_f000080__py_rate_cuda__r01
python run_model.py \
  --config configs/model_constraint_residual_reliable_v01.json \
  --backend torch --device cuda \
  --stimulus "input/stimuli/natural/kitti/$SID/$SID.dat" \
  --frame-ms 104 --intrinsics "input/stimuli/natural/kitti/$SID/intrinsics.json" \
  --output "experiments/validation/$RUN_ID"
```

基础配置中的80×80/50ms内参适用于既有受控条件。真实输入必须使用自身帧间隔和内参，不能省略覆盖。单运行是模型响应；正式可追溯的本轮接入检查优先用上方检查工具，自动登记registry。

## 是否现在转为脉冲实现

现在先冻结连续候选，不在本轮同时修改成脉冲。航向估计/SLAM前端本身不要求脉冲；若最终目标是完整脉冲神经元V1–MT–MSTd，则后续需要单独迁移。

不能仅将`mt_backend`改为`python_spiking`：原脉冲E/I路径使用另一套方向生成机制，不会继承新残差方向解码和可靠性权重。本配置明确拒绝这种混用，以免以为新功能已进入旧神经元链路。

建议顺序：

1. 冻结本连续模型、权重与评分协议，保留困难失败项和08回归，作为可比较的参考。
2. 先做连续方向输出→明确Hz标定的非负八方向脉冲编码→MT接收群。校准和独立验收分开，测平均方向、强度/覆盖、静态误报、延迟、不同随机种子的方差，以及误差能否传递到MSTd。仍保留连续MSTd作参照。此时是混合实现，不能称全SNN。
3. 在MT脉冲保真后，再把MSTd模板、群体活动和时间竞争迁移为神经元/突触机制；可靠性调节投票的连接强度，不能改变有效支持的定义。统一时间戳和延迟，再比较正式航向误差、有效率和追踪延迟。
4. 新方向解码器含连续特征归一化、约束求解和非线性读出，可靠性本身也为连续分类器。若保留这些辅助计算，需要明确模型仍是混合结构；若要求完整脉冲网络，这些部分也需设计神经元实现，不能只把末端数字转成脉冲便宣称完成。

脉冲化是实现机制的迁移，不保证误差自动降低。现有真实误差、08退步及旧可靠性校准问题不应归给“还没转成脉冲”，也不能靠同时加反馈/竞争掩盖。迁移阶段与算法改进应分开对照。
