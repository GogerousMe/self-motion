# 新版MT叠加冻结旧方向可靠性投票：部署与运行

日期：2026-11-24。本轮只做权重迁移对照，不训练，不修改V1、方向读出、运动门控、MSTd几何模板、时间竞争或发布阈值。

## 这轮到底叠加什么

旧模型是 `20261119_183732_929__direction_reliability_study__py_rate_cpu__r01/confidence.json`，SHA256为 `2bbfee9db4b7e855ef21cbf626d5a933f9d0240c8af3e33d655819b730d40958`。原字节复制到 `configs/readouts/legacy_reliability_v01.json`，不依赖服务器旧训练目录。

它预测的是旧线性方向误差≤22.5°的概率，不能直接称为新版方向的已校准置信度。其输入仍按原配方由V1、旧线性头和图像中心帧p−4计算，包括模长、运动分数、邻域/分块一致性和图像纹理特征。本轮不偷偷将这些特征换成新版方向的统计，不使用航向、速度、深度或局部真值作实际输入。三个V1输出块的跨块特征仍沿用旧定义，不表示已实现三种真正独立的尺度滤波。

历史冻结选择是 **native**，并未正式采用可靠性权重；当时reliable_native虽然总体误差下降，但未满足所有场景的退步上限。这次是在新版方向场上测试冻结权重迁移，不是把此前已验收的新模板直接装上。

MSTd仍使用现有几何航向模板。改变的是空间位置对模板评分的投票强度，不是学习新的航向模板。

## 四组固定对照

令当前实际MT向量为v、单位方向为u、旧可靠性概率为p：

| 分支 | 用于模板评分的向量 | 用途 |
| --- | --- | --- |
| native | v | 当前版本复现基线 |
| equal | u | 等权参照 |
| reliable_native | p·v | 在原模长上叠加可靠性 |
| reliable_equal | p·u | 可靠性投票，去掉模长影响 |

四组保持方向不变；原来没有向量的位置始终为0。没有新增硬门控、概率阈值或真值选点。输入强度及活动覆盖判据始终来自同一份原始v，而不是加权后的向量，避免加权制造或删除有效支持。模板评分和几何优势可以因权重改变，发布阈值本身不变。

## 输入与运行方式

复用已完成的8条件父运行：

```text
experiments/validation/20261124_010933_851__residual_entry_mixed_f000520__py_rate_cuda__r01/
```

读取每条件的 `baseline/monitors/v1/`、`candidate/monitors/mt_vectors/`、candidate原生配置/报告/估计/artifact，以及原刺激DAT和评分真值。V1与MT不重算；只有可靠性特征在CPU计算，MSTd可用torch CUDA回放。不是用run_model.py重新跑一遍图像，也尚未将权重设为正常模型默认值。

整个40/80帧都回放并保存；既报告含预热的全部帧，也沿用前20帧预热后的稳定窗口。正式角度无效为null，不当成0°。记录候选MAE、正式MAE、覆盖率、与native共同有效帧MAE、恒0°、静态误发布。概率图保存为原生float32及metadata，方便重建投票。

## 上传清单（合并复制原相对路径，不需要ZIP）

新增文件：

```text
tools/run_residual_reliability.py
tests/test_residual_reliability.py
configs/readouts/legacy_reliability_v01.json
configs/readouts/legacy_reliability_provenance_v01.json
docs/RESIDUAL_RELIABILITY_TRANSFER_V01.md
```

确保服务器同步已有依赖：

```text
tools/run_residual_entry_controls.py
tools/run_mt_spatial_controls.py
configs/readouts/motion_gate_v01.json
src/mstd/ 下的Python源码（排除__pycache__）
```

源响应与刺激已在服务器，不必重新上传；不需要旧训练数据、旧训练目录或本机CPU预检输出。置信模型/门控/原特征实现都有冻结哈希，预检发现版本不一致会明确报错，应同步相应文件，不绕过校验。

## 服务器命令

复用当前mstd环境，不重新安装PyTorch：

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python -m unittest discover -s tests -p 'test_residual_reliability.py' -v

python tools/run_residual_reliability.py \
  --source experiments/validation/20261124_010933_851__residual_entry_mixed_f000520__py_rate_cuda__r01 \
  --backend torch --device cuda --plan-only

python tools/run_residual_reliability.py \
  --source experiments/validation/20261124_010933_851__residual_entry_mixed_f000520__py_rate_cuda__r01 \
  --backend torch --device cuda
```

默认跑全部8条件；如只做小试，可在命令中加 `--cases kitti04_160`。正式比较请保留全部条件，不能根据已看到的误差为每个航向/序列选不同策略。

自动创建新目录并打印：

```text
OUTPUT experiments/validation/<北京时间>__residual_reliability_mixed_f000520__py_rate_cuda__r01
```

每条件先检查native能否复现父运行：所有有效标记一致、活动差≤2e−5、稳定窗候选角差≤0.001°。这是数值接入检查，不是航向准确率阈值。若失败先停止分析，不能把链路不一致算作权重收益。

将**整个新运行目录**复制回来即可：父目录plan/summary/completion/artifact/REPORT/冻结权重及来源快照；每条件四个jsonl、metrics、mstd_config、case及confidence/下的原生概率图和metadata。无需再次复制旧的大型V1响应。

## 本机已经完成的预检

7项相关测试通过；全部8条件的CPU回放完成，native有效标记与父CUDA输出一致，稳定窗候选最大差小于0.00013°。本机预检目录：

```text
experiments/validation/20261124_101619_220__residual_reliability_mixed_f000520__py_rate_cpu__r01/
```

以下是稳定窗口全部帧的候选航向MAE，不是只挑正式发布帧：

| 条件 | native | equal | reliable_native | reliable_equal |
| --- | ---: | ---: | ---: | ---: |
| 04，160×48 | 1.795° | 1.745° | 1.705° | 1.538° |
| 04，320×96 | 1.691° | 1.674° | 1.506° | 1.419° |
| 01，160×48 | 1.486° | 1.614° | 1.316° | 1.533° |
| 08，160×48 | 0.971° | 0.972° | 1.106° | 1.114° |

不能只看该表就选优：04/320的reliable_native有效58/60、native59/60；01 native55/60、其余56/60；04/160及08四组均60/60。困难纹理reliable_native虽然20/20发布，候选误差仍3.318°，并不意味着准确通过；equal/reliable_equal都0/20发布。两种静态条件全部帧、所有策略均0误发布。

初步结论是有条件收益、没有统一胜出策略：04的reliable_equal较好，01的reliable_native较好，08两种可靠性方案都退步。全部真实条件仍不如各自恒0°。因此本轮不自动采用或重新训练权重，也不把这批已多次观察的片段当成独立验收集。服务器结果先验证设备复现；若后续为新版方向重新校准可靠性，须用独立训练/校准数据给新版实际局部方向误差打标签，冻结后再用保留场景验收。
