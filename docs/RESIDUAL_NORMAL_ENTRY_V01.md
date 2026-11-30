# 冻结新方向读出：正常入口与KITTI配对运行

日期：2026-11-24。仓库根目录为 `MSTD/code/`。本轮不训练、不改V1、运动门控、MSTd模板/动力学/有效性阈值，不增加反馈或竞争。

## 已接入的功能

正常 `run_model.py` / `simulate()` / `VisionModel.step()` 新增 `mt_backend=learned_continuous`。两个模式共享同一个冻结权重包、旧门控及旧响应模长：

- `factorized_baseline`：冻结八纹理训练得到的原连续方向读出，不是CARLsim投影或旧脉冲E/I。
- `constraint_residual`：在同一个原方向上增加冻结的可观测约束残差。这是本次受控航向测试得到收益的新版本。

不再依赖 `experiments/` 的训练输出作为运行时文件，权重已按原字节复制到 `configs/readouts/` 并校验SHA256；没有重新训练。`run_model.py`新增 `--frame-ms`，明确使用输入实际帧间隔，不从DAT猜测。

这仍是 **V1→连续方向MT→连续MSTd** 的完整图像链路。默认 `model_python_spiking.json` 的脉冲E/I链路保留，未替换、未宣称修复脉冲时序。V1/MSTd可选择torch CUDA；方向特征及残差求解当前在NumPy CPU，显式传输，运行报告注明。没有CUDA时明确报错，不自动假装GPU运行。

## 本机已经完成的检查与结果

- 67项所选软件检查运行成功：66通过，1项原有CUDA反馈检查因本机没有CUDA跳过。覆盖正常图像入口、原生V1回放、torch CPU适配、八方向合成、幅度保持、监视器被动性、原脉冲模型/反馈/MSTd竞争及有效性。新适配检查在有CUDA的服务器也自动检查CUDA设备。
- 受控三段已通过正常入口跑完整40帧：原场景24001、已知困难35002和静态43001。原场景正式航向MAE约1.620°→0.498°，两版20/20有效；困难场景旧0/20有效、新3/20有效，仍失败；静态全40帧两版0误发布。主评分窗口均20–39帧。
- 接入前后逐帧核对：三段两版MT向量场保存的float32数据逐字节一致；全部正式有效标记一致；MSTd稳定窗航向最大差约0.000312°，小于预设0.001°数值接入容差。详情见受控运行 `entry_parity.json`。这是接入数值容差，不是模型航向精度验收线。
- 同源KITTI04 160×48完整80帧：复用原已保存的同一份CUDA V1录制，正常入口CPU连续分支重放，不是重新计算RGB→CUDA V1。稳定窗20–79帧正式/候选MAE **1.984°→1.795°**，两版60/60有效；P95约4.781°→4.264°；恒0°基线0.140°。只有小幅改善，仍明显不如本段恒0°基线，不能宣布真实航向验收通过。
- 已有全套受控42段的结论保持不变：原3段通过、训练独立27段14段通过、困难9段均未完整通过。这里的小回归套件不代替原全套。

本机运行：

- `experiments/validation/20261124_003730_367__residual_entry_mixed_f000120__py_rate_cpu__r01`
- `experiments/validation/20261124_003921_188__residual_entry_mixed_f000080__py_rate_cpu__r01`

航向曲线与原生监视器核对：

- [受控三段](../outputs/comparisons/localization/20261124_004217_244__residual_entry_heading__v01/REPORT.md)
- [KITTI04](../outputs/comparisons/localization/20261124_004220_718__residual_entry_heading__v01/REPORT.md)

## 服务器需要复制什么

直接按相同相对路径合并复制源码，不需要ZIP，不移动或删除服务器已有实验：

1. **整个 `src/mstd/` 的Python源码**（排除 `__pycache__`），包含新增 `learned_mt.py` 和本轮修改的 `model.py`、`simulation.py`、`monitors.py`、`cli.py`，以及已有的方向特征、约束、门控等依赖。不要只传入口脚本。
2. `tools/run_residual_entry_controls.py`、`tools/analyze_residual_entry.py`，及现有辅助 `tools/run_mt_spatial_controls.py`。
3. `configs/model_constraint_residual_v01.json`、`configs/residual_heading_controls_v01.json`、**整个 `configs/readouts/`**（两个冻结权重共约1.6MB及来源说明）。不要遗漏权重。
4. `tests/test_learned_mt_entry.py`、`pyproject.toml`、本说明；其余现有源码保留。
5. 输入协议所引用的刺激目录，**如果服务器尚没有，就整目录复制**，保留DAT、manifest/metadata、内参、真值、帧序及artifact。本轮没有生成新刺激，不需要原始KITTI数据集或训练输出。

本轮精确源码与输入清单见 `docs/residual_entry_transfer_v01.json`，包含相对路径、文件大小及SHA256。不要同步本机环境、cache或所有历史实验。

第一轮需要的6个输入目录（前三个包含其他条件，本轮只读协议指定的DAT，不拆散套件）：

```text
input/stimuli/selfmotion/direction_spectrum_controls__80x80__f000040__dt50ms__v01__t20261123_185218/
input/stimuli/selfmotion/vote_moment_readout_eval__80x80__f000040__dt50ms__v01__t20261123_205435/
input/stimuli/selfmotion/constraint_residual_screen__80x80__f000040__dt50ms__v01__t20261123_232105/
input/stimuli/natural/kitti/kitti04_f000153_f000232__160x48__f000080__dt104ms__gray_resize__v01/
input/stimuli/natural/kitti/kitti04_f000153_f000232__320x96__f000080__dt104ms__gray_resize__v01/
input/stimuli/natural/kitti/kitti04_f000193_repeat__160x48__f000080__dt104ms__gray_static__v01/
```

## 环境与入口检查

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code

# 复用已有CUDA PyTorch；补齐CPU约束求解与绘图依赖。
python -m pip install -e '.[readout,plots]'
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python -c "import torch, cv2; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'opencv', cv2.__version__); assert torch.cuda.is_available()"
python -m unittest discover -s tests -p 'test_learned_mt_entry.py' -v
```

## 第一轮：正常图像入口GPU配对运行

本轮固定6条件；不改参数。`--plan-only`先检查所选DAT头、大小、SHA256、评分文件和冻结权重是否齐全，缺少时会明确报路径。确认成功后执行同一条去掉 `--plan-only` 的命令。

```bash
python tools/run_residual_entry_controls.py \
  --cases ground_original ground_hard ground_static kitti04_160 kitti04_320 kitti04_static \
  --backend torch --device cuda --plan-only

python tools/run_residual_entry_controls.py \
  --cases ground_original ground_hard ground_static kitti04_160 kitti04_320 kitti04_static \
  --backend torch --device cuda
```

每个条件只计算一次图像→V1，原读出先跑，新读出回放这份V1，核对录制哈希，排除两次V1差异；每版MSTd均从零状态开始。真实片段自动使用104ms及其对应缩放内参；受控条件50ms。不拿训练50ms去冒充KITTI104ms，也不改变帧序或拟合延迟。每条件前20帧预热，另保留全序列。

运行自动新建北京时间编号，末尾打印：

```text
OUTPUT experiments/validation/<时间>__residual_entry_mixed_f000360__py_rate_cuda__r01
```

不要手工复用旧输出目录。`py_rate_cuda`指V1/MSTd所选设备；方向头仍在CPU，报告单独说明。

## 运行后绘图与需要复制回来的文件

将命令末尾打印的实际相对目录填入 `RUN_DIR`：

```bash
RUN_DIR=experiments/validation/这里填本次实际运行目录
python tools/analyze_residual_entry.py --run "$RUN_DIR"
```

分析器不重跑模型、不训练。会检查完成状态、输入哈希、两版相同V1、冻结权重快照、MSTd参数一致、监视器大小和有限数值、八方向合成向量、幅度保持及无效输出为null，然后在 `outputs/comparisons/localization/<时间>__residual_entry_heading__v01/` 保存报告、每条件三行航向曲线和verification。

将 **整个本次运行目录和对应比较目录** 复制回来；尤其保留：

- 父目录 `plan.json`、`protocol_snapshot.json`、`artifact.json`、`completion.json`、`summary.json`、`REPORT.md`。
- 每条件 `case.json`、`heading_metrics.json`、`scoring_truth.json`。
- 每版 `model_config.json`、`model_report.json`、`estimates.jsonl`、`readout_artifacts/`、`monitors/`及原生metadata。
- `monitors/mt_normalization`是八方向无量纲证据；`monitors/mt_vectors`是实际送给MSTd的向量。**都不是Hz或像素速度**。V1原生 `rates.f32`仍为Hz。

先看 `summary.json`/报告中的候选MAE、正式MAE、有效帧及共同有效帧误差、恒0°；静态看误发布，困难组独立报告。缺失输出不当0°，也不能只挑新版本更准的帧。

## 第二轮：冻结版本的KITTI01/08复核

第一轮完成后，参数不变；如要扩大同源真实片段，复制协议中的对应01/08刺激整目录，再执行：

```bash
python tools/run_residual_entry_controls.py \
  --cases kitti01_160 kitti08_160 --backend torch --device cuda --plan-only
python tools/run_residual_entry_controls.py \
  --cases kitti01_160 kitti08_160 --backend torch --device cuda
```

这两段也是近直行，必须保留恒0°基线。不能用它们代替真实非零平移航向、旋转干扰或完整SLAM位姿验证。本轮服务器真实结果回来前，不宣布它们获得改进。

## 单次正常入口用法

配对验收优先用上述脚本，能自动保证帧间隔、内参、输入哈希和相同V1。只运行KITTI04新版时，也可以通过正常入口：

```bash
SID=kitti04_f000153_f000232__160x48__f000080__dt104ms__gray_resize__v01
RUN_ID=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)__kitti04_residual_160x48_f000080__py_rate_cuda__r01
python run_model.py \
  --config configs/model_constraint_residual_v01.json \
  --backend torch --device cuda \
  --stimulus "input/stimuli/natural/kitti/$SID/$SID.dat" \
  --frame-ms 104 --intrinsics "input/stimuli/natural/kitti/$SID/intrinsics.json" \
  --output "experiments/validation/$RUN_ID"
```

单次入口保存原生响应，但不自动做两版配对评分和产物登记；正式本轮验收仍用配对脚本。基础配置中的80×80/50ms内参只适合受控条件，直接跑KITTI必须显式覆盖。
