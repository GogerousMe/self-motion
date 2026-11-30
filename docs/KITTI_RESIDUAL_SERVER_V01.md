# 当前冻结读出的KITTI服务器测试

2026-11-24。先运行现有KITTI04的153–232号连续80帧，320×96、104ms；这是完整的已制备短片，不是KITTI04整条行驶序列。固定旧读出和新版约束残差读出并行，使用同一份重新计算的V1、同一运动门控、同一向量模长、相同MSTd模板/动力学/发布阈值。GT只用于离线评分。旧读出是上一轮的8纹理连续基线，不是旧CARLsim投影或原脉冲E/I读出。

本入口是已验证连续研究分支的真实图像测试。**V1使用CUDA；方向解码（NumPy/OpenCV）与MSTd使用CPU。** 不声称全链GPU，不重训，不切换默认`run_model.py`脉冲MT链路，不开启附加竞争或反馈。本轮不估计速度或完整位姿。新权重原训练80×80/50ms，KITTI图像尺度、视场比例、像素位移、104ms帧间隔都不同，需作为真实域泛化测试，不能预设已经成功。

## 直接复制哪些文件

本机根目录 `D:/A_Gorger/program/MSTD/code/` → 服务器根目录 `/data/workspace/WYQ/mstd/code/`，保留相对路径。可以用WinSCP/SFTP直接同步源码，无需ZIP。复制新增/修改源码，不删除服务器旧实验目录。

| 必需内容 | 说明 |
|---|---|
| `src/` 整个目录 | 同步当前全部Python实现，不漏读出依赖 |
| `tools/` 整个目录 | 新入口`run_kitti_residual_heading.py`及登记依赖`run_mt_spatial_controls.py` |
| `configs/learned/kitti_residual_v01/` 整个目录 | 约1.6MB，冻结方向权重、运动门控、有效MSTd配置和校验清单；已包含所需参数，不需要历史训练目录 |
| 下方KITTI04 320刺激目录整个目录 | DAT、`.dat.json`、内参、逐帧真值、帧映射、artifact一起复制 |
| `docs/KITTI_RESIDUAL_SERVER_V01.md` | 本说明，便于服务器查阅 |

复制整个`configs/`也可以；上述小目录是本入口必需部分。无需上传旧`experiments/validation/`、`outputs/`、CARLsim、旧V1响应、原始KITTI数据集、虚拟环境或缓存。新入口自己从DAT重新计算V1。

首选刺激目录：

```text
input/stimuli/natural/kitti/kitti04_f000153_f000232__320x96__f000080__dt104ms__gray_resize__v01/
```

其余可选条件，先复制相应完整目录再运行：

| `--case` | 刺激目录（均位于`input/stimuli/natural/kitti/`） |
|---|---|
| `kitti04_160` | `kitti04_f000153_f000232__160x48__f000080__dt104ms__gray_resize__v01` |
| `kitti01_160` | `kitti01_f000665_f000744__160x48__f000080__dt104ms__gray_resize__v01` |
| `kitti08_160` | `kitti08_f002681_f002760__160x48__f000080__dt104ms__gray_resize__v01` |
| `kitti00_320` | `kitti00_f001453_f001530__320x96__f000078__dt104ms__gray_resize__v01` |

## 环境和执行

沿用已有Ubuntu20/mstd Python3.10环境，需要NumPy、OpenCV和支持现有服务器驱动的CUDA PyTorch。既有Torch/CUDA环境可用时不用重装。先检查实际解释器和CUDA：

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
python -c "import sys,numpy,cv2,torch; print(sys.executable); print('torch',torch.__version__,'CUDA',torch.version.cuda,'available',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

如果只有`cv2`缺失：`python -m pip install opencv-python-headless`。若CUDA不可用，先修复服务器CUDA PyTorch环境，或显式使用后述CPU命令；入口不会静默降级。

先核对首选输入和冻结参数，不开始计算：

```bash
python -u tools/run_kitti_residual_heading.py \
  --case kitti04_320 \
  --backend torch --device cuda \
  --plan-only
```

确认计划显示80帧、320×96、104ms以及baseline/candidate两分支，再执行完整短片：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -u tools/run_kitti_residual_heading.py \
  --case kitti04_320 \
  --backend torch --device cuda \
  --progress-every 1 \
  --record-v1
```

这里启用V1录制方便后续排查；该320×96/80帧运行监视器约1.04GB。若只需MT/MSTd，去掉`--record-v1`，约216MB。一次运行同时计算两分支，参数相同，勿再用旧`python_spiking`配置替代此命令。它不是对旧脉冲E/I读出的直接消融。

输出自动创建全新北京时间目录（含微秒），不需要手工改运行ID，不覆盖旧响应：

```text
experiments/validation/<时间>__kitti04_320_residual_320x96_f000080__py_rate_hybrid_cuda__r01/
```

`hybrid_cuda`明确表示混合设备。初始`completion.json.complete=false`，全部计算、录制和校验完成才变为true；异常输出保留，不算完成。每帧打印进度和剩余时间估计。没有预先跑服务器CUDA准确性验收；本机只完成CPU入口检查、5条件输入校验、单帧精确重现和新增软件测试。

如需先与旧分辨率作同源检查，上传04的160×48刺激目录后执行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -u tools/run_kitti_residual_heading.py \
  --case kitti04_160 --backend torch --device cuda --progress-every 1
```

其他片段也是替换`--case`即可；01/08目前已备输入为160×48，不与320×96做像素级比较。CPU入口是`--backend numpy --device cpu`。没有截帧参数时处理所选DAT全部帧；`--max-frames`仅用于明确记录的短跑，主评估需要超过默认20帧预热。

## 结束后检查和复制回来哪些内容

终端最后打印输出完整目录与两分支稳定窗口误差、有效率、恒0°基线。稳定窗口固定为第20帧至结束；全序列另报，拒绝帧正式航向为null，不能当0°。同一批共同有效帧误差另报，避免仅保留容易帧导致假改善。

把**整个新运行目录**复制回本机`code/experiments/validation/`，不要仅复制summary。重要文件：

- `completion.json`、`plan.json`、`summary.json`、`verification.json`、`artifact.json`。
- `estimates.jsonl`：逐帧两分支正式/候选航向、模板分数、竞争活动和拒绝原因。
- `monitors/mt_vectors/`：新旧局部二维方向场，布局FBCYX。
- `monitors/mt_activity/`：新旧8方向非负连续证据，布局FBDYX，顺序右/右上/上/左上/左/左下/下/右下；是从二维向量重构的方向证据，不是脉冲放电率。
- `monitors/motion_gate/`：门控分数及保留标记。
- 若启用`--record-v1`：完整`monitors/v1/`（`metadata.json`和`rates.f32`）。
- 配置、冻结参数快照、真值和帧映射；均由入口保存。

后续用这些完整响应制作同帧MT方向/八方向热图/MSTd航向对照MP4，不需要再为可视化重算模型。MT证据不标Hz，不当作像素速度。主评分为GT原索引，另外固定报告4帧中心延迟、短窗口、前向间隔真值敏感性；不事后寻找最优延迟。04主要近直行，必须与恒0°基线比较，不能仅凭平均误差小就宣称具备左右航向泛化。
