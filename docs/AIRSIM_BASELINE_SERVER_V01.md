# AirSim道路六条件：冻结主基线服务器运行

先跑320×96、104ms六段各100帧；无训练、无新门控/软权重候选。版本固定为 `model_constraint_residual_reliable_v01.json`（SHA256在脚本固定核对），方向修正＋原可靠性＋原硬门控。当前连续MT，非python_spiking。

## 上传到服务器code目录，保持相对路径

```text
src/                                  整个当前源码目录
tools/run_airsim_baseline.py
configs/model_constraint_residual_reliable_v01.json
configs/readouts/constraint_residual_v01.json
configs/readouts/motion_gate_v01.json
configs/readouts/legacy_reliability_v01.json
input/stimuli/selfmotion/airsimnh_road180__320x96__f000100__dt104ms__gray_resize__v01/
```

输入包整目录同步，包含六个DAT、manifest、intrinsics、同名dat.json、truth.jsonl及映射/校验文件；如服务器已有完全相同的包无需再传。不必上传历史experiments、诊断训练数据、原始深度、AirSim程序或Python环境。六个DAT+位姿GT足以运行本轮，局部光流GT仍未认证。

为避免近期源码不同步，建议同步整个当前src，而不是只挑本次没有修改的单个文件。新脚本不依赖其他tools脚本，直接调用统一模型src。可沿用已有mstd环境；需NumPy、OpenCV、可用的PyTorch/CUDA，不需要airsim客户端。

## 命令

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -c "import numpy,cv2,torch; print('torch:',torch.__version__); print('cuda:',torch.cuda.is_available())"
python tools/run_airsim_baseline.py --resolution 320x96 --plan-only

# 可选：服务器2帧入口/设备检查；输出scratch，不作正式评分
python -u tools/run_airsim_baseline.py --resolution 320x96 --cases static_p000 --smoke-frames 2

# 正式六条件：不加smoke参数，默认torch/cuda
python -u tools/run_airsim_baseline.py --resolution 320x96
```

CUDA不可用时脚本会报错，不悄悄回退CPU。学习方向读出与可靠性为NumPy CPU；V1/MSTd在CUDA。因此py_rate_cuda目录名不代表每层均已GPU化。服务器无需重采AirSim图像。

## 输出

终端开始即打印实际OUTPUT路径，格式：

```text
experiments/validation/<北京时间>__airsim_road180_baseline_320x96_f000600__py_rate_cuda__r01/
  plan.json
  runner_snapshot.py
  artifact.json
  completion.json
  summary.json
  REPORT.md
  static_p000/
  heading_m015/
  heading_m007/
  heading_p000/
  heading_p007/
  heading_p015/
```

每个子目录保存model_config、model_report、estimates及完整monitors。每次运行全新目录，旧输出不覆盖；失败保留已完成条件与部分文件并登记failed。--cases允许独立重跑指定条件到新目录，不会将残缺运行伪装为完成。

前20帧预热，20–99帧评分。报告同时列全部候选MAE、正式MAE/有效率、恒0°参照。静止航向为null，只统计稳定窗误报及包含预热的全100帧误报。真值在模型运行结束后才用于评分，没有送入模型。

所有六段保存V1约6.2GB，加其他监视器建议预留至少12GB；脚本检查磁盘。每10帧打印进度。完整运行耗时依服务器读出CPU和GPU情况，应以实际进度判断。

## 回传

最好复制整个实际父运行目录到本机 `code/experiments/validation/`，目录名不改。优先小文件：父目录plan/artifact/completion/summary/REPORT，及六个子目录model_config/model_report/estimates。制作MT与FOE视频还需各子目录：

```text
monitors/mt_vectors/
monitors/mt_normalization/
monitors/heading_weighting_vectors/
monitors/heading_weighting_confidence/
monitors/mstd_activity/
monitors/mstd_scores/
```

每个监视器的metadata和values必须一起复制。V1可随后传，优先失败条件；保留服务器完整原始记录，不删除。模型输入PNG/DAT预览不等于响应叠加视频，响应视频待本轮数据齐全后生成。

## 范围

同一条路、1.6米高度、名义3m/s（约10.8km/h）、段内固定视向；±7/15°为相机坐标平移航向，非转弯。104ms为赋予的序列采样间隔，非采集墙钟时差。独立输入内参从对应包加载，不能使用80×80默认内参或KITTI内参。

首轮不跑失败候选，不自动调参数。320×96结果回来后决定哪些条件需要同源160×48复核，后者不是独立道路场景。

本机已完成实际320×96两帧NumPy CPU冒烟：`experiments/scratch/20261126_144916_549__airsim_road180_baseline_320x96_f000002__py_rate_cpu__r01`。这不是正式600帧或CUDA验收。
