# 同帧米制深度候选对比

脚本仅输入 RGB 和焦距，没有深度或运动真值。复用旧推理目录 airsim_images.npz。若服务器上已清理，请从本地 exports/airsim_pi3__20261219_133731_699784__v01/run_v01 复制同名文件。把 tools/infer_airsim_metric_depth_v01.py 按原字节上传到下方 WORK 目录，勿转换换行。以下路径沿用此前服务器布局，可按实际修改。输出目录仅用于本次运行。脚本遇到已有结果会停止，重跑需换新目录。

## 1. 准备

```bash
export WORK=/data/workspace/WYQ/mstd/code/exports/metric_depth_v01
export IMAGES=/data/workspace/WYQ/mstd/code/exports/airsim_pi3__20261219_133731_699784__v01/run_v01/airsim_images.npz
mkdir -p "$WORK"
cd "$WORK"
```

使用独立环境，保留已有 π³mos 环境。请先确认 CUDA 驱动与 PyTorch 版本兼容。安装需服务器可以访问模型仓库和权重。以下为待服务器验证的命令。

## 2. 优先运行 DA3METRIC-LARGE

按[官方仓库](https://github.com/ByteDance-Seed/Depth-Anything-3)的单目米制模型换算方式，使用 560×168 等比例输入，按该尺寸的焦距乘网络输出再除 300。不要再用参考深度缩放。

```bash
cd "$WORK"
conda create -n mstd_da3_metric python=3.11 -y
conda activate mstd_da3_metric
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
cd Depth-Anything-3
python -m pip install xformers 'torch>=2' torchvision
python -m pip install -e .
python "$WORK/infer_airsim_metric_depth_v01.py" "$IMAGES" --check
python "$WORK/infer_airsim_metric_depth_v01.py" "$IMAGES" --model da3 --smoke --output "$WORK/da3_smoke.npz"
python "$WORK/infer_airsim_metric_depth_v01.py" "$IMAGES" --model da3 --output "$WORK/da3_full.npz"
```

## 3. 第二候选 Depth Pro

按[官方仓库](https://github.com/apple-aiml-research/ml-depth-pro)安装，在仓库根目录运行以找到默认权重。传入 640×192 图像对应的焦距约 368.12 像素。

```bash
cd "$WORK"
conda create -n mstd_depth_pro python=3.9 -y
conda activate mstd_depth_pro
git clone https://github.com/apple-aiml-research/ml-depth-pro.git
cd ml-depth-pro
python -m pip install -e .
source get_pretrained_models.sh
python "$WORK/infer_airsim_metric_depth_v01.py" "$IMAGES" --model depthpro --smoke --output "$WORK/depthpro_smoke.npz"
python "$WORK/infer_airsim_metric_depth_v01.py" "$IMAGES" --model depthpro --output "$WORK/depthpro_full.npz"
```

## 4. 本地评分

每个完整返回应有 480 个中心帧的 160×48 深度、帧号、推理时间、权重和输入哈希。两种候选单帧推理，π³mos 用 5 帧，评估的是相同目标帧上的系统效果。将两个 full.npz 文件放回本地 code/exports/metric_depth_v01/，在 code 下分别运行以下命令。只返回一个模型也可独立评分。

```powershell
python tools/score_airsim_metric_depth_v01.py exports/metric_depth_v01/da3_full.npz
python tools/score_airsim_metric_depth_v01.py exports/metric_depth_v01/depthpro_full.npz
```

评分只用原尺度 104 ms，纯前进取后 40 个窗口以排除 π³mos 标定段。脚本已用原图校验输入，评分函数用 AirSim 深度核对了 4 组前进速度统计。两款模型的实际安装、推理和返回文件评分尚未执行。
