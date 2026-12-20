# AirSim 六组 π³mos 深度与旋转对照

已准备独立运行包，未修改共享 V1、MT、平移航向或现有旋转原型。服务器使用用户确认的 mstd_pi3 环境及权重路径。尚未在服务器执行模型。

本机压缩包位于
`exports/airsim_pi3__20261219_133731_699784__v01/airsim_pi3_v01.zip`，138456951 字节。

SHA256 为 `9a0c30fb0b10ee0b0f06f74f463d8ea659931a660190150b0ffa671b976fb895`。

## 服务器操作

把压缩包上传到
`/data/workspace/WYQ/mstd/code/exports/airsim_pi3__20261219_133731_699784__v01/`。

以下命令在服务器终端执行。先校验，成功后继续。

```bash
conda activate mstd_pi3
cd /data/workspace/WYQ/mstd/code/exports/airsim_pi3__20261219_133731_699784__v01
echo '9a0c30fb0b10ee0b0f06f74f463d8ea659931a660190150b0ffa671b976fb895  airsim_pi3_v01.zip' | sha256sum -c -
unzip -n airsim_pi3_v01.zip -d run_v01
cd run_v01
python infer_airsim_pi3_v01.py --check-inputs
```

检查通过后先试跑，每条件一个窗口，共六个。

```bash
python -u infer_airsim_pi3_v01.py \
  --repo /data/workspace/WYQ/Pi3MOS-SLAM-main \
  --weights /data/workspace/WYQ/Pi3MOS-SLAM-main/checkpoints/model.safetensors \
  --smoke
```

成功后执行完整推理，共480个窗口。烟雾测试与完整结果文件名不同，互不覆盖。

```bash
python -u infer_airsim_pi3_v01.py \
  --repo /data/workspace/WYQ/Pi3MOS-SLAM-main \
  --weights /data/workspace/WYQ/Pi3MOS-SLAM-main/checkpoints/model.safetensors
```

需要传回的文件为
`/data/workspace/WYQ/mstd/code/exports/airsim_pi3__20261219_133731_699784__v01/run_v01/airsim_pi3_results.npz`。

可同时传回 `airsim_pi3_smoke.npz` 及终端输出。重复执行完整命令会明确拒绝覆盖已存在的结果。

## 数据与对齐

使用源采集 `20261127_193631_824394__airsimnh_road090_yaw1_capture__airsim_rpc__r01`。
六条件分别为 static、translation、rotation_ym001、rotation_yp001、translation_rotation_ym001、translation_rotation_yp001，每段100帧。

π³mos 接收原始640×192 RGB，按上轮服务器相同的 preprocess_tensor_for_pi3 处理。取最后一帧 local_points 的 Z 分量，双线性重采样到160×48。结果保存预处理尺寸和原始深度尺寸，返回后需要复核外部预处理是否引入裁剪或填充。当前本机未运行该外部模型。

V1 接收原图转灰度后以 PIL LANCZOS 缩至160×48的图像，使用冻结模型重放全部100帧，保存第20–99帧的32位置、每位置9点、28通道原始Hz响应。先按帧保存，再求局部二维速度和原质量权重。

V1响应 p 的运动中心为 t=p−4。π³mos 窗口为 t−4至t，共5帧，绝不使用晚于该中心的图像。每条件80个输出，目标帧16–95。输出保留响应时刻与中心时刻，不声称实时零延迟。

参考深度为同一中心帧的DepthPlanar，用最近邻中心对齐缩放至160×48。32个中心点的逆深度除以其均值，仅用于平移项。真实偏航由实际Scene相机位姿在中心帧前后各一帧求得，只用于评分。

源文件1837项哈希已核对，600帧的图像/深度相机位姿与指定104ms时间轴已核对。原曝光时间差单独记录。抽样重投影检查保留在准备目录 geometry_audit.json。相机位姿相同不能认证动态物体的像素对应或曝光严格同步，因此该深度称为参考深度。

服务器压缩包仅包含RGB图像、图像清单、推理脚本和README，不包含深度真值、位姿、运动标签或V1响应。

## 本机实验命令

在 code 目录下使用能导入numpy、Pillow、OpenCV的项目Python。

重新准备会创建全新实验和压缩包，不覆盖已有结果。

```powershell
python tools/prepare_airsim_pi3_v01.py
```

本轮无深度和参考深度对照已经完成。重新运行用以下命令，会创建新运行。

```powershell
python tools/run_airsim_depth_compare_v01.py --prepared experiments/validation/20261219_133731_699784__airsim_pi3_prepare_640x192_f000600__image_cpu__r01
```

将服务器完整结果放入 `cache/airsim_pi3_return_v01/airsim_pi3_results.npz` 后运行以下命令，复用本轮保存的V1响应，不需重新跑V1。

```powershell
python tools/run_airsim_depth_compare_v01.py --prepared experiments/validation/20261219_133731_699784__airsim_pi3_prepare_640x192_f000600__image_cpu__r01 --responses experiments/validation/20261219_133830_160460__airsim_depth_compare_160x48_f000600__py_rate_cpu__r01 --result cache/airsim_pi3_return_v01/airsim_pi3_results.npz
```

评分器核对输入哈希、推理脚本哈希、条件顺序、全部480组帧号及深度尺寸。参考深度无效的位置回退单位逆深度，模型深度任一中心点无效时整端点回退无深度，均保留计数。固定稳健尺度0.02像素/帧，水平权重0.1×质量平方，垂直权重为质量。未根据本批结果调参。

## 已完成基准

运行 `20261219_133830_160460__airsim_depth_compare_160x48_f000600__py_rate_cpu__r01`。
每条件80个端点，误报线为零速输出绝对值至少0.3度/秒。

| 条件 | 无深度 | 参考深度 |
|---|---:|---:|
| 静止误报 | 0/80 | 0/80 |
| 纯平移误报 | 80/80 | 77/80 |
| 纯旋转负向MAE | 0.2424 | 0.0728 |
| 纯旋转正向MAE | 0.2145 | 0.0775 |
| 混合负向MAE | 5.0197 | 3.7102 |
| 混合正向MAE | 5.2390 | 4.8524 |

MAE单位度/秒。本批平移名义30km/h，远高于先前缓慢合成平移场景。参考深度改善部分结果，未解决平移和混合运动。不能据此证明深度无效，也不能声称旋转分离已通过。全部端点保留，相邻帧共享响应历史。

基准报告、原始响应与逐帧结果保存在运行目录。两个几何求解测试通过，压缩包输入检查通过，独立解压验证由 `tools/verify_airsim_pi3_package_v01.py` 执行。
