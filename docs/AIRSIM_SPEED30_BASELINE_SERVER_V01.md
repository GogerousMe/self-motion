# AirSim road090：30km/h冻结模型测试

采集来源：`experiments/validation/20261126_210616_020872__airsimnh_road090_s30kmh_capture__airsim_rpc__r01`。
采集与恢复均成功；1836个源文件哈希通过。六段各100帧：静止、−15°、−7°、0°、+7°、+15°。
实际位姿计算的水平角与目标差小于0.000052°；运动段名义速度8.333280–8.333426m/s；最大相邻旋转约0.00000171°。104ms是指定轨迹采样间隔，原始曝光时间另存。固定相机朝向的相对平移航向，不是转弯测试。

## 本机已完成

从原始PNG生成160×48和320×96两套DAT，未使用MP4转码。每套600帧，经原生加载器逐帧校验；内参同步缩放。

- `input/stimuli/selfmotion/airsimnh_road090_s30kmh__320x96__f000100__dt104ms__gray_resize__v01/`
- `input/stimuli/selfmotion/airsimnh_road090_s30kmh__160x48__f000100__dt104ms__gray_resize__v01/`
- 制作审计：`experiments/validation/20261126_220715_558734__airsimnh_dat_preparation__image_cpu__r01/`
- 六项刺激准备测试、三项评分测试通过；320×96 +7°两帧CPU入口检查通过，不作为精度验收。

## 上传文件

服务器已运行原road090模型，因此本轮只更新`tools/run_airsim_baseline.py`，以及上传上面的**整个320×96刺激目录**到同样相对位置。保留manifest、intrinsics、truth、sidecar等所有配套文件。

模型代码、配置和三套权重保持上轮版本。转换脚本`tools/prepare_airsim_heading_stimuli.py`增加了速度身份校验；本机已转换，服务器无需再次转换。160×48备用，本轮先不跑。

## 服务器命令

使用模型环境mstd，不需要AirSim在线。

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python tools/run_airsim_baseline.py \
  --road 090 --speed-kmh 30 --resolution 320x96 --plan-only

python -u tools/run_airsim_baseline.py \
  --road 090 --speed-kmh 30 --resolution 320x96
```

检查plan中的bundle必须含`airsimnh_road090_s30kmh`，nominal_speed_kmh必须为30，device为cuda，cases为六项。默认torch/cuda；方向及可靠性读出仍为原NumPy实现。保留V1约6.2GB，建议至少12GB可用磁盘。

正式输出自动命名：
`experiments/validation/<北京时间>__airsim_road090_s30kmh_baseline_320x96_f000600__py_rate_cuda__r01/`。
复制整个运行目录回来；优先plan、artifact、completion、summary、REPORT以及六子目录的estimates/model_report/model_config和MT/MSTd monitors，V1大文件可随后传。

## 固定比较协议

冻结方向修正、原硬门控、可靠性×原模长和MSTd配置。速度来自采集条件，模型不输入速度或真值，不输出车速。
各运动段固定前20帧预热、后80帧评分；报告全部候选MAE、正式MAE/P95、有效帧数和恒0°误差；静止报告误发布。与原10.8km/h road090同模型结果比较，不凭一次试跑宣称高速验收通过。

两个速度的完整100帧分别覆盖30.888m和85.8m，场景内容不同，整段差异不能全部归因为速度。
另报告约17.333–30.888m共同物理区间：低速约56–99帧、高速20–35帧；不是逐帧精确配对。最终以实际位姿筛选，共同区间也不能代替全段结果。
局部光流真值尚未认证；相机航向真值成立不等于所有表面局部光流真值均成立。
