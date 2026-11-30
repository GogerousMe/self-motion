# road180 30km/h：刺激核验与模型运行

2026-11-27。采集来源：`experiments/validation/20261127_133755_513215__airsimnh_road180_s30kmh_capture__airsim_rpc__r01`。

## 已核验

- 六段600帧，1836项源文件哈希一致；采集complete与restore.ok均true，相机/载体姿态位置恢复误差为0。
- 五运动航向−15/−7/0/+7/+15°，相对目标最大偏差约0.00004712°；名义速度8.333280–8.333426m/s；相邻旋转记录为0。静止记录名义速度0，航向无定义。
- 从原始PNG制作160×48、320×96独立DAT套件；每套六段各100帧，原生加载器逐帧一致。未从MP4取像素，内参随图像缩放。已查看六条件选帧拼图。
- 制作审计：`experiments/validation/20261127_160504_305505__airsimnh_dat_preparation__image_cpu__r01/`。
- 七项刺激准备测试、三项评分测试通过。320×96 +7°两帧CPU入口检查完成：`experiments/scratch/20261127_161621_336__airsim_road180_s30kmh_baseline_320x96_f000002__py_rate_cpu__r01/`。这不是精度验收。
- 与已完成road09030km/h运行比较，模型源码、冻结配置与权重哈希、内参相同。仅扩展数据转换及运行器对road18030km/h身份的支持，未修改模型。

## 上传到服务器

1. 更新`tools/run_airsim_baseline.py`。
2. 上传整个`input/stimuli/selfmotion/airsimnh_road180_s30kmh__320x96__f000100__dt104ms__gray_resize__v01/`，保留DAT、manifest、truth、intrinsics、sidecar和其他配套文件。

服务器已经有上一轮相同源码、配置、权重和依赖，无需更换模型。转换脚本已在本机执行，服务器不需再转换。160×48套件只保留备用，本轮先跑320×96。

## 运行命令

模型环境mstd，不需AirSim在线；建议12GB可用磁盘，V1监视器约6.2GB。

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python tools/run_airsim_baseline.py \
  --road 180 --speed-kmh 30 --resolution 320x96 --plan-only

python -u tools/run_airsim_baseline.py \
  --road 180 --speed-kmh 30 --resolution 320x96
```

plan中的bundle必须含`airsimnh_road180_s30kmh`、nominal_speed_kmh为30、device为cuda、六个条件齐全。默认torch/cuda负责V1/MSTd，学习读出及可靠性沿用NumPy。推理不输入航向/速度真值，没有速度估计任务。

输出：`experiments/validation/<北京时间>__airsim_road180_s30kmh_baseline_320x96_f000600__py_rate_cuda__r01/`。完成后整个运行目录复制回本机同相对位置；V1大文件可随后复制，先保证plan、artifact、completion、summary、六条件estimates/model_config/model_report/readout_artifacts和MT/MSTd monitors齐全。

## 固定评分

前20帧预热，20–99帧评分，保持原门控、可靠性及MSTd不变。每航向全部候选MAE≤2°、P95≤5°、正式至少76/80有效；±7/±15°候选符号正确率≥95%且优于恒0°；静止0/100误发布。正式MAE另报，拒绝帧不作零误差，不以平均数覆盖单方向失败。

首先与road09030km/h作同地图跨路线复验，另与原road18010.8km/h比较。全路程85.8m对30.888m，另列约17.333333–30.888m共同物理区间，并对p−4中心位置作敏感性检查，不能称精确配对速度实验。完整协议及后续出口见`AIRSIM_ROAD180_SPEED30_PROTOCOL_V01.md`。本轮尚无完整模型精度结果，局部光流真值仍未认证。
