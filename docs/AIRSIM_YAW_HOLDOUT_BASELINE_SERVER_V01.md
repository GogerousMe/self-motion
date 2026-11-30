# 九组新运动条件：采集核验、DAT与服务器神经响应命令

2026-11-28。采集来源：`experiments/validation/20261128_192312_159648__airsimnh_road090_yaw_holdout_v01_capture__airsim_rpc__r01`。

## 已核验

- 九组900帧完整，2750项源文件哈希一致。completion.complete、restore.ok均true，相机/载体位置与旋转恢复误差0，pause_ok为true。
- 实际相邻位姿旋转率与解析帧间平均指令的最大偏差约0.000312°/s；变化段比较间隔平均值，不拿当前瞬时指令当GT。
- 纯平移实际航向约−7°、+7°；非零混合末端约−12.14803°、+12.14803°；变化组从0°出发并回到约0°，中间按计划启动/反向/停止。纯旋转无平移，航向null。
- 按实际位姿重新计算全部航向/旋转真值，与原生记录逐帧一致；全部移动组光心沿相同路径，静止/纯旋转光心固定。原始位姿和时间戳保留，局部场景光流GT仍未全图认证。
- 配置声明的神经模型、观察器v03、补偿v02源码/配置/权重SHA全部匹配，没有调参数。
- 从原始PNG转换320×96九段DAT，原生加载器逐帧一致，共900帧。没有MP4转码、删帧或插帧，内参同步缩放；已查看九组输入选帧拼图。

刺激：`input/stimuli/selfmotion/airsimnh_road090_yaw_holdout__320x96__f000100__dt104ms__gray_resize__v01/`。
审计：`experiments/validation/20261128_205009_036226__airsim_yaw_holdout_dat_preparation__image_cpu__r01/`。
两条件各两帧CPU入口检查完成：`experiments/scratch/20261128_205116_169__airsim_road090_yaw_holdout_baseline_320x96_f000004__py_rate_cpu__r01/`。这只验证入口，不是本轮精度验收。

## 服务器这一步做什么

**只运行冻结V1–MT–MSTd神经链，录制九组响应，作为无补偿参照。这个入口不启用图像旋转观察器或补偿器，服务器REPORT不是最终补偿效果。**

新输入的全部响应回来后，再用冻结观察器v03和补偿v02作离线对照；新结果不用于调参。推理仍只接收DAT、统一内参和104ms间隔，运动类型/真值只在模拟结束后评分。服务器核对所有冻结神经源码和权重，观察器/补偿器合同先记录，后续本机离线评估再严格核对，不要求服务器安装尚未集成的工具。

## 上传两项

1. `tools/run_airsim_yaw_holdout_baseline.py`。
2. 上述整个320×96刺激目录，保留manifest、GT、sidecar、intrinsics、映射、verification等配套文件，不能只传九个DAT。

不需重新上传采集源PNG/深度，也不需安装新环境或上传本机转换器。服务器沿用上次相同src、配置及三项权重；哈希不符时先停止核对，不修改冻结合同绕过检查。

## 执行

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python tools/run_airsim_yaw_holdout_baseline.py \
  --backend torch --device cuda --plan-only

python -u tools/run_airsim_yaw_holdout_baseline.py \
  --backend torch --device cuda
```

plan应有9条件，bundle含`road090_yaw_holdout`、device=cuda、104ms、center_delay_frames=4、GT_inference=false。V1/MSTd使用CUDA，原方向读出和可靠性仍用NumPy。V1监视器约9.29GB，建议至少20GB可用磁盘。

输出：`experiments/validation/<北京时间>__airsim_road090_yaw_holdout_baseline_320x96_f000900__py_rate_cuda__r01/`。

完成后整个目录复制回本机同相对位置；优先plan、artifact、completion、summary、REPORT，以及九个子目录的estimates、model_report、model_config、readout_artifacts和监视器`mt_vectors`、`heading_weighting_confidence`、`heading_weighting_vectors`、`mstd_activity`、`mstd_scores`；八方向视频另需`mt_normalization`。V1大文件可随后复制，保留服务器原始记录。

## 接下来的判定

严格按`AIRSIM_YAW_HOLDOUT_V01.md`揭晓前协议，比较无补偿、MT补偿和图像参考，保留全部启动/反向/停止与回退帧；逐条件报告中心与当前时刻误差、有效率、静止/纯旋转误报、额外滤波切换滞后。±7°纯平移作为非零回归，恒0°参照必报；不得用恒0°碰巧接近方向切换中点来宣称通过。

目前只完成输入和入口核验，没有新条件模型精度结论。九组属于同地图的新运动条件留出，不是跨地图/真实世界全能力验收。
