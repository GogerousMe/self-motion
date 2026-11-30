# 旋转干扰首轮：输入核验与冻结模型命令

2026-11-27。源采集：`experiments/validation/20261127_193631_824394__airsimnh_road090_yaw1_capture__airsim_rpc__r01`。

## 已完成的输入核验

1837项源文件哈希一致，六条件600帧完整，completion.complete、restore.ok均true，相机/载体位置与姿态恢复误差0。逐帧以实际Scene位姿重新计算并对照保存真值，旋转和混合组实际旋转率约±1°/s（绝对值约0.99974–1.00025°/s），纯旋转的相机光心位移为0、平移航向为null。

两混合组和纯平移组的逐帧相机位置一致（检查容差1mm），名义平移速度约8.33328–8.33343m/s。向左旋转混合段航向约0°→+10.29603°，向右旋转混合段约0°→−10.29602°。这是指定104ms轨迹时间的速度/旋转率，不是RPC曝光墙钟速度；原始时间戳保留。

原始PNG转换成320×96灰度DAT六段各100帧，原生加载器逐帧一致，未使用MP4转码、未删帧，内参同步缩放，已查看输入拼图。

- 刺激：`input/stimuli/selfmotion/airsimnh_road090_yaw1__320x96__f000100__dt104ms__gray_resize__v01/`
- 转换审计：`experiments/validation/20261127_214327_427851__airsim_yaw_dat_preparation__image_cpu__r01/`
- 四项动态评分测试通过，验证p−4/当前时刻分别评分、纯旋转null语义及拒绝帧不隐藏全部候选误差。
- 纯旋转和混合运动各两帧CPU入口完成：`experiments/scratch/20261127_214445_785__airsim_road090_yaw1_baseline_320x96_f000004__py_rate_cpu__r01/`。仅入口检查，不作为精度验收。
- 与road18030km/h正式基线的模型源码、配置/三项权重哈希和内参一致，模型无改动。

## 上传两项

1. 新入口`tools/run_airsim_rotation_baseline.py`。
2. 上述整个320×96刺激目录，保留manifest、truth、sidecar、intrinsics和映射等全部文件。

运行入口独立，不依赖转换脚本或旧run_airsim_baseline.py；复用服务器已有相同src、冻结配置和三项权重。不能用固定航向的旧运行器代替。

## 服务器运行

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python tools/run_airsim_rotation_baseline.py \
  --resolution 320x96 --backend torch --device cuda --plan-only

python -u tools/run_airsim_rotation_baseline.py \
  --resolution 320x96 --backend torch --device cuda
```

不需AirSim在线。plan中应为六个条件、bundle含road090_yaw1、center_delay_frames=4、104ms、GT_inference=false、device=cuda。V1/MSTd用CUDA，原方向读出及可靠性仍是NumPy。建议12GB可用磁盘，V1监视器约6.2GB。

输出：`experiments/validation/<北京时间>__airsim_road090_yaw1_baseline_320x96_f000600__py_rate_cuda__r01/`。完成后整个目录复制回本机；优先plan/artifact/completion/summary/REPORT，以及六子目录的estimates、model_report、model_config、readout_artifacts和MT/MSTd monitors，V1大文件可随后复制。

## 本轮看什么

模型推理只接收DAT图像、统一内参与104ms间隔。运动种类、旋转率、位姿和航向真值都不传入模型，仅用于推理结束后的离线评分。

- static：100帧有效平移航向误发布应为0，不算0°航向误差。
- rotation_ym001/rotation_yp001：平移航向无定义。报告稳定80帧和全部100帧误发布，理想稳定0/80；不把候选接近0°算正确。
- translation：纯平移回归保持MAE≤2°、P95≤5°、正式至少76/80有效。
- translation_rotation_ym001/translation_rotation_yp001：主评分固定p−4中心对应真值，目标MAE≤2°、P95≤5°、有效至少76/80；同时报告相对当前p帧GT的误差，保留可用时刻和延迟。正式MAE仅在有效帧上另报，全部候选始终评分，不把拒绝帧当0。

初始20帧固定预热，不根据结果优化对齐或选帧。±1°/s下四帧相差约0.416°，中心对齐好不能代表当前时刻同样好。测试目标是确定旋转鲁棒性边界；若失败，先定位同源MT与MSTd表现，再决定补偿/模板开发，不改门槛或立刻重训。局部光流GT尚未认证，航向结果不能替代局部方向验收。
