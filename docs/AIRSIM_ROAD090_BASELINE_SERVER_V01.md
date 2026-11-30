# road090采集检查及服务器模型运行

原始采集：experiments/validation/20261126_175921_487483__airsimnh_road090_capture__airsim_rpc__r01。
600帧六段完整，现场恢复成功。1836项源文件校验一致。五段实际位姿航向为−15/−7/0/+7/+15°，段内旋转记录0；静止方向保留null。

两套DAT已经在本机制备并登记，原生加载器验证12文件/1200帧：
- input/stimuli/selfmotion/airsimnh_road090__160x48__f000100__dt104ms__gray_resize__v01/
- input/stimuli/selfmotion/airsimnh_road090__320x96__f000100__dt104ms__gray_resize__v01/

保持第一道路完全相同的Pillow灰度/LANCZOS缩放、104ms间隔、80帧评分和320×96内参（fx=fy184.058933258、cx159.5、cy47.5）。1836项校验和每帧像素SHA核对保存于：experiments/validation/20261126_190121_034824__airsimnh_dat_preparation__image_cpu__r01。

原始PNG输入，不从MP4制作DAT。局部光流GT仍未认证。已查看新DAT的输入接触表。8项转换/评分回归通过，实际+7°新DAT两帧CPU正常入口通过。没有进行正式600帧CUDA运行，也没有改模型或训练。

## 同步到服务器

第一轮源代码/权重不变，本机对照road180实际运行保存的src哈希无差异。只需追加：

```text
tools/run_airsim_baseline.py                        更新，有--road选项，默认180兼容
input/stimuli/selfmotion/airsimnh_road090__320x96__f000100__dt104ms__gray_resize__v01/   新包整目录
```

如后续服务器也需要重建DAT，再同步tools/prepare_airsim_heading_stimuli.py；本轮已制备，不需重建。保留旧road180目录，不覆盖/改名。

## 服务器命令

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python tools/run_airsim_baseline.py --road 090 --resolution 320x96 --plan-only
python -u tools/run_airsim_baseline.py --road 090 --resolution 320x96
```

使用模型环境mstd，非AirSim采集环境。无需启动AirSim。CUDA不可用时拒绝静默回退。实际V1/MSTd在GPU，连续方向及可靠性仍CPU。正式保存V1约6.2GB，加其他监视器预留至少12GB。

实际输出：experiments/validation/<时间>__airsim_road090_baseline_320x96_f000600__py_rate_cuda__r01/。
六个子条件的参数、报告、估计记录和V1/MT/MSTd齐全；每10帧进度，父目录summary/REPORT逐段更新，全部完成有completion。每次新目录，不覆盖旧结果。

完成后把实际父目录复制回本机code/experiments/validation，名称不变。优先父目录plan/artifact/completion/summary/REPORT和六子目录model_config/model_report/estimates，以及mt_vectors/mt_normalization/heading_weighting_vectors/heading_weighting_confidence/mstd_activity/mstd_scores的完整metadata+values。V1可后传，保留服务器完整记录。

## 下一步分析范围

冻结同一模型比较road180与road090逐航向候选/正式误差、有效率、静止误发布和偏差；不混入权重更新。输入属于同地图不同路线，不当作真实道路或跨地图完整泛化。road090还没有模型验收成绩。
