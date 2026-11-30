# road090探查复核：可进入六条件采集

2026-11-26，本机复核源目录：experiments/validation/20261126_173731_891662__airsimnh_road090_probe__airsim_rpc__r01。

- completion.complete=true，restore.ok=true；记录的相机/载体恢复位置及旋转误差为0，暂停恢复成功。
- 79个checksums条目全部一致；本机route配置SHA256与源plan一致：4267f3b35612c85c4e8cc3bd8102470c5c03f10f78adb6d08703f3c58b2595b7。
- 11个位置覆盖0..30.888m，记录的相机距下方表面均约1.599609m，最大高度偏差约0.000391m，几何检查通过。
- 已查看完整route_contact_sheet：样点处为连续道路视景、未见穿入建筑或草地；这只是有限视觉检查，非自动语义认证，不能保证样点间无障碍/动态变化。
- 同一地图内另一行进方向的路线，不是独立仿真地图或真实道路泛化证明。树木阴影、近景停放车辆与首条道路分布不同，适合作为本阶段跨路线对照。
- 使用实际probe目录的capture --plan-only本机核对通过；没有启动或连接本机AirSim，没有执行真实长序列采集。

服务器下一步在airsim_capture环境，原AirSim实例保持运行：

```bash
cd /data/workspace/WYQ/mstd/code
conda activate airsim_capture
python -u tools/collect_airsim_heading.py \
  --route configs/airsim/airsimnh_road090_heading_v01.json \
  --mode capture \
  --probe-run experiments/validation/20261126_173731_891662__airsimnh_road090_probe__airsim_rpc__r01
```

高度1.6m、名义3m/s、104ms、原图640×192，静止/−15/−7/0/+7/+15六段各100帧；模型不改，不混入30km/h条件。输出airsimnh_road090_capture全新目录，采完自动预览MP4并恢复现场。

采完将实际capture父目录整份返回本机experiments/validation，优先completion/restore/summary/plan/cases/camera_info及各段heading_truth；完整图像深度和位姿用于DAT转换及后续质检。仍需转换为独立road090刺激包后再跑模型，不使用原来限定road180的转换命令。
