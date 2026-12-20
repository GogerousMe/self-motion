# 深度模块独立验证准备

准备运行 `20261218_153354__yaw_depth_bridge_160x48_f000864__numpy_cpu__r01`。已验证输入与合成几何回放，未运行真实网络。本机 MX350 显存 2048 MiB，驱动 536.40，工具包 11.3。项目 Python 3.12 未发现 torch、mmcv、safetensors 或 timm，未发现已安装的 WSL 发行版或目标权重。本机连接 GitHub、Google Drive 和 Hugging Face 超时。没有修改驱动或系统环境。

## 两个入口

- [π³mos 官方调用](https://github.com/PRBonn/Pi3MOS-SLAM/blob/main/dpvo/dpvo.py) 读取 local_points 的第三个分量。独立入口固定用 t−4 到 t 的五帧，取最后一帧，不使用轨迹或跨帧绝对尺度。与完整系统的历史帧选择不同。[模型定义](https://github.com/PRBonn/Pi3MOS-SLAM/blob/main/pi3/models/pi3.py) 默认使用 ViT-L 编码器和 36 层 1024 维解码器。按标准注意力和四倍宽前馈层估算，仅主解码器线性权重约 36×12×1024² 个，FP32 约 1.69 GiB，尚未计编码器、输出层和临时张量。自动混合精度不代表所有参数均以半精度常驻。本机不适合直接跑这个默认配置，实际峰值待测。
- [DROID-W 单目先验](https://github.com/MoyangLi00/DROID-W/blob/main/src/utils/mono_priors/metric_depth_estimators.py) 支持多种深度模型。此处选择 [Metric3D ViT Small](https://github.com/YvanYin/Metric3D/blob/main/hubconf.py)，用其本地权重和 DROID-W 的预处理函数，逐张读取 t 帧。该接口会缩放并补边至 616×1064。原始 160×48 灰度输入复制成三通道，放大不会创造真实细节。这是深度先验测试，不是完整 DROID-W 的优化深度。2 GiB 是否够用未实测。

## 输入与运行

使用各官方项目独立环境，参考 [π³mos 安装与权重](https://github.com/PRBonn/Pi3MOS-SLAM) 和 [DROID-W 安装与子模块](https://github.com/MoyangLi00/DROID-W)。DROID-W 仍需其第三方导入依赖和 Metric3D 源码。下列命令供外部推理环境使用，路径变量应指向实际源码和权重。脚本未在真实网络环境下执行，需先完成单序列试跑，检查导入、权重匹配、峰值显存与输出有效率。

```bash
python infer_yaw_depth_v01.py images.npz metric_smoke.npz --backend droid_metric --repo "$DROID_W" --metric-repo "$METRIC3D" --weights "$METRIC_WEIGHTS" --smoke
python infer_yaw_depth_v01.py images.npz pi3_smoke.npz --backend pi3mos --repo "$PI3MOS" --weights "$PI3_WEIGHTS" --smoke
python infer_yaw_depth_v01.py images.npz metric_full.npz --backend droid_metric --repo "$DROID_W" --metric-repo "$METRIC3D" --weights "$METRIC_WEIGHTS"
python infer_yaw_depth_v01.py images.npz pi3_full.npz --backend pi3mos --repo "$PI3MOS" --weights "$PI3_WEIGHTS"
```

输入无姿态、真值、场景标签或 V1 响应。每个模型 108 段，每段 32 帧，按原序列顺序取画面 20–27，对应 V1 响应 24–31。输出保留完整深度图、帧号、推理用时、设备、峰值已分配显存及输入和权重校验值。外部推理结果放入项目 cache 独立子目录后，在 code 下运行以下命令。

```bash
python tools/check_yaw_depth_bridge_v01.py --prepared experiments/validation/20261218_153354__yaw_depth_bridge_160x48_f000864__numpy_cpu__r01/images.npz --result cache/yaw_depth_results/metric_full.npz
```

另一组使用 pi3_full.npz。只接受与准备包哈希、位置、序列和帧号一致的完整输出。按当前帧 32 点对数深度分两档，指定 2 倍距离比，同时评分原始相对深度。任一点无效则该帧回退统一尺度，保留覆盖率。合成几何回放 864 个时刻中，无深度误报 25、准确深度 6、两档 7，均非模型成绩。比较误报、最长连续误报、混合转速误差、方向和尾部误差，另查实时性。
