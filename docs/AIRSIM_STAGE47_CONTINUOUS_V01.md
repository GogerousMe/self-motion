# 4.7 连续平面自运动｜服务器执行单

统一工作目录 /data/workspace/WYQ/mstd/code 。此版是独立实验入口，不改变默认 V1、MT、MSTd 或平移航向。旧 /data/workspace/WYQ/stage4_v01 留作历史，不再需要进入。代码维护在本地 code/tools、code/tools/prototypes、code/configs。传输 ZIP 是可执行的发布快照，首次运行添加仓库缺少的源码和配置。若发现任何同名文件内容不同，原文件保持不变，自动使用仓库内 cache/stage47_哈希/ 的整套匹配代码。每次入口打印 Code 和 Project。缓存可由发布包还原，无须另建项目。

## 1 上传及检查

只把 [stage47_v01.zip](../exports/airsim_continuous__20261222_162259_439070__v01/stage47_v01.zip) 放进服务器 /data/workspace/WYQ/mstd/code/exports/。不用解压。需要原有两个 registry.csv。采集使用 airsim_capture，回放自动调用原 DA3 环境中的 Python、NumPy、Pillow 和 OpenCV，不加载 DA3 权重。预留至少 6 GB 空间。

```bash
cd /data/workspace/WYQ/mstd/code
conda activate airsim_capture
echo '105ba48ec42e889ff083053c806b382d855ddc508af55d0c581e78201d514d31  exports/stage47_v01.zip' | sha256sum -c - &&
python -B exports/stage47_v01.zip plan &&
python -B exports/stage47_v01.zip check
```

应显示 13 cases 2685 images 2269 outputs、Replay OK 和 Capture imports OK。check 不连接 RPC。回放解释器默认 /data/workspace/WYQ/airsim_metric_v02/work/da3/env/bin/python，迁移环境后可在 check、smoke、full、replay 命令末尾添加 --python /绝对路径/bin/python。

## 2 启动场景

若已有 road090 设置的 AirSimNH 在 41451 运行可跳过。否则在有显示环境的终端一启动，保持窗口和场景运行。使用 /data/workspace/WYQ/airSim/airsimnh_v181，路径变化时加 --environment 后接实际目录。

```bash
cd /data/workspace/WYQ/mstd/code
python3 -B exports/stage47_v01.zip launch
```

## 3 采集与回放

终端二可进入 tmux。采集期间会暂停、改变仿真相机和载体位姿，结束或异常会尝试恢复，勿同时操作同一场景。观察 restore.json。若恢复失败，先检查场景状态。

```bash
cd /data/workspace/WYQ/mstd/code
conda activate airsim_capture
python -B -u exports/stage47_v01.zip smoke
```

先确认输出 CAPTURE_OK、两个 RETURN 和 DONE 9 outputs，检查 valid 数。有效数为零、独立窗口不一致、相机姿态或投影报错时先排查。试算通过再执行以下命令。

```bash
python -B -u exports/stage47_v01.zip full
```

预期 DONE 2269 outputs，valid 数以实际输出为准。试算写入 experiments/scratch，正式采集和回放分别写入 experiments/validation 的不同新目录。回放中断且已打印 CAPTURE_OK 时，复制该行的目录作为 replay 参数，避免重采。

```bash
python -B -u exports/stage47_v01.zip replay 实际CAPTURE_OK目录
```

每次打印 RETURN 的 results.zip 和 capture.zip 路径、SHA256。回传正式运行的整个 exports/时间戳__road090_continuous__v01/ 目录，保留目录名和清单。放在本机 code/exports/ 下。带宽不足先传 results.zip、checksums.json、artifact.json。capture.zip 包含原始 PNG、DepthPlanar、位姿和原始时间戳，后续预测深度复核仍需要。不要用试算覆盖正式实验。

## 4 已锁定的实验条件

- 复用 road090 的相机锚点、投影和设置。以 26 ms 的轨迹时间逐帧设置位姿，沿道路正向平移，单独设置相机朝向。转向不改变世界平移路径。以实际返回位姿的中心差分得到相机前向 Vz 和右正偏航。RPC 耗时不充当图像采样间隔。动态物体、曝光及真实实时性能不在此轮认证范围。
- 11 段各 193 帧，包括静止、纯前进 5/10/20/30 km/h、原地与 10/30 km/h 下的左右 1°/s 转动。另有 321 帧启动加速至 30 km/h、保持、减速至停，以及 241 帧 20 km/h 直行、左转、直行、右转、直行。各段独立清空状态。试算独立采 41 帧 30 km/h 配右转。
- 首轮用 AirSim 光轴深度，读取中心帧 32 个位置。33 个槽位的环形缓冲，短路每帧，长路每 4 帧，中心后 104 ms 保留短路结果，等 12 个输入时刻后按中心键取回并联合发布。首个中心索引 16，输入索引 32。N 帧产生 N−32 个候选输出。缺图或无效深度不插值。每段首、中、尾三个中心用独立窗口复算并核对。
- results.zip 含 continuous.csv、summary.json、config.json、各段输入与响应 NPZ。记录 Vz 与 ω、真值、两路单尺度结果、无效原因、中心和到齐时间、误报数、最长连续误报、CPU 推送耗时。serial_ready_delay_ms 以 26 ms 等间隔到帧、单线程串行排队模拟，含 416 ms 等窗，不含文件解码、RPC 或预测深度耗时。无效窗口中断连续误报统计，单独报有效数。
- 结束条件为核对输出覆盖、时间对齐、独立回放一致性、轨迹切换响应、误报持续时间和排队增长。暂不改冻结权重，不将本路段作为新路线验收。结果完整后再决定实际预测深度对照和第五阶段容差。

## 5 本地验证

历史 AirSim 真实窗口在给定采样时刻与独立窗口一致。已测试缺帧、异常恢复、模拟采集、打包及目录冲突。模拟相机的纯色图无有效运动约束，9 条均按预期无效。真实服务器尚待执行。可复现打包工具为 tools/package_continuous_v01.py。
