# AirSimNH 道路采样对照

将 exports/airsim_cadence__20261219_145827_997796__v01/airsim_cadence_v01.zip 上传到服务器 /data/workspace/WYQ/mstd/code/exports/。不覆盖原代码。保留原 experiments/registry.csv。正式采集前预留至少 6 GB 可用空间，避免其他程序同时操作场景。

## 终端一

使用可显示 AirSim 场景窗口的 MobaXterm 终端。解压和预检只需要 Python 3。

```bash
cd /data/workspace/WYQ/mstd/code
echo '2887654777ed854aa1ddfadcbac883481053afca9815f8cd0e7ee88f48a23492  exports/airsim_cadence_v01.zip' | sha256sum -c - &&
mkdir exports/cadence_v01 &&
unzip exports/airsim_cadence_v01.zip -d exports/cadence_v01 &&
python3 exports/cadence_v01/collect_airsim_cadence_v01.py --plan-only
```

确认显示 216 cases、3672 poses。如已有相同道路配置的 AirSimNH 在 41451 端口运行，可跳过启动。否则执行下面的命令并保持窗口运行。

```bash
python3 exports/cadence_v01/launch_airsimnh.py --environment /data/workspace/WYQ/airSim/airsimnh_v181 --settings exports/cadence_v01/airsimnh_road_capture_v01.json
```

## 终端二

等待场景加载完成。先采 17 帧试跑，成功后自动开始正式采集。请保留终端至最后一条 RETURN 输出。若试跑失败，保留实验目录中的证据，检查 restore.json。

```bash
cd /data/workspace/WYQ/mstd/code
conda activate airsim_capture
python -u exports/cadence_v01/collect_airsim_cadence_v01.py --smoke &&
python -u exports/cadence_v01/collect_airsim_cadence_v01.py
```

传回第二条 RETURN 指向的 cadence_results.zip，并保留终端给出的 SHA256。无需重新运行 π³mos。原始 PNG、DepthPlanar、位姿、时间和索引保存在服务器 experiments/validation/ 的新目录内。

## 实验解释

road090 从 8 米到 74 米每隔 6 米一个中心，共 12 处。每处 0、1、5、10、20、30 km/h 与 0、±1°/秒交叉，中心时刻均沿道路正向。每组用 26 ms 为基本时间单位，在中心前后各取 1、2、3、4、6、8、12、16 个单位的相机位姿并采中心帧，共 17 帧。plan.json 的 windows 提供 26、52、104 ms 的 9 帧索引，不能直接顺序播放 17 帧作为等间隔输入。时间来自指定位姿间距，真实 RPC 时间单独保留。动态物体和曝光不保证同步。

回传后按中心点配对，使用原 V1，分别输入 160×48 和对齐后的 80×24。先以 AirSim 参考深度计算。比较局部垂直速度误差时将速度统一到 160×48 像素/秒，偏航统一为度/秒，不能直接比较每帧位移误差。固定 9 帧对应不同物理时间窗，短间隔会同时缩短信号积累时间和每帧位移。各速度每个转向仅 12 个位置，用于筛选，不作为正式验收。
