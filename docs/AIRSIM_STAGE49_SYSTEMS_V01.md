# 4.9 road090 系统级速度对比

服务器安装及运行请用 [V02 逐模型执行单](AIRSIM_STAGE49_COMPARE_V02.md)。下方旧命令仅保留作历史记录。

首轮只比较最终速度。共同输入为 4.7 capture.zip 中的 640×192 PNG，4.8 Metric3D 的 full.npz 提供对齐的米制预测 Z。results.zip 提供位姿真值、MSTD 已保存的运动响应和原 CPU 计时。全部方法按 26 ms 轨迹时间运行，右转为正，Vz 为相机前向分量。没有使用 AirSim 深度、真值尺度校正或针对结果调整参数。

## 上传和第一批

上传 [运行包](../exports/20261223_200414_133180__stage49__v01/stage49_v01.zip) 和 [环境脚本](../exports/20261223_200414_133180__stage49__v01/setup_stage49_v01.sh) 到服务器 mstd/code/exports/ 下。直接执行 ZIP。脚本按首次安装编写，已有同名环境时跳过创建并检查包版本，不覆盖。

```bash
cd /data/workspace/WYQ/mstd/code
conda activate mstd
set -o pipefail
echo 'a14c6bbff33676bfd9debf253b520d6e4d3ebe5919fddd501c27e0505960ef34  exports/stage49_v01.zip' | sha256sum -c -
echo 'f1648d5c1433f4626edec2c3009cf983e4e040e9b3fdcea141d1d247bf5c0024  exports/setup_stage49_v01.sh' | sha256sum -c -
ls -lh exports/20261223_174555_116936__road090_continuous__v01/{capture,results}.zip
ls -lh exports/*__stage48_metric3d_full__v01/full.npz
bash exports/setup_stage49_v01.sh classic
conda activate mstd49_cpu
python -B -u exports/stage49_v01.zip smoke mstd lk farneback
```

如果缺少 Metric3D 回传，先按 [4.8 执行单](AIRSIM_STAGE48_CONTINUOUS_DEPTH_V01.md) 完成 full metric3d。若有多个完成目录，在运行命令末尾增加 --depth exports/实际目录名。smoke 每段中间取一个中心，查看各 RETURN 目录 summary.json 的 all.valid、单位和方向。有明显异常先排查。full 逐个模型执行，失败后只重跑未完成项。

```bash
python -B -u exports/stage49_v01.zip full mstd lk farneback
bash exports/setup_stage49_v01.sh vo
OMP_NUM_THREADS=1 python -B -u exports/stage49_v01.zip smoke hybrid color
OMP_NUM_THREADS=1 python -B -u exports/stage49_v01.zip full hybrid color
```

Open3D 属于独立位姿换算组，可选。B0 已在本机跑完。运行时无需开启 AirSim。

## GPU 方法

沿用服务器已有 cu124 兼容经验，在独立环境安装。权重只从可信官方来源获取。必须核验 GPU、模型列表、权重及 13 中心试算后再跑 full。没有在目标服务器实测安装、显存、速度或精度。

```bash
cd /data/workspace/WYQ/mstd/code
bash exports/setup_stage49_v01.sh gpu
bash exports/setup_stage49_v01.sh weights
conda activate mstd49_flow
python -B -u exports/stage49_v01.zip smoke sea_raft_m dpflow
python -B -u exports/stage49_v01.zip full sea_raft_m dpflow
```

B3 使用 [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT) 的 [PTLFlow 移植](https://github.com/hmorimitsu/ptlflow/tree/main/ptlflow/models/sea_raft)。B4 使用 [DPFlow 作者实现](https://github.com/hmorimitsu/ptlflow/tree/main/ptlflow/models/dpflow)。网络不通可手动下载 [SEA-RAFT M KITTI](https://github.com/hmorimitsu/ptlflow/releases/download/weights1/sea_raft_m-kitti-e51f7603.ckpt) 和 [DPFlow KITTI](https://github.com/hmorimitsu/ptlflow/releases/download/weights1/dpflow-kitti-4e97eac6.ckpt)，分别保存为 cache/stage49/sea_raft_m.ckpt 和 cache/stage49/dpflow.ckpt。只做科研评价。

B5 选择 [WAFT main](https://github.com/princeton-vl/WAFT/tree/main)，不要混用 waftv2。下载 [原作者权重目录](https://drive.google.com/drive/folders/1qimz12pIEwktiBYwYtPQcCrYykBHw-bX?usp=sharing) 中匹配 tar-c-t-kitti.json 的 tar-c-t-kitti.pth 到 cache/stage49/。保存 git 输出的提交号。适配按官方 demo 编写，采用严格权重检查，若缺少匹配文件或依赖不记录结果。

```bash
bash exports/setup_stage49_v01.sh waft
conda activate mstd49_flow
python -B -u exports/stage49_v01.zip smoke waft
python -B -u exports/stage49_v01.zip full waft
```

B6 [BEV-DWPVO](https://github.com/WeiYuFei0217/BEV-DWPVO) 为条件项。官方 KITTI 模型需适配相机外参、BEV 范围、帧间距和坐标方向，尚未提供 AirSim 适配，不能直接计入本轮。

## 评价约定

- B1–B5 是本项目组合的速度估计系统。中心向前后各 52 ms 取位移，中心差分除以 0.104 s。LK 跟踪角点，其余在 8 像素网格取样。以预测 Z 和相机内参构造图像速度方程，同时估计横向速度、Vz 和偏航角速度，五次稳健最小二乘，残差阈值 2 px/s。不用 MSTD 求解器。只输出系统级指标。不是原论文的速度成绩。
- [Open3D](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_odometry.html) Hybrid 和 Color 用两端 RGB 与预测深度估计相对变换，取逆后计算中点前向位移及右正偏航增量，除以 0.104 s。深度截断 100 m，关联差 1 m。4.8 未预测各段边界外深度，每段 4 个中心不可用，最高覆盖 2217/2269。不得插值补齐。MSTD 仍为 26/104 ms 双尺度，取相同中心。
- MAE、绝对误差 P95、方向、有效率、直行误报按 4.7。summary.json 选 straight 查看四档恒速误报，mixed 查看带转向方向，all 查看总体，start_stop 和 switch 的 transitions 查半幅切换。只在计划前后 20 帧搜索连续 3 个中心过线，取最近一次。无过线只报次数。连续帧相关，不视为独立试验。
- compute_ms 为运动处理时间，MSTD 用 4.7 缓存的 CPU push 时间，其他方法为本轮计时。service_ms 加 4.8 单帧深度时间，深度每帧缓存复用。wait_ms 为等帧，组合及里程计 52 ms，MSTD 416 ms。isolated_ms 为保守串行相加，queue_ms 为按 26 ms 输入模拟串行排队，未计读盘、解码、初始化。不同环境和缓存计时只能粗估。B0 费用设零。smoke 不用于性能排名。
- 下载各模型 RETURN 的完整 full 目录到本地 code/exports/。本地执行以下 PowerShell 命令。存在重复或失败目录时只选每组一个完成目录。保留全部有效率，精度主表选 paired，另列 all_available。第五阶段再增加道路、真实弯道和复杂运动。首轮完成后按误差、覆盖和成本选候选，暂不拆解模型。

```powershell
$folders = (Get-ChildItem exports -Directory -Filter '*__stage49_*_full__v01').FullName
python -B tools/compare_stage49_v01.py @folders
```

## 本地检查

[B0 的结果](../exports/20261223_200442_151555__stage49_zero_full__v01/summary.json) 共 2269 个中心。Vz MAE 3.882 m/s，ω MAE 0.479°/s，误报 0%，方向正确 0%。解析投影输入恢复 5 m/s、右转 1°/s。真实图像配临时常数深度仅作管线试算，MSTD、LK、Farnebäck 各 13 个中心均有输出，未用于评分。本地尚无 4.8 Metric3D 正式回传。
