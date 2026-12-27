# road180 既有系统复测执行单

本轮只复用已跑过的 4.9 方法，冻结候选和输入。无需启动 AirSim、重新采集、重新计算 Metric3D 或安装新环境。服务器保留了旧目录时可以直接运行。若环境已变，先读检查报错，不自动覆盖或升级。

## 一次上传

上传本地 [bench4106.zip](../exports/20261227_210250_897786__road180__bench4106__v01/bench4106.zip) 到 /data/workspace/WYQ/mstd/code/exports/。保持 ZIP 格式。入口只用标准库，子进程通过 conda run 调用原来的 compare/envs/road49_flow、road49_ufm、road49_map、road49_cpu、road49_vo。推理脚本解到 cache/bench4106_加包哈希前缀。保留已有 compare 文件和历史实验。程序固定读取以下两个目录，若已从服务器移走，按原名称传回。

- exports/20261227_200949_034763__road180_continuous__v01
- exports/20261227_201651_998039__road180_stage4106_metric3d_full__v01

## 第一批，优先回答高速左转和速度差距

在服务器 Bash 执行。用 tmux 避免连接中断。若当前已经在 tmux 内，可直接使用当前窗口。

```bash
cd /data/workspace/WYQ/mstd/code
conda activate mstd
echo 'd84a576acad322df5146ede9c27345fa45e244ae3f1b7c98b62a62ced47467ad  exports/bench4106.zip' | sha256sum -c - &&
python -B -u exports/bench4106.zip check ufm sea_raft_m dpflow
```

检查成功后执行下方命令。一次只运行一个模型，依次执行 13 个中心的 smoke 和 2269 个中心的 full。全量计算不调整模型参数。程序要求每个烟测中心有效，失败跳过该模型并继续其他模型，最后返回失败清单。若检查中某个模型的环境或文件缺失，可把该模型名从本次命令移除，先做其余模型。

```bash
cd /data/workspace/WYQ/mstd/code
conda activate mstd
set -o pipefail
mkdir -p compare/logs
python -B -u exports/bench4106.zip batch ufm sea_raft_m dpflow 2>&1 | tee "compare/logs/road180_flow_$(date +%Y%m%d_%H%M%S).log"
```

按需要单跑。例如只复跑 UFM 时使用 `python -B -u exports/bench4106.zip batch ufm`。若烟测已通过但全量中断，可执行 `python -B -u exports/bench4106.zip full ufm`，会新建目录、从头计算。每次新开终端先进入上述目录并激活 mstd。

## 第二批，仅用于补全完整系统对比表

```bash
python -B -u exports/bench4106.zip check hybrid color mapanything &&
python -B -u exports/bench4106.zip batch hybrid color mapanything
```

Open3D Hybrid、Color 需要前后两帧对应深度。每段端点缺四个中心，13 段理论上最多 2217/2269，有效数量还受配准失败影响。MapAnything 用三帧 RGB 相机位姿差分，不接 Metric3D。前三个学习式光流和 LK、Farnebäck 都需要把位移与中心深度送入运动求解器。比较的是系统输出，不能把光流网络描述为直接预测 ω 与 Vz。

LK 已有本地结果。仅需服务器同环境计时时才重跑 `python -B -u exports/bench4106.zip batch lk farneback`。包内 mstd 是 4.9 旧解析支路，不是当前候选。无需重跑它才能评分。没有把未经现项目验证的 WAFT、BEV 或 V1MT 另行改造。

## 回传与评分

按每个 full 最后打印的 RETURN 复制完整的成功目录，保留目录名，放进本地 code/exports。命名为 时间戳__road180_bench_模型名_full__v01。至少保留 artifact.json、checksums.json、config.json、summary.json、continuous.csv 和随附的其他原生结果。不要混入 smoke、failed 或同一模型的重复运行。同一模型有多次完成时明确选择一次。

本地 PowerShell 在 code 运行。以下示例会检查每个模型恰好有一份已完成的返回。第二批完成后在列表中加入 'hybrid','color','mapanything' 再统一评分。

```powershell
$models = @('ufm','sea_raft_m','dpflow','farneback')
$folders = foreach ($name in $models) {
    $found = @(Get-ChildItem -Path "exports/*__road180_bench_${name}_full__v01" -Directory | Where-Object {
        (Test-Path "$($_.FullName)/artifact.json") -and
        ((Get-Content "$($_.FullName)/artifact.json" -Raw | ConvertFrom-Json).status -eq 'completed')
    })
    if ($found.Count -ne 1) { throw "请明确选择 $name 的一个完成目录" }
    $found[0].FullName
}
& 'C:/Users/Daxl/AppData/Local/Programs/Python/Python312/python.exe' -B tools/review_bench_4106.py @folders
```

评分器自动加入原候选、运动能量、完整竞争及本地 LK，重算 road090 旧结果。summary.csv 的 native 报各自覆盖，common 限同一道路所有纳入模型共同有效的中心。增加 Open3D 后交集会改变。left8 是事后选取的 8 个薄弱点，不做总体排名依据。centers.csv 保留完整逐帧读出。不得按命令输出目录的时间戳猜测模型优劣。

## 验证范围

包从 4.9 历史推理文件构建，先逐个匹配原运行脚本和模型文件哈希，再绑定 road180 路径、校验值与独立结果前缀。推理和求解算法不变。已做本地语法、入口、MapAnything 图像对齐及 CPU 路径检查。服务器 conda、GPU、权重是否仍在需由 check 确认。
