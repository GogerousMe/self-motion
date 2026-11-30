# AirSim服务器连接检查 v01

2026-11-25。服务器Ubuntu20；Blocks v1.8.1已由用户通过MobaXterm打开。
本工具只读相机图像、深度和API状态，不移动或暂停相机，不运行模型，不生成实验数据或修改registry。
连接检查成功不等于时间同步、内参、局部真值或模型精度已经验收。

## 文件位置

本机仓库脚本：`tools/check_airsim_connection.py`。
将它复制到服务器`/data/workspace/WYQ/mstd/code/tools/check_airsim_connection.py`。
脚本独立运行，无需同步其他Python源码，也无需在采集环境安装MSTD项目或PyTorch。
本说明可同步至服务器同项目`docs/AIRSIM_SETUP_V01.md`。

现有场景程序与配置保留在项目外：

```text
/data/workspace/WYQ/airSim/blocks_v181/LinuxBlocks1.8.1/LinuxNoEditor/Blocks.sh
/data/workspace/WYQ/airSim/cv_settings_v01.json
```

## 一次性准备采集环境

服务器已有Conda。新建独立环境，保留原mstd环境；如airsim_capture已存在，直接激活并检查依赖。

```bash
conda create -n airsim_capture python=3.10 pip -y
conda activate airsim_capture
python -m pip install wheel "numpy<2" msgpack-rpc-python "opencv-contrib-python<4.12"
python -m pip install --no-build-isolation airsim==1.8.1
```

依赖安装是部署操作，当前未在服务器代执行或验收。若报错，保留报错后处理，不修改原mstd环境。

## 启动场景

保留当前能正常显示场景的MobaXterm会话及其X server。新启动时在支持显示的会话执行：

```bash
cd /data/workspace/WYQ/airSim/blocks_v181/LinuxBlocks1.8.1/LinuxNoEditor
./Blocks.sh -settings="/data/workspace/WYQ/airSim/cv_settings_v01.json" -ResX=640 -ResY=480 -windowed
```

窗口应提示加载指定settings文件，显示ComputerVision相机。场景程序不需要激活Conda。

## 执行检查

保持场景运行，在服务器另一个终端（VS Code SSH也可以）执行：

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code
python tools/check_airsim_connection.py
```

默认连接服务器自身`127.0.0.1:41451`，相机`0`，预期宽80、高80；通过`--help`查看可选参数。
脚本采用15秒RPC超时（每次请求），输出PNG解码检查、深度数量/范围、两响应实际位姿及原始时间戳。
默认不要求两时间戳逐位相等，不将单次读取当成同步保证；极远深度也不能自动当作有效表面真值。

成功：退出码0，JSON中`status=connection_and_image_read_ok`。
失败：退出码1；缺依赖：退出码2；参数错误由argparse报告。
输出可直接复制回会话，不需要将其写成正式实验。

## 后续边界

本脚本不生成DAT、视频或轨迹，也不提供局部运动真值。后续采集工具须另行实现固定姿态轨迹、同步核查、重投影与遮挡处理。
正式生成数据时先查两个registry，创建全新ID并保存artifact、输入哈希与时间/坐标约定，遵守`FILE_ORGANIZATION.md`。

## 小范围采集校验脚本

新增独立脚本`tools/validate_airsim_capture.py`，只需复制这一份脚本到服务器同名位置。
不依赖MSTD运行库，仍使用已安装的airsim_capture环境。它不运行模型，不生成DAT。

默认原位采集3帧，再从同一起点沿相机右偏7°采集6帧，步长2厘米，总位移10厘米，姿态固定。
仅适用于ComputerVision模式；运行期间不要手动移动相机。保持MobaXterm场景及X server打开。
这里使用直接位姿设置、忽略碰撞，属于短距离采集检查，不是物理车辆行驶仿真。
可捕获的异常或Ctrl+C会尝试恢复原载体位姿与原暂停状态；强制杀进程或关闭场景无法保证恢复。

先查计划（不连接AirSim、不创建输出）：

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code
python tools/validate_airsim_capture.py --settings /data/workspace/WYQ/airSim/cv_settings_v01.json --plan-only
```

实际采集：

```bash
python tools/validate_airsim_capture.py --settings /data/workspace/WYQ/airSim/cv_settings_v01.json
```

全新输出目录自动创建为`experiments/validation/<北京时间含微秒>__airsim_capture_qa_80x80_f000009__airsim_rpc__r01/`。
完成或失败均保留目录，并向experiments/registry.csv追加对应状态，保存artifact及文件校验值。
这是采集夹具，没有生成模型刺激，故不向input/registry.csv新增DAT条目。两个registry会在运行前读取。

重要产物：

- `plan.json`、`settings_snapshot.json`、`camera_info.json`：命令参数、配置哈希、返回视场/原始投影矩阵、暂定内参。
- `frames/f000000/scene.png`、`depth_planar_m.npy`、`metadata.json`：原始PNG、以米计的深度，以及各自实际位姿/时间戳。
- `frames.jsonl`：帧序、目标位姿、实际位姿误差。运动序列时间0..0.25秒，协议间隔50ms；对应名义速度0.4m/s，不是3m/s。
- `summary.json`：静态图像变化、时间戳差、两响应位姿差、局部重投影与图像残差。
- `reprojection_*.npz`：相邻采集帧的几何位移诊断、候选可见掩码与光度评分掩码，不是已认证光流真值。
- `contact_sheet.png`：9帧预览拼图；`restore.json`：恢复检查；`completion.json`：采集是否完成。

当前脚本修订为`cv_pause_settle_v02`（写入plan.json）。每次设置位姿后恢复运行、等待0.15秒墙钟时间、暂停，再预读两次、保存一次。
等待可用`--settle-s`调整，仅帮助刷新渲染；不是确定帧数推进、采样间隔或同步保证。
保留各自返回的时间戳，不要求数值相同，不将渲染推进或RPC耗时当作50ms真实曝光间隔。
此方案用于静态场景、离线轨迹采样；不证明动态物体或真实曝光同步。
暂定内参由配置的Scene/Depth共同Capture FOV推导，中心采用(W−1)/2、(H−1)/2；
原始投影矩阵和主相机返回FOV同时保存，尚需用渲染几何核验像素中心、朝向和内参。
深度评分默认限定0.2–50米，下一帧深度近邻比较采用max(3厘米,2%深度)容差；边缘再排除。
这些仅是预先固定的诊断设置，不能等同完整遮挡真值或根据残差挑选模型输出。
光度残差只报告，不自动给出通过标记；实际相机目标位置偏差>1毫米或姿态偏差>0.05°会停止并保留失败证据。

本机数学/模拟异常测试命令（无需启动AirSim，但需NumPy）：

```bash
python -m unittest discover -s tests -p test_airsim_capture_qa.py -v
```

服务器实际采集完成后，将`summary.json`、`restore.json`和`contact_sheet.png`发回检查，再决定是否扩展到长序列或正式刺激。

本机验证：6项离线测试通过，包括静止/侧移/旋转相机前进的重投影、深度排除、完整9帧模拟采集与原生文件加载、异常和Ctrl+C恢复。
测试使用模拟API，不代表已在服务器完成真实AirSim采集或几何验收。

### 2026-11-25 ComputerVision帧推进兼容修复

首个服务器运行`20261125_192942_547801__airsim_capture_qa_80x80_f000009__airsim_rpc__r01`在`simContinueForFrames`抛RPCError，未完成采集；保留原failed目录及restore.json。
v1.8.1的ComputerVision模式继承SimModeBase，未实现continueForFrames或continueForTime，两者均会抛异常，不能互相替换作为修复。
更新脚本后执行相同命令，会创建新目录，不改变旧证据；无需重装Python依赖。
新增测试使模拟API遇到帧/时间推进时直接失败，检查新流程不调用这些接口，并检查渲染等待被Ctrl+C中断后仍重新暂停。
修复后7项离线测试通过；真实场景采集仍待用户执行。

依据：[SimModeBase未实现的推进接口](https://github.com/microsoft/AirSim/blob/v1.8.1/Unreal/Plugins/AirSim/Source/SimMode/SimModeBase.cpp)、[ComputerVision实现](https://github.com/microsoft/AirSim/blob/v1.8.1/Unreal/Plugins/AirSim/Source/Vehicles/ComputerVision/SimModeComputerVision.cpp)。

## MP4预览导出

脚本`tools/render_airsim_preview.py`可独立上传至服务器同名位置。它只读取已采集的原始PNG及帧清单，
不需要启动Blocks，不连接AirSim，不改变原图、深度或采集目录。
使用既有airsim_capture环境即可（NumPy/OpenCV）；系统有ffmpeg时生成H.264，无ffmpeg时使用OpenCV MPEG-4编码。

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code
python tools/render_airsim_preview.py \
  --run experiments/validation/20261125_193512_870465__airsim_capture_qa_80x80_f000009__airsim_rpc__r01
```

后续采集只需把`--run`改为新采集目录。每次在`outputs/visualizations/airsim/<采集ID>/capture_preview__vNN/`
新建版本，不覆盖旧视频，并登记experiments/registry.csv及artifact；若复制回本机的父采集还未索引，则补充已有父采集索引，不修改原artifact。

- `sequence_preview.mp4`：按计划中名义序列间隔播放，所有源帧各一次，含静态检查帧；不是按实际采集耗时播放。
- `slow_preview.mp4`：默认每张图重复10个视频帧，整段重复3遍，无运动插值。本次9帧、50ms协议对应13.5秒慢放。
- 默认80×80原图用最近邻放大8倍，上下另加英文标注；放大不增加图像细节。
- `video_config.json`保存编码、源帧哈希、显示参数与解码核对；两个`*_frame_map.csv`将每个视频帧映射到原帧号及时间戳。
- 两份MP4均逐帧解码核对数量、尺寸与帧率，失败保留输出并标failed。
- 播放速度、静止/平移阶段、平移航向及位移显示在画面上，视频仅用于观察，不作为模型输入或运动真值。

可通过`--slow-hold 20 --repeats 2`进一步调整慢放；改变显示参数会生成新版本。
服务器导出时复制整个预览目录即可，至少保留MP4与video_config.json。

本机已用本次真实9帧生成v01：H.264，sequence_preview解码9帧/0.45秒，slow_preview解码270帧/13.5秒，
均20fps、640×796；静止和移动末帧的解码图已检查。

## AirSimNH道路场景启动

服务器已下载Linux版`/data/workspace/WYQ/airSim/AirSimNH.zip`。在服务器解压到独立目录，不覆盖Blocks：

```bash
cd /data/workspace/WYQ/airSim
unzip -n AirSimNH.zip -d airsimnh_v181
```

同步两个项目文件到服务器同名相对位置：

- `configs/airsim/airsimnh_road_capture_v01.json`
- `tools/launch_airsimnh.py`

先关闭旧Blocks窗口以释放41451端口，再在支持X显示的MobaXterm服务器终端执行：

```bash
cd /data/workspace/WYQ/mstd/code
python3 tools/launch_airsimnh.py --environment /data/workspace/WYQ/airSim/airsimnh_v181
```

启动脚本仅依赖标准库，自动寻找唯一AirSimNH.sh、校验配置和DISPLAY、检查端口占用，调用场景自带bash启动脚本；
不设置相机位置、姿态或高度，不生成实验数据，不要求新装依赖。保留该MobaXterm会话和X server。
若压缩包的启动文件名称不同，它会列出发现的shell脚本并停止，按实际目录调整后再执行。
可先用`--dry-run`仅打印启动信息，不连接端口或执行程序。

配置使用Scene/DepthPlanar共同640×192、82°capture FOV，关闭Scene运动模糊，曝光亮度上下限固定0.64。
这些是首轮采集设计，曝光/材质/阴影仍需在实际场景检查；不保证消除AA或渲染时序波动。
窗口960×540与采集分辨率分别设置。初始位置是地图默认位置，尚不代表距路面1.6米或可用路线。
82°仅近似现有KITTI04水平视场，不能把KITTI内参直接填入仿真刺激。

保持新场景运行，在VS Code SSH终端检查：

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code
python tools/check_airsim_connection.py --width 640 --height 192
```

先发场景截图与连接检查输出，确认实际地图后再制作路线勘察、路面高度核查与长序列采集工具。
旧`validate_airsim_capture.py`仍是默认10厘米/9帧校验，不可通过直接取消上限当成道路长序列采集工具。
当前没有填入未经核验的道路坐标、车载高度、非零航向长序列或泛化通过结论。

本机已检查JSON参数、启动脚本语法及模拟解压目录下dry-run；实际Linux渲染启动待服务器执行。

## AirSimNH原地道路勘察

新增`tools/survey_airsim_road.py`。依赖同目录已部署的`validate_airsim_capture.py`（含`settle_render`），
以及既有airsim_capture环境；无需重装。同步新脚本，保持AirSimNH运行后执行：

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code
python tools/survey_airsim_road.py
```

默认读取项目`configs/airsim/airsimnh_road_capture_v01.json`。相机0、640×192、端口41451，
原位下视取中央4×4深度中位数作为下方表面高度估计，再将载体垂直调整至该表面上方1.6米；
重新下视验证高度误差≤5厘米，再拍0/90/180/270度四个水平朝向。没有前向移动，不运行模型，不生成DAT。
四个朝向是道路候选观察方向，不是四种平移航向。相机高度只在起点位置核查，沿路坡度、碰撞和语义路面尚未验证。
下方表面可能是路缘/物体，需检查下视预览；中央深度不足或变化过大、调整高度超过3米、返回位姿不符会保留失败并停止。
自动恢复原载体位姿、相机挂载位置/姿态与原暂停状态；可捕获异常也执行恢复，强制结束进程无法保证恢复。

全新输出在`experiments/validation/<北京时间>__airsimnh_road_survey__airsim_rpc__r01/`，
保存plan/settings与源码快照、7张原始PNG/深度/各自实际位姿和时间戳、原始状态、四候选位置姿态、summary和restore，登记registry/artifact/checksums。
没有生成刺激，所以不新增input/registry条目。预览为`contact_sheet.png`，输出不是视频序列，不应用序列预览脚本混成运动视频。

`summary.json`的projection_check同时记录getCameraInfo返回FOV与Scene投影矩阵的尺度诊断。
v1.8.1的getCameraInfo中fov来自主相机FieldOfView，proj_mat来自Scene捕获组件；两者不同不直接表示配置加载失败。
投影尺度计算只适用于已知FRD矩阵结构，主点、坐标符号和深度映射仍需后续重投影核验。

执行完成后先查看`contact_sheet.png`、`summary.json`、`restore.json`，人工确认当前位置下方是路面、车载视角和道路候选方向，
再规划短路径探查和100帧/多航向正式采集。当前道路坐标不凭截图推断。
本机3项离线测试通过（含完整模拟采集与失败恢复），服务器真实勘察待用户运行。

参考：[v1.8.1相机Info/挂载位姿实现](https://github.com/microsoft/AirSim/blob/v1.8.1/Unreal/Plugins/AirSim/Source/PIPCamera.cpp)。

## 多高度静态视角对比

更新`tools/survey_airsim_road.py`，保留原单高度命令，新增互斥参数`--heights-m`。
保持AirSimNH在相同地图/起点，不手动移动相机，执行：

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code
python tools/survey_airsim_road.py --heights-m 1.6 1.8 2.0 2.2 2.5
```

各高度都会重新测量下方表面、验证高度、采集相同的四个水平朝向，并恢复初始载体/相机/暂停状态。
批次核对基准位置与姿态（1毫米/0.05°）、下方表面参考（2厘米）、投影矩阵（1e-6）是否保持一致；不符合则停止。
高度范围1–2.5米，最多8个且不得重复；按升序排布，参数是相对测得表面的高度，不是世界Z。
配置中曝光范围、视场、画幅不变，俯仰与横滚均0。高度是观察选项，不自动等同KITTI安装高度或数据域。

输出至全新`experiments/validation/<时间>__airsimnh_height_compare__airsim_rpc__r01/`：

- `height_comparison.png`：每行一个高度、四列对应相同的0/90/180/270°朝向，标注目标与测得高度。
- `height_forward_comparison.png`：只比较0°朝向，保留640×192画面，自上而下高度增加。
- `h00_1p60m/`等子目录：完整原图、深度、位姿、summary、restore及每高度勘察拼图。
- 根目录`summary.json`与`height_results.json`：所有高度的测量与候选姿态；`restore.json`聚合恢复结果。
- 若批次中断，`last_scene_restore_ok`单独表示最后一次恢复；根`ok`同时要求所有高度完成并恢复。

这是静态取景对比，不作运动视频，也不运行模型。查看保存的PNG：现场窗口在脚本结束后会恢复原始低位视点。
用户返回的`20261125_205711_423427__airsimnh_road_survey__airsim_rpc__r01`核查：
初始下方表面距离0.199951米，升高后1.599609米，恢复无误；投影尺度对应Scene水平FOV约82.000004°。
因此现场窗口约0.2米与已存1.6米画面应分开辨认，原目录29个文件哈希已复核，未修改。
选定高度后再固定长序列协议；如要比较俯仰或视场，应单独设实验，不混入本轮高度比较。
5项离线测试通过，包含五档对比布局、帧来源与高度排序、批次失败恢复状态及原单高度回归；多高度真实采集待服务器执行。

## 1.6米/180度道路基线与航向序列

核查高度对比`20261125_222213_410350__airsimnh_height_compare__airsim_rpc__r01`：134个文件哈希一致，五档实测约1.5996/1.7998/2/2.1992/2.5米，五次恢复均正常。
首轮选1.6米（沿用已有高度基线，未按模型效果选参），180度作为直路候选，90度作为后续不同道路结构候选。
画面不能证明整条路线平坦/无障碍；1.8与2.0米保留作后续高度泛化条件，不用静态画面宣称某高度模型精度最好。

新增配置`configs/airsim/airsimnh_road180_heading_v01.json`与入口`tools/collect_airsim_heading.py`。
入口复用既有`survey_airsim_road.py`与`validate_airsim_capture.py`；自动MP4使用更新的`render_airsim_preview.py`。
保持这次高度对比整个目录在服务器原路径，并同步新配置、新入口和更新的预览脚本；不重新训练、不更改模型。

先查看采集计划，再探查路线：

```bash
conda activate airsim_capture
cd /data/workspace/WYQ/mstd/code
python tools/collect_airsim_heading.py --mode probe --plan-only
python tools/collect_airsim_heading.py --mode probe
```

从已存1.6米起点沿世界180°（NED负X方向）抽样11个位置，覆盖0–30.888米。
每处分别下视测表面与水平前视，保存PNG、深度、实际位姿和时间戳。
相机世界Z保持不变；测得距下方表面偏离1.6米超过0.1米时，`geometric_flatness_passed=false`。
这里只是离散的几何平坦性检查，未用语义识别路面，不保证样点之间不存在薄障碍或弯道。
输出`experiments/validation/<时间>__airsimnh_road180_probe__airsim_rpc__r01/`，先查看
`route_contact_sheet.png`、`summary.json`和`restore.json`，确认路段再采集。
几何失败不自动改高度跟随路面，否则会引入垂直运动；应另选路线或升版本重新规划。

路线合适且几何检查通过后（以下路径必须换成实际probe目录）：

```bash
python tools/collect_airsim_heading.py --mode capture \
  --probe-run experiments/validation/<实际probe运行ID>
```

输出`experiments/validation/<时间>__airsimnh_road180_capture__airsim_rpc__r01/`。
协议：五个平移航向−15/−7/0/+7/+15°，各100帧；另一个0°视向的100帧静止对照，总600帧。
并非每个视向都已有静止对照，扩展可在独立版本配置中增加。
相机始终在同一路径前进，世界观察方向为`180°−平移航向`，即195/187/180/173/165°，每段内固定。
速度3m/s、序列间隔104ms、相邻位移0.312米、最后一帧位移30.888米；名义播放时长10.4秒，采样时刻0..10.296秒。
前20帧预热，后80帧待评分。640×192原图供后续同源缩小160×48/320×96；本入口尚不生成DAT、不运行模型、不认证局部光流真值。

每个`heading_m015`等子目录保存`frames/f000000/scene.png`、`depth_planar_m.npy`、metadata、frames.jsonl、
plan、artifact、completion、checksums与`heading_truth.json`。
航向真值来自相邻实际Scene位姿，第一帧前向区间、最后一帧后向区间；静止方向为null，不伪造0°运动真值。
速度按赋予的序列时间计算并明确标nominal；逐响应原始时间戳单独保留，采集墙钟时间不是104ms。
各帧核对图像与深度实际位置/姿态是否吻合目标（1毫米、0.05°）。
脚本结束/可捕获异常后恢复原载体、挂载相机和暂停状态；失败保留部分原始数据，不覆盖旧实验。

采集成功并恢复现场后自动调用预览脚本，生成各条件正常播放MP4及2倍慢放MP4（不插帧），输出在
`outputs/visualizations/airsim/<条件artifact ID>/capture_preview__vNN/`，终端逐个打印路径。
新增`--no-preview`可仅采原始帧；若只是视频导出失败，不必重采图像，直接用预览脚本对已complete的条件目录导出。
顶层与各条件registry/artifact分别登记；原始夹具不是正式模型刺激，不新增input/registry DAT条目。

3项新离线测试通过：五航向符号/共同道路轨迹、探查几何通过和失败、完整模拟序列与错误恢复。
实际配置plan-only检查通过；服务器道路探查与长序列真实采集待执行。

## 已制作的两套模型DAT

源采集：`experiments/validation/20261126_125542_971790__airsimnh_road180_capture__airsim_rpc__r01/`。
2026-11-26从原始PNG制作，未从MP4解码输入、不覆盖或改写源采集；源1836项校验值一致。
两套包位于：

```text
input/stimuli/selfmotion/airsimnh_road180__160x48__f000100__dt104ms__gray_resize__v01/
input/stimuli/selfmotion/airsimnh_road180__320x96__f000100__dt104ms__gray_resize__v01/
```

每套包含6个DAT：`heading_m015.dat`、`heading_m007.dat`、`heading_p000.dat`、
`heading_p007.dat`、`heading_p015.dat`、`static_p000.dat`，每个100帧、灰度uint8、type5 MOVIE_STIM、104ms名义序列间隔。
完整100帧输入，不在转换时删去预热；评分预登记20–99帧。静止相机原画面变化保留，不伪造完全不变的图像。

按与现有KITTI制备相同的`Pillow convert L`后`LANCZOS`缩放；不裁剪/补边/插帧，保持640:192画幅比例。
两尺寸来自同一批图像，可比较尺寸影响，不能把它们计为独立场景。
从实际Scene投影尺度推导，使用中心像素约定(cx,cy)=((W−1)/2,(H−1)/2)，随缩放保持`u_new=(u_old+0.5)*scale−0.5`：

| 网格 | fx=fy | cx | cy |
|---|---:|---:|---:|
| 160×48 | 92.029466629 | 79.5 | 23.5 |
| 320×96 | 184.058933258 | 159.5 | 47.5 |

这是真实记录的仿真采集投影与显式中心约定，不是复制KITTI内参；局部重投影/动态表面校准仍未通过独立验收。
每套`intrinsics.json`仅含模型需要的四个参数；`calibration.json`保留来源与限度。
各DAT有同名`.dat.json`，保存刺激ID、SHA256、帧率来源与评分协议；
`*_frame_map.csv`关联源PNG、每帧像素哈希、源Scene/Depth时间戳、原始深度文件位置；
`*_source_frames.jsonl`保留原生位姿元数据；`*_truth.jsonl`提供离线航向评分，静止航向为null。
原始深度不重复复制到两套包中；仅做模型推理和航向评分可直接使用整套包，局部GT分析仍需原采集数据。
`manifest.json`给出条件清单，`verification.json`保存完整文件哈希；`preview/inputs_contact_sheet.png`用于查看实际灰度输入。

原生加载器已逐帧核对12个DAT/1200帧及文件大小，每套6个刺激已登记input/registry，套件和制备审计已登记experiments/registry。
制备审计：`experiments/validation/20261126_142245_846597__airsimnh_dat_preparation__image_cpu__r01/`。
12个返回的MP4均核对源哈希、视频哈希与完整解码帧数（正常100帧10.4秒，慢放200帧20.8秒）；MP4未用于制作DAT。
没有运行或训练V1/MT/MSTd，不将输入制作完成写成模型通过。

复用转换脚本（服务器已有DAT时无需重复生成）：

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code
python tools/prepare_airsim_heading_stimuli.py \
  --capture experiments/validation/20261126_125542_971790__airsimnh_road180_capture__airsim_rpc__r01 \
  --plan-only
```

实际生成去掉`--plan-only`；目标包存在会拒绝覆盖。确需新转换版本时显式加`--version 2`，新版本重新登记。
依赖项目src、NumPy、Pillow>=9.1；不需要AirSim、OpenCV、Torch或启动场景。
3项新增测试通过：投影结构/缩放射线保持、RGB灰度与帧序/拒绝覆盖/原生DAT加载、静止GT null和画面变化保留。

向服务器同步时复制两个完整刺激包，保留内部固定文件名；模型运行必须显式使用该包的intrinsics.json及`--frame-ms 104`。
本轮范围仅一条道路、一个速度和高度，后续仍需其他道路/高度/速度及真实KITTI回归。

## 官方参考资料

- [v1.8.1客户端接口](https://github.com/microsoft/AirSim/blob/v1.8.1/PythonClient/airsim/client.py)
- [v1.8.1依赖定义](https://github.com/microsoft/AirSim/blob/v1.8.1/PythonClient/setup.py)
- [图像与ComputerVision接口](https://microsoft.github.io/AirSim/image_apis/)
