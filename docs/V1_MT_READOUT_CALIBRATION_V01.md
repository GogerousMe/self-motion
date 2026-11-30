# 独立V1→MT读出校准：实现与执行v01

## 已完成与当前结果

已实现三个源码文件，提供prepare、extract、fit、evaluate四个阶段，以及run一键串联。数据、特征、拟合和评分均使用原生文件校验与独立的场景种子分组。拟合不使用旧投影矩阵，不用MSTd航向作为标签；旧矩阵只在模型冻结后的评分中加载。

本机完成32×32小样本端到端运行，包含178个条件、4,272输入帧、17,088个特征样本；测试集包含6,144个运动样本和576个静止样本。验证集选出的候选为空间5×5、ridge=0.0001，运动门控来自验证集静止证据的95%分位。

| 连续读出 | 有效局部方向MAE | 运动覆盖率 | 静止误报 |
|---|---:|---:|---:|
| 新独立读出 | 16.91° | 99.67% | 3.65% |
| 旧矩阵、同一特征支持、原门控 | 21.97° | 50.15% | 0.00% |

上表有效样本集合不同。在共同有效的3,079个运动样本上，新／旧MAE为21.69°／21.95°，差距很小。当前改善主要是覆盖率和正确且有效的样本比例，不能声称方向精度已全面改善。新读出正确且有效比例为71.79%，旧矩阵为30.13%。静止误报也有增加。

仍有17/70个测试条件未达冻结目标，其中16个运动条件和1个静止条件。小样本只验证流程、给出初步证据，不作为正式模型验收。未运行完整80×80训练，也未验收脉冲MT、MSTd航向或相机速度。

五项针对性测试通过：中间角度的八方向展开、训练缩放折入原始权重、测试标签不影响选择与门控、零预测作为拒绝、物理平移/静止渲染和DAT校验、Torch CPU与NumPy特征分支一致性。这些内容合并在五个测试方法中。CUDA需要在服务器验证，本机没有静默CPU回退。

小样本运行：`experiments/scratch/20261119_130759_282__v1mt_readout_run__py_rate_cpu__r01`。

## 源码同步清单

必须同步这三个文件到服务器相同相对路径：

```text
src/mstd/learned_readout.py
src/mstd/readout_calibration.py
tools/calibrate_v1mt_readout.py
```

建议同时同步：

```text
tests/test_independent_readout.py
docs/V1_MT_READOUT_CALIBRATION_V01.md
```

它们依赖服务器已有的mstd源码及tools/run_mt_spatial_controls.py。保留现有mstd环境：NumPy与可用的Torch CUDA；使用下面--no-preview命令不需要额外视频依赖。预览生成使用Pillow和ffmpeg。本机已生成H.264 MP4，未生成AVI。

## 推荐服务器命令：无需上传新DAT

脚本自动生成相同协议的新套件，自动处理所有条件和V1复位，无需手工逐个输入504个文件。

```bash
conda activate mstd
cd /data/workspace/WYQ/mstd/code

python tools/calibrate_v1mt_readout.py run \
  --profile full --backend torch --device cuda --no-preview --plan-only

python tools/calibrate_v1mt_readout.py run \
  --profile full --backend torch --device cuda --no-preview
```

V1特征抽取使用CUDA，线性权重拟合和评分使用NumPy CPU；这两者会分别记录。--plan-only不创建文件。运行会打印刺激生成和特征抽取进度，CUDA不可用时直接报错。

## 也可以上传本机已生成的完整套件

本机目录：`input/stimuli/texture/v1mt_readout_full__80x80__f000040__dt50ms__v01__t20261119_131025_705`。

其中504个条件，每条件40帧，前20帧预热；80×80灰度VisualStimulus DAT、50 ms/帧。包括纹理／随机点、0.0625至1像素/帧、八方向及15°/30°偏移的中间方向、静止／对比度变化／亮度变化。训练种子101和102，验证201，测试301，按整个场景隔离。

`preview/stimuli.mp4`为22个代表条件的输入预览，覆盖两类刺激的八方向及静止控制，20 fps、880帧、44秒，H.264。manifest、每个.dat.json、truth.jsonl和masks.npz必须一起保留，不要只上传DAT。

若上传整个套件到服务器input/stimuli/texture的相同位置，可跳过生成，使用：

```bash
python tools/calibrate_v1mt_readout.py run \
  --manifest input/stimuli/texture/v1mt_readout_full__80x80__f000040__dt50ms__v01__t20261119_131025_705/manifest.json \
  --backend torch --device cuda
```

## 输出与返回文件

完整流程输出自动命名为：

```text
experiments/validation/<北京时间>__v1mt_readout_run__py_rate_cuda__r01/
  artifact.json
  source_snapshot/
  features/metadata.json
  features/x_r0.f32
  features/x_r2.f32
  features/targets.f32
  features/case_ids.i32
  features/frame_xy_center.i32
  fit/readout.json
  fit/selection.json
  evaluation/REPORT.md
  evaluation/report.json
  evaluation/test_predictions.npz
```

优先看evaluation/REPORT.md；report.json包含每个方向、速度、纹理及静止条件的分组、失败条件和共同有效样本对比。模型的选择、阈值标定只使用训练和验证集，readout.json在测试评分之前保存并固定哈希。

请复制完整运行目录回来；特征可供后续定位，不必保存每一帧完整V1大数组。每次运行创建新目录，禁止覆盖旧结果。中途失败的目录有failed状态和错误信息；已完成的extract、fit可以通过分阶段入口复用。

```bash
# 按已有输出实际路径替换占位值
python tools/calibrate_v1mt_readout.py fit --features <运行目录>/features
python tools/calibrate_v1mt_readout.py evaluate \
  --features <运行目录>/features --readout <拟合目录>/fit/readout.json
```

## 解释与验收边界

新读出预测的是无量纲局部方向证据v_hat，再展开八方向非负活动；不是神经元Hz或速度。八方向合成得到2*v_hat，门控应用于展开前的v_hat模长，不能直接在合成后沿用同一数值阈值。

特征帧f的可用时间为(f+1)*50 ms，V1固定时间中心对应f-4。采样支持掩码取该时间中心；首轮恒定运动方向标签与此对齐，未读取未来图像，也未根据测试误差平移标签。

旧矩阵对比采用相同的V1空间支持，属于连续方向读出对照；它不等于原脉冲MT加读出后池化的完整运行。两个旧矩阵门控分别为原规则，以及采用同一验证集静止分位规则；测试误报不保证恰好相等。

正式full要求每个保留条件达到局部MAE≤22.5°且覆盖率≥95%，静止误报≤5%。不能只看总平均。若失败，JSON仍保留失败条件，artifact状态completed表示实验执行完成，不表示模型通过。

完整方向验收后，才继续独立0°/±7°图像的航向复核和脉冲MT映射。现有模型默认入口未接入该候选权重；本轮交付的是独立连续校准基线。
