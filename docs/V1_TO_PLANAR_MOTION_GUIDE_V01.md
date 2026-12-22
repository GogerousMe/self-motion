# 从 V1 响应到偏航角速度 ω 与前进线速度 Vz：通俗原理与计算全流程 V01

本文用尽量**直白、少晦涩术语**的方式，把当前平面自运动估计的完整链路讲清楚：
**连续图像 → V1 的 28 个通道 → 32 个点的局部画面速度 $(u, v)$ 与质量分 $q$ → 结合深度反推相机偏航角速度 $\omega$ 与前进线速度 $V_z$**。

文末附有**各环节对应的经典理论/论文清单**与**项目源码对照表**，方便直接用于理解、汇报或撰写论文方法章节。

---

## 一、先看全貌：数据是怎么一步步走下来的？

```text
连续 9 帧灰度图像
   │
   ▼  【第 1 步】冻结的 MotionEnergy V1（时空滤波）             ┐
全图每个像素得到 28 个非负时空能量响应                           │
   │                                                           │
   ▼  【第 2 步】取 4×8 = 32 个网格点（每点含 3×3 邻域）         │  前 4 步纯靠灰度图
32 × 9 × 28 的局部响应块                                        │  完全不用深度信息
   │                                                           │
   ▼  【第 3 步】导向矩阵反解（RateConstraints.recover）         │
每个像素恢复出 10 个带符号的三阶时空导数                         │
   │                                                           │
   ▼  【第 4 步】光流亮度恒定约束 + 3×3 最小二乘（local_measurement）┘
算出 32 个点在画面里的水平速度 u、垂直速度 v，以及局部质量分 q
   │
   │    ◀─────── 深度信息 Z 在这里才正式介入！
   ▼  【第 5 步】结合相机内参 + 深度 Z + 7 轮自动降权求解（planar_motion_v01）
同时解出：偏航角速度 ω (°/s)  与  前进线速度 Vz (m/s)
```

> **先记住一个最核心的坐标系区别**：
> * **$(u, v)$ 是在“图像画面”里的速度**：衡量画面上的像素点往右跑了多少、往下跑了多少（单位：像素/帧 或 像素/秒），也就是经典视觉里说的**光流（Optical Flow）**。
> * **$(\omega, V_x, V_z)$ 是在“相机坐标系”里的 3D 运动**：衡量相机自身往右转多快（$\omega$，°/s）、往右横移多快（$V_x$，m/s）、往前开多快（$V_z$，m/s）。
> * 当前整套计算都在**相机坐标系**下完成，还没有转换到世界坐标系。

---

## 二、为什么是 32 个点？换分辨率了还取 32 个点吗？

### 1. 为什么选 4×8 = 32 个点？
这不是某个数学定理硬规定的，而是结合**画面形状、边缘留白、感受野和算力**选出来的实用网格（源码见 [neural_yaw_local_field_check_v01.py](../tools/prototypes/neural_yaw_local_field_check_v01.py)）：

* **匹配宽屏比例**：主分析画幅是 **160×48**（宽高比约 10∶3），所以取 **4 行 × 8 列 = 32 个点**，均匀覆盖上下左右、近景和远景：
  * 纵向 4 行：`y = 10, 19, 28, 37`
  * 横向 8 列：`x = 12, 31, 51, 70, 89, 108, 128, 147`
* **主动避开图像四边**：上下左右各留出约 10–12 像素边距，避开 V1 时空卷积在画面边缘补零带来的失真。
* **省算力且不丢信息**：
  * 每个点实际上还会拉取周围 **3×3 邻域**（步长 2 像素，即 `dx, dy ∈ {-2, 0, +2}`），一共已经用到了 `32 × 9 = 288` 个像素位置的 V1 响应；
  * 后面只需要解 3 个未知数 $(\omega, V_x, V_z)$，32 个点能提供 **64 条方程**，足够做投票和剔除离群点；而相邻 1 个像素的 V1 响应几乎重叠，全图 7,680 个像素全算既重复又慢。

### 2. 如果输入图像分辨率变了，也是取 32 个点吗？
* **在当前原型代码里：是的，目前写死了 32 个点**（[planar_motion_v01.py](../tools/prototypes/planar_motion_v01.py) 会检查输入维度为 `(N, 32, 2)`）。
  * 例如 AirSim 原图是 **640×192**，会先统一缩放到 **160×48** 再取这 32 个点；
  * 做半尺度 **80×24** 实验时，也是把这同一个 32 个点的坐标除以 2 去采样，算完局部速度后再乘 2 还原到 160×48 的像素尺度（源码见 [score_cadence_v1_v01.py](../tools/score_cadence_v1_v01.py)）。
* **在算法原理上：并不要求必须是 32 个点**。如果未来直接在 320×96 等其他分辨率上跑 V1，可以按同样原则重新布网（仍取 32 点或更多点均可），但**必须同步更新采样坐标 `xy` 和对应分辨率下的相机内参 $(f_x, f_y, c_x, c_y)$**，不能把 160×48 的坐标直接套到别的分辨率上。

---

## 三、怎么从 V1 的 28 个通道，算出每个点的水平速度 $u$ 和垂直速度 $v$？

很多人容易把 V1 的 28 个通道当成“黑盒特征”，其实它们背后有非常规整的数学结构。代码把“28 个通道 → $(u, v)$”拆成两步：

### 第 1 步：把 28 个非负能量通道，反解回 10 个“三阶时空导数”
* 我们的 MotionEnergy V1（[v1.py](../src/mstd/v1.py)）底层是用 **三阶高斯时空导数可操纵滤波器（Steerable Filter）** 构造的。
* 对图像亮度 $I(x, y, t)$ 在空间 $(x, y)$ 和时间 $t$ 三个维度上求三阶偏导数，一共只有 **10 个独立分量**：
  $$I_{xxx},\; I_{xxy},\; I_{xyy},\; I_{yyy},\; I_{xxt},\; I_{xyt},\; I_{yyt},\; I_{xtt},\; I_{ytt},\; I_{ttt}$$
* V1 的 **28 个通道**，本质上是把这 10 个偏导数按 28 个预设的 3D 时空方向做线性组合（对应一个固定的 $28 \times 10$ 导向矩阵 $C$），然后**取平方（变成能量）并做归一化**。
* 因此，在 `RateConstraints.recover()`（[constraint_direction_readout.py](../src/mstd/constraint_direction_readout.py)）里：
  1. 先把 28 个非负响应开根号（消掉平方）；
  2. 利用已知的导向矩阵 $C$ 及其伪逆 $C^+$，通过数值符号迭代（以及必要的精确符号搜索），把开根号丢失的正负号找回来；
  3. 还原出这 **10 个带符号、单位化后的三阶时空导数** $t$。整个过程**不需要任何真值，也不需要训练**。

### 第 2 步：用“亮度恒定约束”，直接解出 $(u, v)$
* 经典光流有一个很朴素的物理前提——**亮度恒定方程**：画面里一个小斑点以速度 $(u, v)$ 移动时，它的亮度本身不变，所以空间上的亮度变化和时间上的亮度变化必须互相抵消：
  $$I_x\, u + I_y\, v + I_t = 0$$
* 对这个方程左右两边分别再求 6 种二阶偏导（$\partial_{xx},\, \partial_{xy},\, \partial_{yy},\, \partial_{xt},\, \partial_{yt},\, \partial_{tt}$），就会正好把上一步还原出来的 **10 个三阶导数** 组成 **6 条关于 $(u, v)$ 的线性方程**：
  $$I_{xxx}\, u + I_{xxy}\, v = -I_{xxt}$$
  $$I_{xxy}\, u + I_{xyy}\, v = -I_{xyt}$$
  $$I_{xyy}\, u + I_{yyy}\, v = -I_{yyt}$$
  $$I_{xxt}\, u + I_{xyt}\, v = -I_{xtt}$$
  $$I_{xyt}\, u + I_{yyt}\, v = -I_{ytt}$$
  $$I_{xtt}\, u + I_{ytt}\, v = -I_{ttt}$$
* 记第 $k$ 条方程为 $a_k u + b_k v = -d_k$（带多项式系数权重 $w = [1, 2, 1, 2, 2, 1]$）。把该网格点周围 **3×3 = 9 个像素**的方程合在一起求平均，就构成一个很小的 2×2 线性方程组（经典 **Lucas–Kanade 局部法方程**，源码见 [neural_yaw_analytic_repair_v01.py](../tools/prototypes/neural_yaw_analytic_repair_v01.py)）：
  $$\begin{bmatrix} aa + \lambda & ab \\ ab & bb + \lambda \end{bmatrix} \begin{bmatrix} u \\ v \end{bmatrix} = \begin{bmatrix} ac \\ bc \end{bmatrix}$$
  其中 $\lambda = 10^{-6}\max(aa+bb,\, 10^{-12})$ 是防止分母为零的极小岭正则项。
* 直接用 2×2 闭式公式就能算出这个网格点唯一的 **$(u, v)$**（单位：网格像素/帧；再除以帧间隔 `dt` 就变成像素/秒）。

---

## 四、怎么知道局部拟合好不好？质量分 $q$ 是怎么打的？

在线运行时没有真值，模型靠**一道门槛 + 两个局部自检指标**来给每个点打质量分 $q$（源码见 [neural_yaw_analytic_repair_v01.py](../tools/prototypes/neural_yaw_analytic_repair_v01.py) 与 [neural_yaw_reliability_filter_audit_v01.py](../tools/prototypes/neural_yaw_reliability_filter_audit_v01.py)）：

### 1. 第一关：有效性门槛 `mask`（不达标直接淘汰，$q = 0$）
一个点必须**同时满足 3 个条件**，否则直接判为无效点：
1. **有纹理梯度**：结构矩阵的迹 `trace = aa + bb >= 1e-6`（排除纯白墙、纯蓝天等光秃秃的区域）；
2. **不是严重“孔径问题”**：特征值比 `ratio >= 0.01`（排除只有单方向线条的区域）；
3. **V1 确实有激活**：3×3 邻域的平均 28 通道响应总和 `>= 1e-6`。

### 2. 第二关：给有效点打质量分 $q$（范围 `0.05 ~ 1.0`，越高越靠谱）

$$q = \operatorname{clip}\!\left(\frac{\text{ratio} / 0.5}{1 + \text{residual} / 0.01},\; 0.05,\; 1.0\right)$$

公式里只有两个非常直观的量：

* **分子 `ratio`（2×2 结构矩阵最小特征值 ÷ 迹，范围 `0 ~ 0.5`）——看“纹理够不够立体”**
  * 如果这个点只落在一根单方向直线边缘上（比如纯竖条纹），你只能看出它左右动、完全看不出它上下动（这就是视觉里的**孔径问题**），此时 `ratio ≈ 0`，打分极低；
  * 如果像角点、树叶、建筑细节那样横竖都有清晰纹理，两个方向都能钉死速度，`ratio` 接近最大值 `0.5`，分子接近 `1`。
* **分母 `1 + residual / 0.01`（局部光流方程拟合残差）——看“这 9 个像素 × 6 条方程彼此打不打架”**
  * 把解出来的 $(u, v)$ 代回方程，算还剩多大误差 `residual`；
  * 残差接近 0，说明这小片区域的运动非常一致，分母接近 1，分数高；
  * 残差很大（比如正好踩在前景遮挡背景的边缘，或者噪声很重），分母迅速变大，分数被压低。

> **注意一个边界**：$q$ 反映的是“局部响应自己跟自己自洽不自洽”，**不能直接等同于“绝对正确概率”**。例如近处物体运动太快、超出 V1 滤波器测速上限时，局部拟合可能依然挺自洽（$q$ 不低），但算出来的速度明显偏小。这也是后面必须再加 **7 轮全局残差降权** 的原因。

---

## 五、怎么知道我们求出来的 $(u, v)$ 是不是正确的？

项目里用了**三层验证**（前两层是离线用真值做诊断，绝不进入在线推理；第三层是在线自检）：

1. **解析合成刺激核对（最纯粹）**：
   构造已知精确移动速度的正弦波纹理（比如整图精确右移 `0.3 px/帧`、斜移 `(0.2, 0.1) px/帧`，见 [neural_yaw_reliability_filter_audit_v01.py](../tools/prototypes/neural_yaw_reliability_filter_audit_v01.py)），直接拿反解出的 $(u, v)$ 跟设定速度比误差。
2. **AirSim 几何真值光流核对（最贴近真实道路）**：
   在 AirSim 里，我们拥有每帧真实的深度 $Z$ 和前后帧真实的相机位姿（位置 + 旋转）。[run_airsim_ideal_v01.py](../tools/run_airsim_ideal_v01.py) 里的 `geometry()` 会把这 32 个点反投影到三维空间、再投影到前后帧，算出每个点的**真实理想光流 `(ideal_u, ideal_v)`**，逐点与 V1 算出的 $(u, v)$ 对比。
   * 之前在 [AIRSIM_LOCAL_ERROR_V01.md](AIRSIM_LOCAL_ERROR_V01.md) 里正是靠这个方法查出：30 km/h、104 ms 时，远处（30–100 m）水平误差只有 `0.278 px/帧`，而近处（<10 m，真实位移 `6.4 px/帧`）被 V1 低估到 `0.8 px/帧`——这才启发了后面改用 26 ms 短间隔，把前进速度误差降了 78.4%。
3. **在线无真值自检**：
   真实运行时没有真值，靠单点质量分 $q$ + 下面第 6 节的 32 点全局互相印证（7 轮 IRLS）来压制错误点。

---

## 六、怎么从 32 个点的 $(u, v)$，算出相机的偏航 $\omega$ 和前进速度 $V_z$？

### 1. 连接 $(u, v)$ 和 $(\omega, V_x, V_z)$ 的物理方程
先把每个采样点的像素坐标 $(p_x, p_y)$ 用相机内参换算成归一化坐标：
$$x = \frac{p_x - c_x}{f_x}, \qquad y = \frac{p_y - c_y}{f_y}$$

对于静态场景中深度为 $Z$ 的点，当相机以偏航角速度 $\omega$（右转为正，弧度/秒）、右移速度 $V_x$、前进速度 $V_z$ 运动时，它在画面上的像素速度严格满足 **Longuet-Higgins & Prazdny (1980) 透视光流运动场方程**：

$$\frac{u}{f_x} = \underbrace{\frac{x V_z - V_x}{Z}}_{\text{平移引起（与 }1/Z\text{ 成正比）}} - \underbrace{(1 + x^2)\,\omega}_{\text{偏航引起（与深度无关）}}$$

$$\frac{v}{f_y} = \underbrace{\frac{y V_z}{Z}}_{\text{平移引起（与 }1/Z\text{ 成正比）}} - \underbrace{x y\,\omega}_{\text{偏航引起（与深度无关）}}$$

代码里为了数值稳定，先把 32 个点的逆深度 $1/Z$ 除以它们的平均值 $\overline{1/Z}$，得到归一化逆深度 $r = \frac{1/Z}{\overline{1/Z}}$。这样 32 个点 ×（水平 + 垂直）一共给出 **64 条线性方程**，联合求解 **3 个未知数**（偏航 $\omega$、归一化横移、归一化前进）。

> 为什么要把“横移 $V_x$”也放进方程里一起解？即使车主要是直行加转弯，保留横移作为内部未知数可以防止万一存在轻微侧移时，被强行误算成虚假旋转。

### 2. 初始权重分配 + 7 轮自动降权求解（IRLS）
见 [yaw_axis_budget_v01.py](../tools/prototypes/yaw_axis_budget_v01.py) 和 [planar_motion_v01.py](../tools/prototypes/planar_motion_v01.py)：

1. **初始权重**：把 32 个点的质量分 $q$ 归一到 $v = q / q_{\max}$ 后：
   * 垂直方程初始权重：$v / \sum v$（总和为 1）
   * 水平方程初始权重：$0.1\, v^2 / \sum v^2$（总和为 0.1）
   * 也就是说，**水平总权重 ∶ 垂直总权重固定为 1 ∶ 10**（垂直光流对区分偏航与前进更稳定，不易受水平串扰影响）。
2. **7 轮迭代重加权（IRLS）**：
   * 每一轮先用当前权重做加权最小二乘，解出一版参数；
   * 计算 64 条方程各自的预测残差 $|b_i - (A\beta)_i|$（单位：网格像素/帧）；
   * 只要某条方程残差超过 `0.02` 网格像素/帧，下一轮就把它的权重乘以 `0.02 / |残差|` 往下压；
   * 这样迭代 **7 轮**，自动把测歪的局部离群点压下去，让靠谱的点主导最终结果。

### 3. 读出最终的 $\omega$ 和 $V_z$
* **偏航角速度 $\omega$（°/s）**：直接就是第 7 轮解出来的第 1 个数 `beta[0]`。
* **前进线速度 $V_z$（m/s）**：第 3 个数 `beta[2]` 是“归一化前进量”，还需要还原尺度：
  1. 先除以帧间隔 `dt`，得到无量纲的 `forward_normalized_s_inv`（单位 $\text{s}^{-1}$）；
  2. 再除以 32 点的平均逆深度 $\overline{1/Z}$，得到“深度单位/秒”（`forward_units_s`）；
  3. **只有当深度本身有可靠的米制尺度**（例如 AirSim 真实米制深度，或经过验证的米制换算系数 `meters_per_unit`）时，才输出真正的 `vz_m_s`（单位 m/s）。

---

## 七、深度信息在哪个环节起作用？到底怎么影响 $\omega$ 和 $V_z$？

### 1. 先回答最关键的问题：深度是在哪个环节起作用的？

**明确结论：深度完全不参与 V1 响应，也不参与局部速度 $(u, v)$ 的计算；它只在最后第 5 步（把 32 个点的局部速度翻译成相机 3D 运动）时才介入。**

用一张表一眼看清：

| 阶段 | 做了什么 | 用不用深度 $Z$？ |
|---|---|---|
| **第 1–4 步**（V1 → 局部 $(u, v)$ 与质量分 $q$） | 纯靠连续灰度图像，算出 32 个点各自在画面里动了多少像素/秒 | **完全不用**（深度不会去改 V1 响应，也不会去改 $(u, v)$ 和 $q$） |
| **第 5 步**（全局运动反推 $\omega$ 和 $V_z$） | 拿着第 4 步已经算出来的 $(u, v)$，代入带深度 $Z$ 的物理方程，反推相机的偏航角速度和前进线速度 | **在这里起作用**（决定“怎么把画面速度拆成旋转和平移”以及“换算成多少 m/s”） |

> **一句大白话总结**：
> 深度**不是**用来修补 V1 测出来的局部画面速度 $(u, v)$ 的，而是用来给最后一步**提供一把正确的“空间远近尺子”**——让求解器知道画面里每个点离相机有多远，从而把同一份 $(u, v)$ 准确翻译成相机的 $\omega$ 和 $V_z$。

### 2. 深度如何影响偏航角速度 $\omega$？——只看「相对远近比例」
* **物理直觉**：往前开时，近处景物飞得快、远处景物动得慢（$\propto 1/Z$）；而原地转头（偏航）时，不管远近整幅画面一起横移（与 $Z$ 无关）。
* **没有深度会怎样？** 如果你笔直往前开，但马路右边有近处的墙、左边很空旷，右边画面扩张得很快、左边很慢。不告诉模型“右边更近”，模型就会把这种左右不对称误判成“相机在转弯”（纯平移误报）。
* **有了深度会怎样？** 方程里用的是归一化逆深度 $r = (1/Z)/\overline{1/Z}$，它只告诉求解器“右边比平均近几倍、左边比平均远几倍”。因此，**哪怕把整张深度图统一放大 2 倍或 10 倍，$r$ 完全不变，算出来的 $\omega$ 几乎一模一样**。
* **结论**：$\omega$ 要的是**远近比例准确、边界对齐、跨帧稳定**，不要求深度单位必须是米。

### 3. 深度如何影响前进线速度 $V_z$？——死死依赖「绝对米制尺度」
* **物理直觉（经典单目尺度模糊）**：
  * 场景 A：前面房子离你 **10 米**，你以 **1 m/s** 往前开；
  * 场景 B：前面房子离你 **20 米**，你以 **2 m/s** 往前开；
  * 这两种情况在相机画面里产生的像素运动速度**一模一样**（因为方程里永远是 $V_z / Z$ 成对出现）。
* **在代码里的直接后果**：
  * 求解器能从画面里唯一确定的其实是 $V_z \cdot \overline{1/Z}$；
  * 最后必须除以 $\overline{1/Z}$ 才能还原出 $V_z$。**如果整帧深度预测整体偏大 2 倍，算出来的 $V_z$ 就会直接偏大 2 倍**；如果相对深度模型的尺度每帧都在飘，$V_z$ 也会跟着飘。
* **结论**：要输出真正的米制线速度 $V_z$（m/s），必须使用**原生米制深度**（比如正在准备对比的 DA3METRIC-LARGE、Depth Pro）或提供可靠的外部尺度基准。

### 4. “深度影响自运动估计”背后的经典定理与论文依据

这部分不是我们拍脑袋想出来的工程技巧，而是计算机视觉几何和大脑视觉神经科学里都有明确理论支撑的经典结论：

1. **平移–旋转分解与运动视差原理（Longuet-Higgins & Prazdny, 1980）**：
   * 这篇奠基论文证明了前面第 6 节的透视光流方程：画面运动可以拆成“与深度 $1/Z$ 成正比的平移项”和“与深度无关的旋转项”。
   * 只要能拿到不同位置的相对远近差异，就能把平移和旋转清楚拆开，避免把纯前进误算成旋转。
2. **单目尺度模糊 / 尺度不可观定理（Longuet-Higgins & Prazdny, 1980；Hartley & Zisserman, 2004）**：
   * 几何上可以严格证明：把三维场景深度 $Z$ 和相机平移速度 $V$ 同时乘以任意正数 $k$，相机拍到的连续画面和光流**完全一模一样**。
   * 这意味着：**只靠单目画面本身，理论上永远只能算出“平移方向”和“旋转角速度”，不可能单独确定真实的米制线速度 $V_z$（m/s）**，必须借助米制深度、双目基线或 IMU 等外部尺度来源。
3. **有深度 vs 无深度的线性解耦理论（Heeger & Jepson, 1992）**：
   * 系统分析了未知深度时为什么平移和旋转很容易互相串扰，以及为什么引入深度信息后可以把原本复杂的非线性耦合问题，直接变成稳定的线性方程求解（这正是我们第 5 步联合最小二乘的数学基础）。
4. **大脑生物视觉的神经科学证据（Roy & Wurtz, 1990；Nadler et al., 2008；Kim et al., 2015）**：
   * 灵长类动物神经生理实验表明，大脑视觉通路里的 **MT 和 MSTd 神经元本身就会结合深度线索**（例如双眼视差、运动视差）来分辨“是自己在往前移动，还是眼睛/头部在转动”。因此，在类脑自运动模型中引入深度来辅助分离平移与旋转，同样具有明确的生物学合理性。

> **顺带记住当前的一个重要实测规律**（见 [AIRSIM_PLANAR_RESULTS_V01.md](AIRSIM_PLANAR_RESULTS_V01.md)）：
> * **偏航 $\omega$** 在 **80×24、104 ms** 下更稳（混合 MAE `0.291°/s`，纯平移误报 `15/60`）；
> * **前进速度 $V_z$** 在 **160×48、26 ms** 下好得多（MAE 从 `1.114 m/s` 降至 `0.241 m/s`，降幅 78.4%，因为短间隔避免了高速行驶时的 V1 局部测速低估）。

---

## 八、各环节对应的经典理论与论文依据

| 流程环节 | 对应的核心理论 / 定理 | 经典代表论文 |
|---|---|---|
| **1. V1 的 28 通道运动能量** | 运动能量模型（Motion Energy）+ 三阶可操纵时空滤波器（Steerable Filters） | Adelson & Bergen (1985), *Spatiotemporal energy models for the perception of motion*, JOSA A；<br>Freeman & Adelson (1991), *The design and use of steerable filters*, IEEE TPAMI；<br>**Simoncelli & Heeger (1998)**, *A model of neuronal responses in visual area MT*, Vision Research（CARLsim MotionEnergy 的直接理论来源） |
| **2. 10 个时空导数 → 局部 $(u, v)$ 与质量分 $q$** | 光流亮度恒定方程（高阶导数约束）+ 局部邻域最小二乘 + 结构张量 / 孔径问题判据 | **Horn & Schunck (1981)**, *Determining optical flow*, Artificial Intelligence；<br>**Lucas & Kanade (1981)**, *An iterative image registration technique with an application to stereo vision*, IJCAI |
| **3. 32 点 $(u, v)$ + 深度 $Z$ → $(\omega, V_x, V_z)$** | 刚体相机透视光流运动场方程（平移项反比于深度 $Z$，旋转项与深度无关）+ 平移/旋转解耦 | **Longuet-Higgins & Prazdny (1980)**, *The interpretation of a moving retinal image*, Proc. R. Soc. Lond. B；<br>**Heeger & Jepson (1992)**, *Subspace methods for recovering rigid motion I: Algorithm and implementation*, IJCV |
| **4. 深度尺度决定米制线速度 $V_z$** | 单目视觉尺度模糊 / 尺度不可观定理（Up-to-Scale Ambiguity） | **Longuet-Higgins & Prazdny (1980)**（同上）；<br>**Hartley & Zisserman (2004)**, *Multiple View Geometry in Computer Vision*, Cambridge Univ. Press |
| **5. 深度辅助自运动的生物视觉依据** | 灵长类 MT/MSTd 神经元结合深度（视差/运动视差）区分平移与旋转 | **Roy & Wurtz (1990)**, *The role of disparity-sensitive cortical neurons in signalling the direction of self-motion*, Nature；<br>**Nadler et al. (2008)**, *A neural representation of depth from motion parallax in macaque visual cortex*, Nature；<br>**Kim, Angelaki & DeAngelis (2015)**, *A functional link between MT neurons and depth perception based on motion parallax*, J. Neurosci. |
| **6. 7 轮残差降权求解** | 迭代重加权最小二乘（IRLS，Huber/M-估计思想，抑制局部离群点） | Huber (1964 / 1981), *Robust Statistics*（经典稳健统计方法） |

---

## 九、项目源码速查表

| 你想看什么 | 对应文件 |
|---|---|
| V1 28 通道时空滤波实现与预设方向 `ORIENTATIONS` | [src/mstd/v1.py](../src/mstd/v1.py) |
| 10 个三阶导数基 `EXPONENTS` 与 $28 \times 10$ 导向矩阵 | [src/mstd/v1_tensor_probe.py](../src/mstd/v1_tensor_probe.py) |
| 28 通道反解 10 维时空导数 `RateConstraints.recover` | [src/mstd/constraint_direction_readout.py](../src/mstd/constraint_direction_readout.py) |
| 32 点局部 $(u, v)$ 求解、有效性门槛 `mask` 与残差 | [tools/prototypes/neural_yaw_analytic_repair_v01.py](../tools/prototypes/neural_yaw_analytic_repair_v01.py) |
| 32 点网格坐标 `POSITIONS` 与 3×3 邻域 `SAMPLE_XY` | [tools/prototypes/neural_yaw_local_field_check_v01.py](../tools/prototypes/neural_yaw_local_field_check_v01.py)、[tools/prototypes/neural_yaw_reliability_filter_audit_v01.py](../tools/prototypes/neural_yaw_reliability_filter_audit_v01.py) |
| 质量分 $q$ 打分函数 `quality_weights` 与合成刺激验证 | [tools/prototypes/neural_yaw_reliability_filter_audit_v01.py](../tools/prototypes/neural_yaw_reliability_filter_audit_v01.py) |
| AirSim 几何真值光流计算 `geometry()` | [tools/run_airsim_ideal_v01.py](../tools/run_airsim_ideal_v01.py) |
| 水平∶垂直 1∶10 初始权重与 7 轮 IRLS 偏航求解 | [tools/prototypes/yaw_axis_budget_v01.py](../tools/prototypes/yaw_axis_budget_v01.py) |
| 同时输出偏航 $\omega$ 与前进速度 $V_z$ 的平面自运动求解器 | [tools/prototypes/planar_motion_v01.py](../tools/prototypes/planar_motion_v01.py) |
| 最新平面自运动结果与偏航冻结结论 | [AIRSIM_PLANAR_RESULTS_V01.md](AIRSIM_PLANAR_RESULTS_V01.md)、[AIRSIM_YAW_STAGE_REVIEW_V01.md](AIRSIM_YAW_STAGE_REVIEW_V01.md) |
