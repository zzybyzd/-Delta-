<div align="center">

# 基于双分支风险门控与分层子目标规划的 Delta 机器人动态避障

**Dynamic Obstacle Avoidance for 3-DOF Delta Parallel Robot via Dual-Branch Risk-Gated Hierarchical PPO**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Algorithm](https://img.shields.io/badge/Algorithm-Hierarchical%20PPO-0A7EA4)](#二三大核心创新点)
[![Safe Success Rate](https://img.shields.io/badge/5--Level%20Safe%20Success-99.0%25-2EA44F)](#三五级动态障碍物基准与消融实验结果)
[![Collision Rate](https://img.shields.io/badge/Collision%20Rate-1.0%25-brightgreen)](#三五级动态障碍物基准与消融实验结果)

[项目简介](#一项目简介我们在做什么) • [三大创新点](#二三大核心创新点) • [实验结果](#三五级动态障碍物基准与消融实验结果) • [避障轨迹可视化](#四典型高难场景轨迹可视化) • [目录结构](#五仓库目录结构与权重说明) • [快速运行](#六环境配置与快速运行)

</div>

---

## 一、项目简介：我们在做什么？

**Delta 并联机器人**广泛应用于高速分拣、包装与精密装配。当三维受限工作空间内存在**移动障碍物**（如传送带动态工件、相邻机构往复运动）时，机器人需要在毫秒级控制周期内既快速到达随机目标点，又安全规避迎面横穿或在终点附近持续封堵的动态障碍物。

传统的单层扁平强化学习（Flat PPO）在该任务中面临两大痛点：
1. **顶障硬冲**：将“追目标状态”与“避障风险状态”直接拼接送入单一 MLP，且只要靠近目标就给高额进度奖励，导致障碍物挡路时仍硬冲碰撞；
2. **缺乏中短期绕行与改道能力**：单步近视决策难以在障碍物**高速垂直横穿**或**终点持续封堵**时主动提前侧绕、退避或在突发险情下中断重规划。

为此，本项目提出并实现了一套**基于双分支风险门控与分层子目标规划的 Delta 机器人动态避障方法（HRL-PPO）**。在 500 回合五级高难动态障碍物统一测试（相同随机种子 `20261120`）中，本方法将总安全成功率从传统基线的 **74.6%** 提升至 **99.0%**（碰撞率由 **25.4%** 骤降至 **1.0%**），在最具挑战性的**终点封堵场景**下安全成功率更从 **50.0%** 跃升至 **96.8%**。

<p align="center">
  <img src="assets/fig1_overall_flowchart.png" alt="总体五步方法流程图" width="68%" />
  <br />
  <sub><b>图 1：</b>基于双分支风险门控与分层子目标规划的 Delta 机器人动态避障总体流程</sub>
</p>

### 物理建模与风险感知契约

- **机器人与动作空间**：三主动臂关节角范围 `[-10°, 90°]`，起始复位角 `(0°, 0°, 0°)`（末端初始位置约 `(0.023, 0.0, -271.465) mm`）；底层输出 **26 维离散关节角增量动作** $`\mathcal{A}_{\mathrm{low}} = \{-1, 0, +1\}^3 \setminus \{(0, 0, 0)\}`$ 。
- **目标与碰撞约束**：目标点在 $`x, y \in [-100, 100]\,\mathrm{mm}`$ 、 $`z = -345\,\mathrm{mm}`$ 平面随机采样，成功判定半径 $`R_{\mathrm{succ}} = 5.0\,\mathrm{mm}`$ ，总碰撞半径 $`R_{\mathrm{coll}} = R_{\mathrm{ee}}(5) + R_{\mathrm{obs}}(8) + m_s(3) = 16.0\,\mathrm{mm}`$ ，单回合最大步数 $`T_{\max} = 250`$ 。
- **动态风险物理量**：每步实时计算几何安全余量 $`c_t = \|\mathbf{p}_{\mathrm{obs}} - \mathbf{p}_{\mathrm{ee}}\|_2 - R_{\mathrm{coll}}`$ 、径向接近速度 $`v_{\mathrm{close}}`$ 与预计碰撞时间 $`\mathrm{TTC}`$ ，与相对位置/速度共同组成 **9 维障碍物动态风险状态** $`\mathbf{s}_o`$ （底层总观测 **15 维**，高层额外拼接时间进度比 $`t / T_{\max}`$ 共 **16 维**）。

---

## 二、三大核心创新点

本项目围绕“**奖励防硬冲 → 网络会辨险 → 分层能绕行**”层层递进，设计了三项互补的核心创新：

### 创新点 1：风险门控遇险引导奖励（Risk-Guided Reward Shaping）

在基础任务奖励 $`r_{\mathrm{base}}`$ 与连续近障/TTC 联合惩罚 $`r_{\mathrm{safe}}`$ 之外，当机器人进入风险预警区（ $`c_t < 40\,\mathrm{mm}`$ 或 $`\mathrm{TTC} < 18`$ 步 ）时，激活综合预警风险系数 $`g_{\mathrm{guid}} \in [0, 1]`$ 并施加四项遇险引导奖励：

$$
r_{\mathrm{guid}} = \mathrm{clip}\left(-w_a g_{\mathrm{guid}} v_{\mathrm{app}} + w_e g_{\mathrm{guid}} v_{\mathrm{esc}} + w_c g_{\mathrm{guid}} \Delta \tilde{c}_t - w_{\mathrm{cut}} g_{\mathrm{guid}} \max(r_{\mathrm{prog}}, 0),\; -2.5,\; 0.8\right)
$$

其中 $`v_{\mathrm{app}},\, v_{\mathrm{esc}} \in [0, 1]`$ 分别为末端速度朝向/背离障碍物的归一化投影项， $`\Delta \tilde{c}_t = \mathrm{clip}(\Delta c_t / c_{\mathrm{warn}}, -1, 1)`$ 为归一化安全余量变化量；关键项 $`-w_{\mathrm{cut}} g_{\mathrm{guid}} \max(r_{\mathrm{prog}}, 0)`$ （ $`w_{\mathrm{cut}} = 0.7`$ ）会在高危状态下**自动削弱正向靠近目标奖励**，从激励源头上抑制机械臂“为了吃进度分而顶着障碍物硬冲”的短视行为。

---

### 创新点 2：双分支风险门控策略网络（Dual-Branch Risk-Gated Policy Network）

摒弃传统单路拼接 MLP，高层与底层均采用同构的双分支风险门控策略网络：
1. **双流独立编码**：分别对目标运动特征 $`\mathbf{s}_g`$ （底层 6 维 / 高层 7 维）与障碍物风险特征 $`\mathbf{s}_o`$ （9 维）进行两层 `Linear + LayerNorm + Tanh` 独立编码，输出 $`\mathbf{h}_g`$ 与 $`\mathbf{h}_o`$ ；
2. **自适应风险门控**：风险门控支路经负偏置（ $`b_{g2} = -1.0`$ ，初始门控值约 `0.269`）Sigmoid 输出标量权重 $`g_{\mathrm{risk}} \in (0, 1)`$ ，无险时低扰动高效直达、遇险时自动放大避障权重；
3. **跨支路交互与四路融合**：构造逐元素交互特征 $`\mathbf{h}_{\mathrm{inter}}`$ 并执行四路特征拼接 $`\mathbf{h}_{\mathrm{fuse}}`$ ，经融合层与 `[-10, 10]` 幅度截断后输出离散动作分布。

$$
\mathbf{h}_{\mathrm{inter}} = \mathbf{h}_g \odot \tanh\left(\mathbf{W}_{\mathrm{inter}}\mathbf{h}_o + \mathbf{b}_{\mathrm{inter}}\right), \qquad \mathbf{h}_{\mathrm{fuse}} = \left[\mathbf{h}_g,\; \mathbf{h}_o,\; g_{\mathrm{risk}}\mathbf{h}_o,\; \mathbf{h}_{\mathrm{inter}}\right]
$$

<p align="center">
  <img src="assets/fig2_dual_branch_network.png" alt="双分支风险门控策略网络结构图" width="82%" />
  <br />
  <sub><b>图 2：</b>目标运动支路与障碍物风险支路分离的双分支风险门控策略网络结构</sub>
</p>

---

### 创新点 3：局部正交系十选项分层子目标规划、三步安全修正与突发险情中断重规划

为赋予机器人中短期绕行与避让能力，同时避免传统 HRL 子目标越界或难以收敛的问题：
- **尺度标定与局部正交系十选项空间**：基于实测底层单步位移中位数 $`\delta = 3.453\,\mathrm{mm}`$ 与规划步长 $`K`$ （标称 10 步，训练期 $`K \in [6, 14]`$ 随机采样），沿末端指向目标方向构建局部正交坐标系 $`(\mathbf{u}, \mathbf{v}, \mathbf{w})`$ ，定义 **10 个离散高层选项**：
  - `Option 0`：**直达终点**（ $`\mathbf{g}_{\mathrm{sub}} = \mathbf{g}`$ ，跳过修正，与单层模型输入逐元素误差为 `0.0`，实现单层双分支参数**无损热启动**）；
  - `Option 1~8`：**八方位侧绕**（垂直前向轴平面每隔 45° 均匀分布）；
  - `Option 9`：**背离障碍物退避**。
- **三步硬性安全修正（针对 Option 1~9）**：① **可达距离缩放**（限制在 $`\rho_{\max} K \delta`$ 内）→ ② **工作空间边界裁剪**（ $`x, y \in [-130, 130]\,\mathrm{mm}`$ 、 $`z \in [-345, -271]\,\mathrm{mm}`$ ）→ ③ **四向优先级障碍物推离**（推离至安全半径 $`R_{\mathrm{safe}} = 21.0\,\mathrm{mm}`$ 之外）。
- **突发危险提前中断与变步长 SMDP 更新**：执行子目标期间若进入危险态（ $`c_t < 25\,\mathrm{mm}`$ 或靠近且 $`\mathrm{TTC} < 8`$ 步 ），在满足最小保持步数 $`k_{\min} = 3`$ 步后立即中断原选项并触发高层重规划；高层更新按实际执行步数 $`k`$ 使用动态折扣 $`\gamma^k`$ 。

<p align="center">
  <img src="assets/fig3_subgoal_correction.png" alt="局部三维坐标系十选项子目标与三步安全修正示意图" width="88%" />
  <br />
  <sub><b>图 3：</b>（a）局部三维正交坐标系下的十选项离散子目标空间；（b）距离缩放、边界裁剪与障碍物推离三步安全修正</sub>
</p>

---

## 三、五级动态障碍物基准与消融实验结果

### 1. 五级混合动态障碍物评测场景

为全面考验避障算法在复杂工况下的鲁棒性，构建了涵盖 5 级难度的正弦移动障碍物混合评测集：

| 场景级别 | 采样比例 | 路径进度范围 | 水平/横向振幅 (mm) | 竖向振幅 (mm) | 运动周期 (步) | 运动特征 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **简单 `easy`** | 10% | 固定中心 | 35 | 0 | 80 | 中心 `(25, -60, -335) mm`，沿 Y 轴常规往复 |
| **中等 `medium`** | 15% | 0.40 ~ 0.78 | 28 ~ 42 | 4 ~ 8 | 55 ~ 85 | 路径中段 Y/Z 复合摆动（含小幅 X 向扰动） |
| **困难 `hard`** | 25% | 0.30 ~ 0.82 | 35 ~ 52 | 6 ~ 12 | 45 ~ 75 | 大幅高频摆动 |
| **快速横穿 `cross`** | 25% | 0.35 ~ 0.75 | 30 ~ 48 | 6 ~ 14 | 36 ~ 60 | 垂直起终点连线方向高速横穿（含 ±30° 扰动） |
| **终点封堵 `guard`** | 25% | 0.92 ~ 1.00 | 18 ~ 35 | 0 ~ 6 | 45 ~ 75 | 贴近目标点沿水平随机方向持续往复封堵 |

### 2. 五级联合训练收敛过程

在五级高难混合课程的 6000 轮联合训练中，每 500 轮执行一次 200 回合固定种子评估：评估安全成功率从第 500 轮的 **90.0%** 稳步攀升，并于 **第 4000 轮达到 100.0% 安全成功率（0.0% 碰撞率，平均完成步数 51.22 步）**，此时保存为最终部署模型 [`hrl_main/saved_models/5_hrl_best.pth`](hrl_main/saved_models/5_hrl_best.pth)。

<p align="center">
  <img src="assets/fig4_training_convergence.png" alt="分层强化学习训练收敛曲线图" width="88%" />
  <br />
  <sub><b>图 4：</b>（a）6000 回合原始累计回报与 100 回合滑动均值曲线；（b）每 500 轮评估安全成功率与碰撞率演化曲线</sub>
</p>

### 3. 三种方法 500 回合同种子消融对比

在完全一致的 15 维底层观测契约与 500 回合固定随机种子（`seed = 20261120`，`scenario_mismatch = 0`）下对比三种方法：

| 评价指标 | 传统基线 `flat21_base`<br>（单分支 MLP，0 创新） | 中间对照 `flat26`<br>（双分支 + 遇险引导，2 创新） | **本文完整方法 `hrl5_best`**<br>（**三项创新全启用**） | 相对传统基线变化 |
| :--- | :---: | :---: | :---: | :---: |
| **总安全成功率** | 74.6% *(373/500)* | 91.6% *(458/500)* | **99.0%** *(495/500)* | **+24.4%**（ $`p = 2.05 \times 10^{-33}`$ ） |
| **总碰撞率** | 25.4% | 8.4% | **1.0%** | **-24.4%** |
| **超时率 / 越界率** | 0.0% / 0.0% | 0.0% / 0.0% | **0.0% / 0.0%** | 零超时、零越界 |
| **平均最小安全余量（mm）** | 10.24 | 16.05 | **19.95** | **+94.8%** |
| 简单 `easy` 安全成功率（n = 50） | 88.0% | 98.0% | **100.0%** | +12.0% |
| 中等 `medium` 安全成功率（n = 77） | 88.3% | 100.0% | **100.0%** | +11.7% |
| 困难 `hard` 安全成功率（n = 123） | 85.4% | 99.2% | **100.0%** | +14.6% |
| 快速横穿 `cross` 安全成功率（n = 124） | 75.0% | 95.2% | **99.2%** | +24.2% |
| **终点封堵 `guard` 安全成功率（n = 126）** | 50.0% | 73.0% | **96.8%** | **+46.8%** |

<p align="center">
  <img src="assets/fig5_ablation_comparison.png" alt="三种方法在五级动态障碍物场景下的消融对比统计图" width="88%" />
  <br />
  <sub><b>图 5：</b>三种方法在 500 回合五级动态障碍物评测中的安全成功率、碰撞率及平均最小安全余量消融对比</sub>
</p>

> 更多完整迭代记录、各阶段训练统计与 McNemar 检验明细，请查看 [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)。

---

## 四、典型高难场景轨迹可视化

下面展示两个极具代表性的同种子对比回合（蓝实线为**本文完整方法 `hrl5_best`**，橙虚线为**传统基线 `flat21_base`**）：

### 场景 A：终点封堵主动绕行（`guard`，Episode 7，`seed = 20261127`）

- **传统基线（橙虚线）**：直线扑向目标点，在第 37 步与在终点上方往复封堵的障碍物迎面相撞（安全余量跌破 0）。
- **本文完整方法（蓝实线）**：第 28 步接近封堵区时触发风险中断，高层生成侧绕子目标（蓝色菱形），在绕行等待阶段（第 28～44 步）持续保持 >20 mm 安全余量，待障碍物移开让出窗口后从侧后方切入，第 54 步安全到达目标（全程最小安全余量 `5.94 mm`）。

<p align="center">
  <img src="assets/traj_ep0007_guard.png" alt="终点封堵典型回合轨迹对比（Episode 7）" width="88%" />
  <br />
  <sub><b>图 6：</b>终点封堵场景（Episode 7）俯视轨迹、高度曲线、安全余量与目标距离对比</sub>
</p>

### 场景 B：快速横穿提前避让（`cross`，Episode 53，`seed = 20261173`）

- **传统基线（橙虚线）**：面对垂直高速横穿路径的障碍物未能提前偏航，第 16 步发生正面碰撞（安全余量降至 `-2.37 mm`）。
- **本文完整方法（蓝实线）**：起步阶段即识别高速横穿风险并激活侧绕子目标（第 1～10 步），主动向左上方偏置将安全余量拉开至 `43.87 mm`，错峰穿过障碍物轨迹后平滑抵达目标（第 42 步安全完成，全程最小安全余量 `15.05 mm`）。

<p align="center">
  <img src="assets/traj_ep0053_cross.png" alt="快速横穿典型回合轨迹对比（Episode 53）" width="88%" />
  <br />
  <sub><b>图 7：</b>快速横穿场景（Episode 53）俯视轨迹、高度曲线、安全余量与目标距离对比</sub>
</p>

---

## 五、仓库目录结构与权重说明

本仓库完整保留了从早期扁平 PPO 实验探索到最终分层避障方法、消融实验及成果图集的全套代码与数据：

```text
PPO/
├── README.md                              # 项目主页说明文档（当前文件）
├── requirements.txt                       # Python 依赖清单
├── assets/                                # README 展示用轻量化高清图表
├── docs/
│   └── EXPERIMENT_LOG.md                  # 完整 28+ 轮迭代日志与消融统计详表
├── 作业/                                   # 整理归档的核心代码与高清成果图集
│   ├── 相关代码/
│   │   ├── 01_本文方法_分层强化学习主程序/   # hrl_main.py & hrl5_config.json
│   │   ├── 02_对比基线/                    # ppo_main_21.py & ppo_main_26.py
│   │   └── 03_对比实验/                    # run_patent_ablation.py
│   └── 相关图像/
│       ├── 01_说明书附图/                   # 600 DPI 高清图（含 SVG 矢量备份）
│       ├── 02_训练曲线/                    # 基线 / 中间对照 / 本文方法训练曲线
│       └── 03_对比实验典型回合轨迹图/        # 8 组典型 cross / guard 回合对比图
├── hrl_main/                              # 分层强化学习主研发目录
│   ├── saved_models/
│   │   └── 5_hrl_best.pth                 # ★ 唯一保留权重：三项创新全启用最终最优模型（56.67 MB）
│   └── gemini/
│       ├── hrl_main.py                    # 分层 PPO 主训练 / 评估 / 离线自检脚本
│       ├── hrl_main_f.py                  # 扩展探索实验脚本（hrl6）
│       ├── run_patent_ablation.py         # 500 回合同种子消融对照脚本
│       ├── hrl1~hrl6_*                    # 各阶段训练配置、回报日志、曲线与统计 JSON
│       ├── test1/ & testcal/              # 500 轮三模型同源测试与标定数据
│       └── ablation_patent/               # 消融汇总表、轨迹 CSV、成果图与报告文稿
└── ppo_main_2,3 ~ ppo_main_28_hrl/        # 完整历史迭代记录（含 ppo_eval_11 评测脚本）
```

> **关于模型权重文件的说明**：
> 为避免数十个历史中间 Checkpoint 导致仓库体积膨胀，本仓库通过 [`.gitignore`](.gitignore) 过滤了早期扁平模型与中间阶段 `.pth` 文件，**仅完整保留包含全部三项创新点的最终最优模型权重** [`hrl_main/saved_models/5_hrl_best.pth`](hrl_main/saved_models/5_hrl_best.pth)（第 4000 轮评估 100.0% 安全成功，500 轮五级测试 99.0% 安全成功）。

---

## 六、环境配置与快速运行

### 1. 安装依赖

推荐使用 Python 3.10+ 与支持 CUDA 的 PyTorch（CPU 亦可运行权重校验与离线自检）：

```bash
pip install -r requirements.txt
```

### 2. 无需外部仿真器：快速校验模型加载与离线接口自检

主程序与消融脚本均内置了离线简化运动学后端（`mock`），无需启动外部 UDP 仿真器即可快速校验三创新点模型权重结构与推理链路：

```bash
cd hrl_main/gemini

# 1) 校验 5_hrl_best.pth 模型结构、观测契约与 strict=True 权重加载
python run_patent_ablation.py --models hrl5_best --inventory-only

# 2) 使用内置 mock 后端运行 20 轮离线链路冒烟测试（CPU/GPU 均可）
python run_patent_ablation.py --models hrl5_best --mode mock --episodes 20 --out-dir _mock_check
```

> **提示**：`--mode mock` 仅使用简化线性正运动学模型用于离线校验代码与接口连通性，不代表真实 Delta 机构运动学；完整 99.0% 避障性能复现需连接真实 UDP 仿真器（见下方第 3 步）。

### 3. 连接真实 Delta 机器人仿真器（UDP 闭环）

真实物理仿真模式下，程序通过本机 UDP 端口与外部 Delta 仿真器交互（本地监听 `127.0.0.1:7788`，发送控制角指令至 `127.0.0.1:12502`）：

```bash
cd hrl_main/gemini

# 运行 500 回合五级混合动态障碍物评测（默认 seed=20261120）
python run_patent_ablation.py --models hrl5_best --mode real --episodes 500 --seed 20261120
```

如需运行 `hrl_main.py` 内置全链路自检或重新训练，可调整 [`hrl_main/gemini/hrl_main.py`](hrl_main/gemini/hrl_main.py) 顶部的模式开关（`RUN_SELF_TEST` / `RUN_TEST` / `SETTINGS`）后直接执行：

```bash
python hrl_main/gemini/hrl_main.py
```
