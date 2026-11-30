# Delta 机器人动态避障发明专利附图清单与质检报告

- **生成时间**：`2026-11-30 05:28:14`
- **总体质检结果**：`7/7` 幅附图核心指标通过（全部通过）
- **全局硬性规范**：JPEG 格式（`.jpg`）、严格灰度模式 `L`、`600 × 600 DPI`、单图幅面 `≤ 16.5 × 24.5 cm`（目标尺寸容差 `±0.15 cm`）
- **禁用标识符合规扫描（5 项废弃/对照外标识符）**：通过（0 处命中）
- **可视化总览拼图**：`_preview_contact_sheet.png`（2×4 网格，第 8 格附带图 1 缩至 1/4 A4 页宽的摘要附图可读性检验）

---

## 一、7 幅专利附图技术参数总表

| 图号 | 文件名 | 像素尺寸 (px) | 分辨率 (DPI) | 物理打印尺寸 (cm) | 色彩模式 | 矢量备份 | 真实数据源 / 代码依据 | 校验状态 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| 图 1 | `fig1_overall_flowchart.jpg` | `3283 × 4221` | `600 × 600` | `13.90 × 17.87` | `L` | `.svg` (9.8 KB, XML有效) | 总体五步流程规范（patent_rules.md）与发明专利流程图排版基准 | **PASS** |
| 图 2 | `fig2_dual_branch_network.jpg` | `3215 × 2218` | `600 × 600` | `13.61 × 9.39` | `L` | `.svg` (12.1 KB, XML有效) | hrl_main/gemini/hrl_main.py（PolicyNet 双分支风险门控策略网络源码） | **PASS** |
| 图 3 | `fig3_subgoal_correction.jpg` | `3215 × 1821` | `600 × 600` | `13.61 × 7.71` | `L` | `.svg` (12.6 KB, XML有效) | hrl_main/gemini/hrl_main.py（SubgoalSpace 类）与 hrl_main/gemini/hrl5_config.json | **PASS** |
| 图 4 | `fig4_training_convergence.jpg` | `3314 × 1590` | `600 × 600` | `14.03 × 6.73` | `L` | — | hrl_main/gemini/hrl5_return.xlsx 与 hrl_main/gemini/hrl5_success_record.json | **PASS** |
| 图 5 | `fig5_ablation_comparison.jpg` | `3314 × 1604` | `600 × 600` | `14.03 × 6.79` | `L` | — | hrl_main/gemini/ablation_patent/ablation_summary.json 与 hrl_main/gemini/test1/test1_summary.json | **PASS** |
| 图 6 | `fig6_guard_ep0007_comparison.jpg` | `3314 × 2761` | `600 × 600` | `14.03 × 11.69` | `L` | — | hrl_main/gemini/ablation_patent/trajectories/ep0007_guard_trajectories.csv 与 hrl_main/gemini/test1/test1_trajectories.csv（ep=7） | **PASS** |
| 图 7 | `fig7_cross_trajectory_comparison.jpg` | `3314 × 2761` | `600 × 600` | `14.03 × 11.69` | `L` | — | hrl_main/gemini/ablation_patent/_cache/flat21_base_ep500_seed20261120_real.pkl（ep=60）+ hrl_main/gemini/test1/test1_trajectories.csv（ep=60）及 hrl5_best 缓存三模型交叉校验 | **PASS** |

---

## 二、说明书附图说明建议图注

> 以下图注可直接用于发明专利申请文件《说明书》“附图说明”章节（图内本身不含图号与标题，由 Word 说明书附图页统一编排）：

- **图 1**（`fig1_overall_flowchart.jpg`）：图1为本发明基于双分支风险门控分层强化学习的Delta机器人动态避障方法总体流程图（兼作摘要附图）；
- **图 2**（`fig2_dual_branch_network.jpg`）：图2为本发明目标运动支路与障碍物风险支路分离的双分支风险门控策略网络结构示意图；
- **图 3**（`fig3_subgoal_correction.jpg`）：图3为本发明局部方向坐标系十选项子目标空间及三级安全修正流程示意图，其中（a）为局部方向坐标系与十选项分布示意图，（b）为距离缩放、边界裁剪与障碍物推离三级安全修正几何示意图；
- **图 4**（`fig4_training_convergence.jpg`）：图4为本发明分层强化学习策略训练收敛过程曲线图，其中（a）为回合累计回报及100回合滑动均值曲线，（b）为安全成功率与碰撞率随训练回合演化曲线；
- **图 5**（`fig5_ablation_comparison.jpg`）：图5为不同策略在500回合动态障碍物评测中的消融对比统计图，其中（a）为总体及五类分级场景安全成功率对比柱状图，（b）为平均最小安全余量及对应碰撞率对比柱状图；
- **图 6**（`fig6_guard_ep0007_comparison.jpg`）：图6为典型终点封堵动态绕行场景（回合7）中三种方法的避障过程对比图，其中（a）为水平面运动轨迹与绕行子目标对比，（b）为末端高度随步数变化曲线，（c）为末端与障碍物安全余量演化及风险中断阈值对比，（d）为末端距目标距离变化曲线；
- **图 7**（`fig7_cross_trajectory_comparison.jpg`）：图7为典型横穿动态障碍物场景（回合60）中三种方法（本文完整方法、中间对照与传统基线）的避障过程对比图，其中（a）为水平面运动轨迹对比，（b）为末端高度随步数变化曲线，（c）为末端与障碍物安全余量演化及风险中断阈值对比，（d）为末端距目标距离变化曲线。

---

## 三、单图质检明细

- **图 1 (`fig1_overall_flowchart.jpg`)**：PASS（文件大小 `2125.5 KB`，实测 `13.90 × 17.87 cm`，目标 `13.9 × 17.9 cm`）
- **图 2 (`fig2_dual_branch_network.jpg`)**：PASS（文件大小 `852.7 KB`，实测 `13.61 × 9.39 cm`，目标 `13.6 × 9.4 cm`）
- **图 3 (`fig3_subgoal_correction.jpg`)**：PASS（文件大小 `652.9 KB`，实测 `13.61 × 7.71 cm`，目标 `13.6 × 7.7 cm`）
- **图 4 (`fig4_training_convergence.jpg`)**：PASS（文件大小 `882.0 KB`，实测 `14.03 × 6.73 cm`，目标 `14.0 × 6.7 cm`）
- **图 5 (`fig5_ablation_comparison.jpg`)**：PASS（文件大小 `1059.6 KB`，实测 `14.03 × 6.79 cm`，目标 `14.0 × 6.8 cm`）
- **图 6 (`fig6_guard_ep0007_comparison.jpg`)**：PASS（文件大小 `1458.1 KB`，实测 `14.03 × 11.69 cm`，目标 `14.0 × 11.7 cm`）
- **图 7 (`fig7_cross_trajectory_comparison.jpg`)**：PASS（文件大小 `1353.6 KB`，实测 `14.03 × 11.69 cm`，目标 `14.0 × 11.7 cm`）
