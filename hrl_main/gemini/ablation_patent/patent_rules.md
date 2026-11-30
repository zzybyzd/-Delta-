# Delta 机器人动态避障发明专利附图绘制硬性规范（`patent_rules.md`）

> 本规范沉淀自《7 幅专利附图规格书》、项目参考文档（`hrl_main/gemini/数据分析与特征提取/专利写作规范 v2017`、`例子/说明书附图.pdf` 与 `【姓名】2026秋-课程报告-说明书.docx` 内置专利附图）及实测源码/数据校验结果。所有绘图脚本、矢量源文件与质检流程必须无条件遵守本规范。

---

## 一、不可触碰红线（Hard Redlines）

1. **只读保护原始资产**：严禁修改、移动或覆盖任何原始训练代码（`hrl_main.py` 等）、模型权重（`saved_models/*.pth`）及原始实验数据文件（`hrl_main/gemini/test1/`、`hrl_main/gemini/ablation_patent/`、`hrl_main/gemini/hrl5_*`）。
2. **严禁引入废弃/对照外数据**：严禁将以下任意标识符或对应实验数据混入任何附图、图例、注释或清单中：
   - `hrl6`
   - `testcal`
   - `HRL-8` / `PT-HRL v2`
   - `hrl5_best_low_only`
3. **严禁使用生成式 AI 生图模型**：所有附图必须采用确定性程序化绘制（图 1～图 3 采用精确厘米/像素排版 HTML + SVG 经无头浏览器渲染 + Pillow 后处理；图 4～图 7 采用 Matplotlib + Pillow 基于真实本地数据绘制）。
4. **严禁伪造或插值实验数据**：图 4～图 7 的所有曲线、柱状图数值、轨迹点、子目标点与碰撞时刻必须 100% 读取自本地真实日志文件，并在绘图脚本中执行跨文件一致性断言（`assert`）。

---

## 二、全局图像物理与色彩规范

| 规范项 | 硬性要求 | 机器校验标准 |
| :--- | :--- | :--- |
| **最终格式** | `.jpg`（JPEG） | 扩展名为 `.jpg`，Pillow 可正常读取 |
| **色彩模式** | **严格纯黑白/灰度**（严禁任何 RGB 彩色像素） | Pillow 显式 `img.convert("L")`，最终文件 `mode == "L"`；若以 RGB 读入需满足全像素 `R == G == B` |
| **分辨率元数据** | 精确写入 **`600 × 600 DPI`**（国知局 200~600 DPI 印刷级上限） | `img.info["dpi"] == (600, 600)`；保存参数 `quality=99, subsampling=0` |
| **物理打印尺寸** | **`宽 <= 16.5 cm` 且 `高 <= 24.5 cm`** | `px_w / 600 * 2.54 <= 16.5` 且 `px_h / 600 * 2.54 <= 24.5` |
| **画布精度控制** | 固定目标厘米画布（禁用 `bbox_inches='tight'` 导致尺寸漂移） | 精确像素尺寸 `round(cm / 2.54 * 600)`，宋体笔画增重 + 压黑微锐化 |
| **矢量备份** | 全部 7 幅图同步输出 `.svg` 矢量源文件 | 保存至 `patent_figures/vector_backup/`（便于必要时直接导入 Word/Visio 微调） |

---

## 三、字体、排版与图内禁止项

1. **字体规范**（对照《专利写作规范》与 `例子/说明书附图.pdf`）：
   - **中文**：宋体（Windows `SimSun`）；
   - **英文、数字、数学变量与单位**：`Times New Roman`；
   - **Matplotlib 配置**：`plt.rcParams['axes.unicode_minus'] = False`、`plt.rcParams['mathtext.fontset'] = 'stix'`，确保负号正常显示、数学变量采用斜体、物理单位（如 `mm`、`%`）采用正体；
   - **字号层级**：
     - 坐标轴刻度：`8.5 ~ 9.0 pt`；
     - 坐标轴标签：`9.5 ~ 10.0 pt`；
     - 图例文字：`8.5 ~ 9.0 pt`；
     - 框图文字：`9.5 ~ 11.0 pt`（图 1 兼作摘要附图，须确保缩至 1/4 页后文字依然清晰锐利）。
2. **图内严格禁止项**：
   - **禁止**在图片内部书写“图 1”“图 2”等总图号或中文总标题（由 Word 说明书附图页统一编排）；
   - **禁止**在图片顶部添加“说明书附图”页眉或页码；
   - 多子图仅在子图下方或左上角标注 `(a)`、`(b)`、`(c)`、`(d)`。

---

## 四、视觉风格参照基准（源自项目参考图库）

1. **图 1（总体流程图）**——参照 `例子/说明书附图.pdf`（第 1 页）、`专利写作规范 v2017`（第 13～15 页）及 `【姓名】2026秋-课程报告-说明书.docx` 内置流程图（`image150.png`）：
   - 顶部与底部可配简洁的圆角胶囊节点（`开始` / `结束`）或直接清晰起止，左侧预留约 `1.8 cm` 栏位居中标注 `步骤一`～`步骤五`；
   - 贯穿整宽的水平细虚线清晰分隔 5 个横向步骤区域；
   - 右侧主体采用纯黑直角边框白底矩形框（线宽 `1.2 pt`）、实心黑色三角箭头自上而下居中串联，步骤四配简洁虚线反馈箭头标 `迭代至收敛`；
   - 文字高度精炼、字号饱满、留白充裕，缩至 1/4 页（摘要附图）仍清晰无糊字。
2. **图 2（双分支风险门控网络结构图）**——参照 `【姓名】2026秋-课程报告-说明书.docx` 控制框图（`image154.png`）：
   - 横向左到右数据流布局，纯黑白/浅灰边框直角模块框、圆形算子符号节点（$\otimes$、$\odot$）、斜体 Times New Roman 张量符号（$h_g$、$h_o$、$g_{\mathrm{risk}}$、$h_{\mathrm{inter}}$）紧邻对应连线且不压线；
   - 拓扑维度严格对齐 `hrl_main.py` 中 `PolicyNet` 源码实现。
3. **图 3（局部坐标系十选项与三级安全修正图）**——参照 `【姓名】2026秋-课程报告-说明书.docx` 空间几何矢量图（`image151.png`）：
   - 左右双子图 `(a)` 与 `(b)`；
   - `(a)` 采用清晰的 3D 透视矢量坐标轴 $(u, v, w)$ 与椭圆侧绕圆环（选项 1～8，每 $45^\circ$ 均布）、直达选项 0 与反障碍物退避选项 9；
   - `(b)` 清晰展示安全工作空间虚线盒（$x,y \in [-130, 130]\text{ mm}, z \in [-345, -271]\text{ mm}$）、最大可达圆（$\rho_{\max} K \delta$）与障碍物包络+推离裕度圆（$16.0 + 5.0 = 21.0\text{ mm}$）下的 ① 距离缩放 → ② 边界裁剪 → ③ 障碍物推离与二次裁剪全流程。
4. **图 4～图 7（实验数据与轨迹对比图）**——参照 `例子/说明书附图.pdf`（第 4 页纯黑白监测图）：
   - 纯黑白/灰度出版级矢量绘图，无彩色元素，线型、填充与标记在全套附图中严格统一：

| 方法 / 元素 | 曲线样式 | 柱状图填充样式 |
| :--- | :--- | :--- |
| **本文完整方法 (`hrl5_best`)** | 纯黑实线 `color='black', linestyle='-', linewidth=1.8` | 深灰无斜线 `facecolor='#4D4D4D', edgecolor='black'` |
| **中间对照 (`flat26`)** | 深灰虚线 `color='#404040', linestyle='--', linewidth=1.4` | 浅灰斜线 `facecolor='#BDBDBD', hatch='///', edgecolor='black'` |
| **传统基线 (`flat21_base`)** | 中灰点划线 `color='#737373', linestyle='-.', linewidth=1.3` | 白色交叉线 `facecolor='white', hatch='xxx', edgecolor='black'` |
| **动态障碍物轨迹 / 包络** | 浅灰点线 `color='#808080', linestyle=':', linewidth=1.2` | — |

---

## 五、7 幅附图目标尺寸与数据源映射清单

> 以下所有本地数据源均位于 `c:\19039\Desktop\训练代码\Delta\PPO\hrl_main\gemini\` 下（均已实测验证存在且数据完整）。

| 编号 | 文件名（`patent_figures/`） | 物理尺寸 (cm)（适配说明书 14.65 cm 版心） | 目标像素 (600 DPI) | 矢量备份 | 数据源 / 代码依据 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 图 1 | `fig1_overall_flowchart.jpg` | `13.90 × 17.87` | `3283 × 4221` | `.svg` | 总体 5 步流程规范 + 参考流程图风格 |
| 图 2 | `fig2_dual_branch_network.jpg` | `13.61 × 9.39` | `3215 × 2218` | `.svg` | `hrl_main/gemini/hrl_main.py` (`PolicyNet`) |
| 图 3 | `fig3_subgoal_correction.jpg` | `13.61 × 7.71` | `3215 × 1821` | `.svg` | `hrl_main/gemini/hrl_main.py` (`SubgoalSpace`) + `hrl5_config.json` |
| 图 4 | `fig4_training_convergence.jpg` | `14.03 × 6.73` | `3314 × 1590` | `.svg` | `hrl5_return.xlsx` + `hrl5_success_record.json` |
| 图 5 | `fig5_ablation_comparison.jpg` | `14.03 × 6.79` | `3314 × 1604` | `.svg` | `ablation_patent/ablation_summary.json` + `test1/test1_summary.json` |
| 图 6 | `fig6_guard_ep0007_comparison.jpg` | `14.03 × 11.69` | `3314 × 2761` | `.svg` | `ablation_patent/trajectories/ep0007_guard_trajectories.csv` + `test1/test1_trajectories.csv` (ep=7) |
| 图 7 | `fig7_cross_trajectory_comparison.jpg` | `14.03 × 11.69` | `3314 × 2761` | `.svg` | `ablation_patent/_cache/flat21_base_ep500_seed20261120_real.pkl` (ep=60) + `test1/test1_trajectories.csv` (ep=60) + `hrl5_best` pkl 交叉校验 |

---

## 六、强制双重质检闭环

1. **机器指标质检（`verify_patent_figures.py`）**：
   - 逐张校验 `.jpg` 可读性、灰度模式 `L`（无彩色像素）、`dpi == (200, 200)`、`宽 <= 16.5 cm` 且 `高 <= 24.5 cm`；
   - 检查 `vector_backup/` 下图 1～图 3 的 `.svg` 文件完整存在；
   - 生成 `patent_figures/figure_manifest.md` 与 `patent_figures/_preview_contact_sheet.png`（2×4 预览拼图，含图 1 的 1/4 页缩略可读性检验栏）。
2. **多模态人工/AI 视觉自检**：
   - 逐张读取审阅 7 张最终 JPG 及 2×4 总览拼图；
   - 重点排查：中文乱码/缺字、框内文字溢出、箭头压字、公式/单位格式错误、图例遮挡曲线、图 1 缩至 1/4 页时的清晰度；
   - 凡发现任何瑕疵，立即调整坐标/字号重绘并重新通过机器+视觉双检，直至 7 张图全部零瑕疵通过。
