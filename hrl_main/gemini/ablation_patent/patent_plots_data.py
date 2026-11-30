# -*- coding: utf-8 -*-
"""
Delta 机器人动态避障发明专利实验数据附图生成脚本（图 4～图 7）
严格遵循 patent_rules.md：
- 100% 读取本地真实日志数据并执行跨文件一致性断言（assert）
- 严禁混入 hrl6 / testcal / HRL-8 / PT-HRL v2 / hrl5_best_low_only
- 严禁图内出现总图号（图4、图5等）或“说明书附图”页眉；子图仅标 (a)(b)(c)(d)
- 严格纯黑白/灰度（Pillow convert("L")），精确 200x200 DPI，quality=95, subsampling=0
- 禁用 bbox_inches='tight'，精确控制目标厘米与像素尺寸
- 中文宋体 (SimSun)，英文/数字/单位 Times New Roman，数学符号 STIX
"""

from __future__ import annotations

import io
import json
import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter


# ==============================================================================
# 路径与全局规范常量
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_data_root() -> Path:
    """自动定位包含 hrl5_return.xlsx 的真实数据目录（兼容项目根目录与 ablation_patent 子目录）。"""
    candidates = [
        PROJECT_ROOT / "hrl_main" / "gemini",
        PROJECT_ROOT,
        PROJECT_ROOT.parent,
        PROJECT_ROOT.parent.parent / "hrl_main" / "gemini",
    ]
    for cand in candidates:
        if (cand / "hrl5_return.xlsx").is_file():
            return cand
    raise FileNotFoundError(f"未能定位 hrl5_return.xlsx，已检查: {candidates}")


DATA_ROOT = _resolve_data_root()
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "patent_figures"

TARGET_DPI = 600
FORBIDDEN_TOKENS = ("hrl6", "testcal", "HRL-8", "PT-HRL v2", "hrl5_best_low_only")

# 严格统一的纯黑白/灰度绘图样式（对齐 patent_rules.md，600 DPI 下适度加粗以增强墨黑锐度）
STYLE_HRL = dict(color="black", linestyle="-", linewidth=2.0)
STYLE_FLAT26 = dict(color="#404040", linestyle="--", linewidth=1.6)
STYLE_FLAT21 = dict(color="#737373", linestyle="-.", linewidth=1.5)
STYLE_OBS = dict(color="#808080", linestyle=":", linewidth=1.35)

BAR_FLAT21 = dict(facecolor="white", edgecolor="black", hatch="xxx", linewidth=0.95)
BAR_FLAT26 = dict(facecolor="#BDBDBD", edgecolor="black", hatch="///", linewidth=0.95)
BAR_HRL = dict(facecolor="#4D4D4D", edgecolor="black", hatch=None, linewidth=0.95)


def configure_matplotlib() -> None:
    """配置符合专利绘图规范的字体、刻度与线条样式。"""
    plt.rcParams.update({
        "font.family": ["Times New Roman", "STIXGeneral", "SimSun"],
        "font.serif": ["Times New Roman", "STIXGeneral", "SimSun"],
        "font.sans-serif": ["SimSun"],
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.95,
        "axes.edgecolor": "black",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "grid.color": "#D4D4D4",
        "grid.linestyle": ":",
        "grid.linewidth": 0.75,
        "hatch.linewidth": 0.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _cm_to_px(cm: float, dpi: int = TARGET_DPI) -> int:
    return int(round(cm / 2.54 * dpi))


def _assert_no_forbidden_text(fig: plt.Figure) -> None:
    """检查整张图内所有文本节点，确保不含任何禁止标识符或总图号。"""
    all_texts: List[str] = []
    for txt in fig.findobj(matplotlib.text.Text):
        s = txt.get_text()
        if s:
            all_texts.append(s)
    combined = "\n".join(all_texts)
    for tok in FORBIDDEN_TOKENS:
        assert tok.lower() not in combined.lower(), f"发现禁止标识符: {tok}"
    for bad in ("说明书附图", "图4", "图 4", "图5", "图 5", "图6", "图 6", "图7", "图 7"):
        assert bad not in combined, f"发现禁止图内标题/图号: {bad}"


def _enhance_plot_grayscale(gray: Image.Image) -> Image.Image:
    """对 600 DPI 数据图执行轻度文字压黑与微锐化，同时完整保留浅灰底线与灰阶柱状图层次。"""
    arr = np.asarray(gray, dtype=np.float32)
    # 压黑暗文字/坐标轴/深色曲线区域 (<160)，保护浅灰填充 (#BDBDBD=189) 与浅灰原始回报线 (#CCCCCC=204)
    dark_mask = arr < 160.0
    t = np.clip(arr / 160.0, 0.0, 1.0)
    darkened = np.power(t, 1.42) * 160.0
    out = np.where(dark_mask, darkened, arr)
    out = np.where(out >= 249.0, 255.0, out)
    enhanced = Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), mode="L")
    enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=1.0, percent=105, threshold=3))
    arr2 = np.asarray(enhanced, dtype=np.uint8)
    arr2 = np.where(arr2 >= 249, 255, arr2)
    return Image.fromarray(arr2, mode="L")


def save_patent_jpg(
    fig: plt.Figure,
    out_path: Path,
    width_cm: float,
    height_cm: float,
    dpi: int = TARGET_DPI,
) -> Path:
    """将 Matplotlib 图以 600 DPI 印刷级精度原生渲染、同步导出 SVG 矢量备份，并保存为纯灰度 600 DPI JPG。"""
    _assert_no_forbidden_text(fig)
    target_w = _cm_to_px(width_cm, dpi)
    target_h = _cm_to_px(height_cm, dpi)

    # 同步保存 SVG 矢量备份（方便必要时直接插入 Word 或导入 Visio 微调）
    vec_dir = out_path.parent / "vector_backup"
    vec_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(vec_dir / f"{out_path.stem}.svg"), format="svg", facecolor="white")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)

    img = Image.open(buf)
    gray = img.convert("L")
    if gray.size != (target_w, target_h):
        gray = gray.resize((target_w, target_h), Image.Resampling.LANCZOS)
    gray = _enhance_plot_grayscale(gray)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gray.save(str(out_path), format="JPEG", dpi=(dpi, dpi), quality=99, subsampling=0)

    # 落地后二次校验
    with Image.open(str(out_path)) as chk:
        assert chk.mode == "L", f"输出色彩模式非 L: {chk.mode}"
        assert chk.size == (target_w, target_h), f"落地像素尺寸异常: {chk.size}"
        saved_dpi = chk.info.get("dpi")
        assert saved_dpi is not None and round(saved_dpi[0]) == dpi and round(saved_dpi[1]) == dpi, (
            f"落地 DPI 异常: {saved_dpi}"
        )
    return out_path


def _create_exact_figure(width_cm: float, height_cm: float, dpi: int = TARGET_DPI) -> plt.Figure:
    """按目标像素精确反推英寸尺寸，避免浮点舍入导致 1px 偏移。"""
    w_px = _cm_to_px(width_cm, dpi)
    h_px = _cm_to_px(height_cm, dpi)
    return plt.figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)


def _add_subplot_label(ax: plt.Axes, label: str, y_offset: float = -0.23) -> None:
    """在子图下方居中标注 (a)/(b)/(c)/(d)。"""
    ax.text(
        0.5,
        y_offset,
        label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9.5,
        color="black",
    )


def _style_axis_box(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.85)


# ==============================================================================
# 图 4：训练收敛过程与固定种子定期评估曲线（15.0 cm × 7.2 cm -> 1181 × 567 px）
# ==============================================================================
def generate_fig4(output_dir: Path) -> Path:
    ret_path = DATA_ROOT / "hrl5_return.xlsx"
    rec_path = DATA_ROOT / "hrl5_success_record.json"

    df_ret = pd.read_excel(ret_path)
    assert len(df_ret) == 6000, f"hrl5_return.xlsx 行数应为 6000，实测 {len(df_ret)}"
    for col in ("episode", "moving_avg_return", "raw_return"):
        assert col in df_ret.columns, f"缺少列: {col}"

    episodes = df_ret["episode"].to_numpy(dtype=float)
    raw_ret = df_ret["raw_return"].to_numpy(dtype=float)
    roll100 = df_ret["raw_return"].rolling(100, min_periods=1).mean().to_numpy(dtype=float)

    with open(rec_path, "r", encoding="utf-8") as f:
        rec = json.load(f)
    eval_hist = rec["eval_history"]
    assert len(eval_hist) == 12, f"eval_history 应为 12 个评估点，实测 {len(eval_hist)}"

    eval_eps = np.array([row["episode"] for row in eval_hist], dtype=float)
    eval_sr = np.array([row["safe_success_rate"] * 100.0 for row in eval_hist], dtype=float)
    eval_cr = np.array([row["collision_rate"] * 100.0 for row in eval_hist], dtype=float)

    idx_best = int(np.argmax(eval_sr))
    assert int(eval_eps[idx_best]) == 4000, f"最佳模型回合应为 4000，实测 {eval_eps[idx_best]}"
    assert np.isclose(eval_sr[idx_best], 100.0, atol=1e-9), f"最佳安全成功率应为 100%，实测 {eval_sr[idx_best]}"
    assert np.isclose(eval_cr[idx_best], 0.0, atol=1e-9), f"最佳点碰撞率应为 0%，实测 {eval_cr[idx_best]}"

    fig = _create_exact_figure(14.03, 6.73)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(left=0.088, right=0.982, top=0.945, bottom=0.225, wspace=0.255)

    # (a) 训练回报收敛曲线
    _style_axis_box(ax1, grid_axis="both")
    ax1.plot(
        episodes, raw_ret,
        color="#CCCCCC", linewidth=0.45, alpha=0.65,
        label="原始回合回报", zorder=2,
    )
    ax1.plot(
        episodes, roll100,
        color="black", linewidth=1.6,
        label="100回合滑动均值", zorder=3,
    )
    ax1.set_xlim(0, 6000)
    ax1.set_xticks([0, 1000, 2000, 3000, 4000, 5000, 6000])
    ax1.set_ylim(-305, 72)
    ax1.set_yticks([-300, -240, -180, -120, -60, 0, 60])
    ax1.set_xlabel("训练回合数", labelpad=4)
    ax1.set_ylabel("回合累计回报", labelpad=4)
    leg1 = ax1.legend(
        loc="lower right", frameon=True, facecolor="white",
        edgecolor="#999999", framealpha=0.95, borderpad=0.35,
        handlelength=1.8, handletextpad=0.5, fontsize=8.5,
    )
    leg1.get_frame().set_linewidth(0.6)
    _add_subplot_label(ax1, "(a)", y_offset=-0.245)

    # (b) 固定种子定期评估安全成功率与碰撞率
    _style_axis_box(ax2, grid_axis="both")
    ax2.axvline(4000, color="#666666", linestyle=":", linewidth=1.0, zorder=1)
    ax2.plot(
        eval_eps, eval_sr,
        color="black", linestyle="-", linewidth=1.6,
        marker="o", markersize=4.5, markerfacecolor="black", markeredgecolor="black",
        label="安全成功率 (%)", zorder=4,
    )
    ax2.plot(
        eval_eps, eval_cr,
        color="#555555", linestyle="--", linewidth=1.35,
        marker="^", markersize=5.0, markerfacecolor="white",
        markeredgecolor="#555555", markeredgewidth=1.0,
        label="碰撞率 (%)", zorder=3,
    )
    ax2.annotate(
        "最佳模型：100.0%",
        xy=(3970, 98.8),
        xytext=(2750, 76.0),
        ha="center",
        va="center",
        fontsize=8.5,
        color="black",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor="#888888", linewidth=0.6),
        arrowprops=dict(arrowstyle="->", color="black", linewidth=0.9, shrinkA=2, shrinkB=3),
        zorder=5,
    )
    ax2.set_xlim(200, 6250)
    ax2.set_xticks([1000, 2000, 3000, 4000, 5000, 6000])
    ax2.set_ylim(-6, 112)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("训练回合数", labelpad=4)
    ax2.set_ylabel("评估指标 (%)", labelpad=4)
    leg2 = ax2.legend(
        loc="center left", bbox_to_anchor=(0.03, 0.44),
        frameon=True, facecolor="white", edgecolor="#999999",
        framealpha=0.95, borderpad=0.35, handlelength=2.0,
        handletextpad=0.5, fontsize=8.5,
    )
    leg2.get_frame().set_linewidth(0.6)
    _add_subplot_label(ax2, "(b)", y_offset=-0.245)

    out_path = output_dir / "fig4_training_convergence.jpg"
    return save_patent_jpg(fig, out_path, 14.03, 6.73)


# ==============================================================================
# 图 5：五级动态障碍物同场景配对消融对比（15.5 cm × 7.5 cm -> 1220 × 591 px）
# ==============================================================================
def _load_fig5_verified_data() -> Dict[str, dict]:
    ab_path = DATA_ROOT / "ablation_patent" / "ablation_summary.json"
    t1_path = DATA_ROOT / "test1" / "test1_summary.json"

    with open(ab_path, "r", encoding="utf-8") as f:
        ab = json.load(f)
    with open(t1_path, "r", encoding="utf-8") as f:
        t1 = json.load(f)

    # 强制同场景配对协议断言
    assert ab["protocol"]["n_episodes"] == 500
    assert ab["protocol"]["seed"] == 20261120
    assert t1["test_settings"]["n_episodes"] == 500
    assert t1["test_settings"]["seed"] == 20261120

    # 显式过滤，只读取合法对照模型，严禁引入 hrl5_best_low_only 等废弃模型
    ab_hrl = ab["models"]["hrl5_best"]["summary"]
    t1_hrl = t1["models"]["hrl5_best"]["summary"]
    flat21 = ab["models"]["flat21_base"]["summary"]
    flat26 = t1["models"]["flat26"]["summary"]

    # 跨文件完全一致断言
    for metric in ("safe_success_rate", "collision_rate", "mean_min_clearance"):
        assert np.isclose(ab_hrl[metric], t1_hrl[metric], atol=1e-12), (
            f"hrl5_best 跨文件 {metric} 不一致: {ab_hrl[metric]} vs {t1_hrl[metric]}"
        )
    levels = ("easy", "medium", "hard", "cross", "guard")
    for lvl in levels:
        assert ab_hrl["by_level"][lvl]["n"] == t1_hrl["by_level"][lvl]["n"]
        assert np.isclose(
            ab_hrl["by_level"][lvl]["safe_success_rate"],
            t1_hrl["by_level"][lvl]["safe_success_rate"],
            atol=1e-12,
        ), f"hrl5_best 跨文件 by_level[{lvl}] 不一致"

    return {
        "flat21_base": flat21,
        "flat26": flat26,
        "hrl5_best": ab_hrl,
    }


def generate_fig5(output_dir: Path) -> Path:
    data = _load_fig5_verified_data()
    levels = ["easy", "medium", "hard", "cross", "guard"]
    group_labels = ["总体", "简单\n(easy)", "中等\n(medium)", "困难\n(hard)", "横穿\n(cross)", "终点封堵\n(guard)"]

    def _rates(summary: dict) -> List[float]:
        return [summary["safe_success_rate"] * 100.0] + [
            summary["by_level"][lvl]["safe_success_rate"] * 100.0 for lvl in levels
        ]

    sr_flat21 = _rates(data["flat21_base"])
    sr_flat26 = _rates(data["flat26"])
    sr_hrl = _rates(data["hrl5_best"])

    clr_vals = [
        data["flat21_base"]["mean_min_clearance"],
        data["flat26"]["mean_min_clearance"],
        data["hrl5_best"]["mean_min_clearance"],
    ]
    coll_vals = [
        data["flat21_base"]["collision_rate"] * 100.0,
        data["flat26"]["collision_rate"] * 100.0,
        data["hrl5_best"]["collision_rate"] * 100.0,
    ]

    fig = _create_exact_figure(14.03, 6.79)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.68, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    fig.subplots_adjust(left=0.088, right=0.985, top=0.845, bottom=0.235, wspace=0.27)

    # (a) 总体及五级障碍物安全成功率分组柱状图
    _style_axis_box(ax1, grid_axis="y")
    x = np.arange(len(group_labels), dtype=float)
    w = 0.235
    offsets = (-0.275, 0.0, 0.275)

    b1 = ax1.bar(x + offsets[0], sr_flat21, width=w, label="传统基线", zorder=3, **BAR_FLAT21)
    b2 = ax1.bar(x + offsets[1], sr_flat26, width=w, label="中间对照", zorder=3, **BAR_FLAT26)
    b3 = ax1.bar(x + offsets[2], sr_hrl, width=w, label="本文方法", zorder=3, **BAR_HRL)

    # 在每根柱顶居中标注 1 位小数百分比；若同组内相邻柱顶高度接近，做轻微错层确保零重叠
    for i in range(len(group_labels)):
        vals = [sr_flat21[i], sr_flat26[i], sr_hrl[i]]
        xs = [x[i] + offsets[0], x[i] + offsets[1], x[i] + offsets[2]]
        # 计算每根柱的标注纵向偏移
        y_pads = [0.85, 0.85, 0.85]
        if abs(vals[1] - vals[2]) < 4.5:
            # 中间柱与右侧柱高度接近时，右侧柱略抬高，避免 99.2 与 100.0 / 100.0 与 100.0 横向擦碰
            y_pads[1] = 0.85
            y_pads[2] = 3.9
        if abs(vals[0] - vals[1]) < 4.5:
            y_pads[0] = 3.9
        for xi, vi, pad in zip(xs, vals, y_pads):
            ax1.text(
                xi,
                vi + pad,
                f"{vi:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.7,
                color="black",
                zorder=5,
            )

    ax1.set_xlim(-0.56, len(group_labels) - 0.44)
    ax1.set_xticks(x)
    ax1.set_xticklabels(group_labels, fontsize=7.9)
    ax1.set_ylim(40, 110.5)
    ax1.set_yticks([40, 50, 60, 70, 80, 90, 100])
    ax1.set_ylabel("安全成功率 (%)", labelpad=4)
    _add_subplot_label(ax1, "(a)", y_offset=-0.275)

    # (b) 平均最小安全余量与总碰撞率对比
    _style_axis_box(ax2, grid_axis="y")
    xb = np.arange(3, dtype=float)
    bar_styles = (BAR_FLAT21, BAR_FLAT26, BAR_HRL)
    method_names = ["传统基线", "中间对照", "本文方法"]
    for i in range(3):
        ax2.bar(xb[i], clr_vals[i], width=0.48, zorder=3, **bar_styles[i])
        ax2.text(
            xb[i],
            clr_vals[i] + 0.55,
            f"{clr_vals[i]:.2f} mm\n(碰撞{coll_vals[i]:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.2,
            linespacing=1.18,
            color="black",
            zorder=5,
        )

    ax2.set_xlim(-0.62, 2.62)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(method_names, fontsize=8.0)
    ax2.set_ylim(0, 25.8)
    ax2.set_yticks([0, 5, 10, 15, 20, 25])
    ax2.set_ylabel("平均最小安全余量 (mm)", labelpad=4)
    _add_subplot_label(ax2, "(b)", y_offset=-0.275)

    # 顶部共享水平图例
    legend_handles = [
        Patch(label="传统基线", **BAR_FLAT21),
        Patch(label="中间对照", **BAR_FLAT26),
        Patch(label="本文方法", **BAR_HRL),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.975),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#999999",
        framealpha=1.0,
        columnspacing=2.0,
        handlelength=2.2,
        handletextpad=0.6,
        borderpad=0.35,
        fontsize=8.8,
    )
    leg.get_frame().set_linewidth(0.65)

    out_path = output_dir / "fig5_ablation_comparison.jpg"
    return save_patent_jpg(fig, out_path, 14.03, 6.79)


# ==============================================================================
# 图 6 & 图 7 共用同构 2x2 轨迹对比绘制框架（15.0 cm × 12.5 cm -> 1181 × 984 px）
# ==============================================================================
def _plot_2x2_trajectory_comparison(
    out_path: Path,
    df_hrl: pd.DataFrame,
    df_flat26: pd.DataFrame,
    df_flat21: pd.DataFrame,
    target_xyz: Tuple[float, float, float],
    legend_labels: Dict[str, str],
    panel_a_cfg: dict,
    panel_b_cfg: dict,
    panel_c_cfg: dict,
    panel_d_cfg: dict,
    show_detour_subgoals: bool,
) -> Path:
    fig = _create_exact_figure(14.03, 11.69)
    axes = fig.subplots(2, 2)
    ax_xy, ax_z = axes[0, 0], axes[0, 1]
    ax_clr, ax_dist = axes[1, 0], axes[1, 1]
    fig.subplots_adjust(left=0.095, right=0.975, top=0.970, bottom=0.205, wspace=0.255, hspace=0.415)

    tx, ty, tz = target_xyz
    start_x, start_y = float(df_hrl["ee_x"].iloc[0]), float(df_hrl["ee_y"].iloc[0])

    # 碰撞行（flat21_base 与 flat26）
    c_f21 = df_flat21[df_flat21["collision"] == True].iloc[0]
    c_f26 = df_flat26[df_flat26["collision"] == True].iloc[0]
    t_c21 = int(c_f21["t"])
    t_c26 = int(c_f26["t"])
    t_hrl_end = int(df_hrl["t"].iloc[-1])

    # 合法非零选项（绕行/退避）过滤：注意先排除 NaN
    detour_mask = df_hrl["option"].notna() & (df_hrl["option"] != 0)
    df_detour = df_hrl[detour_mask]

    # ---------- (a) 水平面运动轨迹俯视图 ----------
    _style_axis_box(ax_xy, grid_axis="both")
    ax_xy.set_aspect("equal", adjustable="box")

    # 障碍物路径（完整周期取最长轨迹 hrl5_best 的障碍物位置）
    ax_xy.plot(df_hrl["obstacle_x"], df_hrl["obstacle_y"], zorder=2, **STYLE_OBS)

    # 三模型末端轨迹
    ax_xy.plot(df_flat21["ee_x"], df_flat21["ee_y"], zorder=3, **STYLE_FLAT21)
    ax_xy.plot(df_flat26["ee_x"], df_flat26["ee_y"], zorder=4, **STYLE_FLAT26)
    ax_xy.plot(df_hrl["ee_x"], df_hrl["ee_y"], zorder=5, **STYLE_HRL)

    # 起点与目标点（+ 5 mm 成功圆）
    ax_xy.scatter([start_x], [start_y], s=26, color="black", marker="o", zorder=7)
    ax_xy.scatter([tx], [ty], s=78, color="black", marker="*", zorder=8)
    ax_xy.add_patch(
        Circle((tx, ty), radius=5.0, facecolor="none", edgecolor="black", linestyle="--", linewidth=0.8, zorder=6)
    )

    # 绕行子目标空心菱形（若存在）
    if show_detour_subgoals and len(df_detour) > 0:
        uniq_sg = df_detour[["subgoal_x", "subgoal_y"]].dropna().drop_duplicates()
        ax_xy.scatter(
            uniq_sg["subgoal_x"],
            uniq_sg["subgoal_y"],
            s=42,
            marker="D",
            facecolor="white",
            edgecolor="black",
            linewidths=1.2,
            zorder=8,
        )

    # 碰撞位置 X 标记 + 16 mm 碰撞包络虚线圆（圆心在碰撞时刻障碍物位置）
    for row_c, tag_cfg in (
        (c_f21, panel_a_cfg["coll_f21_tag"]),
        (c_f26, panel_a_cfg["coll_f26_tag"]),
    ):
        ex, ey = float(row_c["ee_x"]), float(row_c["ee_y"])
        ox, oy = float(row_c["obstacle_x"]), float(row_c["obstacle_y"])
        ax_xy.add_patch(
            Circle((ox, oy), radius=16.0, facecolor="none", edgecolor="#666666", linestyle="--", linewidth=0.85, zorder=3)
        )
        ax_xy.scatter([ex], [ey], s=48, marker="X", color="black", zorder=9)
        ax_xy.annotate(
            tag_cfg["text"],
            xy=(ex, ey),
            xytext=tag_cfg["xytext"],
            fontsize=7.6,
            color="black",
            ha=tag_cfg.get("ha", "center"),
            va=tag_cfg.get("va", "center"),
            arrowprops=dict(arrowstyle="->", color="#444444", linewidth=0.7, shrinkA=1, shrinkB=3),
            zorder=10,
        )

    # 起点/目标点微标
    ax_xy.annotate(
        "起点",
        xy=(start_x, start_y),
        xytext=panel_a_cfg["start_xytext"],
        fontsize=7.8,
        color="black",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#555555", linewidth=0.65, shrinkA=1, shrinkB=3),
        zorder=10,
    )
    ax_xy.annotate(
        "目标",
        xy=(tx, ty),
        xytext=panel_a_cfg["target_xytext"],
        fontsize=7.8,
        color="black",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#555555", linewidth=0.65, shrinkA=1, shrinkB=4),
        zorder=10,
    )
    if show_detour_subgoals and "subgoal_tag" in panel_a_cfg and len(df_detour) > 0:
        sg0 = df_detour[["subgoal_x", "subgoal_y"]].dropna().iloc[0]
        sg_cfg = panel_a_cfg["subgoal_tag"]
        ax_xy.annotate(
            sg_cfg["text"],
            xy=(float(sg0["subgoal_x"]), float(sg0["subgoal_y"])),
            xytext=sg_cfg["xytext"],
            fontsize=7.6,
            color="black",
            ha=sg_cfg.get("ha", "center"),
            va=sg_cfg.get("va", "center"),
            arrowprops=dict(arrowstyle="->", color="black", linewidth=0.75, shrinkA=1, shrinkB=4),
            zorder=10,
        )

    ax_xy.set_xlim(*panel_a_cfg["xlim"])
    ax_xy.set_ylim(*panel_a_cfg["ylim"])
    if "xticks" in panel_a_cfg:
        ax_xy.set_xticks(panel_a_cfg["xticks"])
    if "yticks" in panel_a_cfg:
        ax_xy.set_yticks(panel_a_cfg["yticks"])
    ax_xy.set_xlabel("\U0001D465 (mm)", labelpad=3)
    ax_xy.set_ylabel("\U0001D466 (mm)", labelpad=3)
    _add_subplot_label(ax_xy, "(a)", y_offset=-0.24)

    # ---------- (b) 末端高度 z 随时间步变化 ----------
    _style_axis_box(ax_z, grid_axis="both")
    ax_z.axhline(tz, color="#555555", linestyle=":", linewidth=0.95, zorder=1)
    ax_z.plot(df_hrl["t"], df_hrl["obstacle_z"], zorder=2, **STYLE_OBS)
    ax_z.plot(df_flat21["t"], df_flat21["ee_z"], zorder=3, **STYLE_FLAT21)
    ax_z.plot(df_flat26["t"], df_flat26["ee_z"], zorder=4, **STYLE_FLAT26)
    ax_z.plot(df_hrl["t"], df_hrl["ee_z"], zorder=5, **STYLE_HRL)

    ax_z.scatter([t_c21], [float(c_f21["ee_z"])], s=42, marker="X", color="black", zorder=7)
    ax_z.scatter([t_c26], [float(c_f26["ee_z"])], s=42, marker="X", color="black", zorder=7)
    ax_z.text(
        panel_b_cfg["tz_label_x"],
        tz + panel_b_cfg.get("tz_label_dy", 2.0),
        f"目标高度 ({int(round(tz))} mm)",
        fontsize=7.6,
        color="#333333",
        ha=panel_b_cfg.get("tz_label_ha", "left"),
        va="bottom",
    )

    ax_z.set_xlim(*panel_b_cfg["xlim"])
    ax_z.set_ylim(*panel_b_cfg["ylim"])
    ax_z.set_xlabel("步数", labelpad=3)
    ax_z.set_ylabel("高度 \U0001D467 (mm)", labelpad=3)
    _add_subplot_label(ax_z, "(b)", y_offset=-0.24)

    # ---------- (c) 安全余量随时间步变化 ----------
    _style_axis_box(ax_clr, grid_axis="both")
    ax_clr.axhline(0.0, color="black", linestyle="-", linewidth=0.95, zorder=2)
    ax_clr.axhline(25.0, color="#777777", linestyle="--", linewidth=0.9, zorder=1)

    for df_m, st in ((df_flat21, STYLE_FLAT21), (df_flat26, STYLE_FLAT26), (df_hrl, STYLE_HRL)):
        valid = df_m[df_m["clearance"].notna()]
        ax_clr.plot(valid["t"], valid["clearance"], zorder=4, **st)

    if show_detour_subgoals and len(df_detour) > 0:
        det_valid = df_detour[df_detour["clearance"].notna()]
        ax_clr.scatter(det_valid["t"], det_valid["clearance"], s=20, color="black", marker="o", zorder=6)

    ax_clr.scatter([t_c21], [float(c_f21["clearance"])], s=44, marker="X", color="black", zorder=7)
    ax_clr.scatter([t_c26], [float(c_f26["clearance"])], s=44, marker="X", color="black", zorder=7)

    # 参考线文字标注
    ax_clr.text(
        panel_c_cfg["zero_label_x"],
        panel_c_cfg.get("zero_label_y", 1.2),
        "碰撞线 (0 mm)",
        fontsize=7.5,
        color="black",
        ha=panel_c_cfg.get("zero_label_ha", "left"),
        va="bottom",
    )
    ax_clr.text(
        panel_c_cfg["risk_label_x"],
        panel_c_cfg.get("risk_label_y", 26.2),
        panel_c_cfg.get("risk_label_text", "风险中断阈值 (25 mm)"),
        fontsize=7.5,
        color="#444444",
        ha=panel_c_cfg.get("risk_label_ha", "right"),
        va=panel_c_cfg.get("risk_label_va", "bottom"),
        linespacing=1.15,
        zorder=5,
    )

    for ann in panel_c_cfg.get("annotations", []):
        ax_clr.annotate(
            ann["text"],
            xy=ann["xy"],
            xytext=ann["xytext"],
            ha=ann.get("ha", "center"),
            va=ann.get("va", "center"),
            fontsize=7.6,
            color="black",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="#999999", linewidth=0.55),
            arrowprops=dict(arrowstyle="->", color="black", linewidth=0.8, shrinkA=1, shrinkB=3),
            zorder=9,
        )

    ax_clr.set_xlim(*panel_c_cfg["xlim"])
    ax_clr.set_ylim(*panel_c_cfg["ylim"])
    ax_clr.set_xlabel("步数", labelpad=3)
    ax_clr.set_ylabel("安全余量 (mm)", labelpad=3)
    _add_subplot_label(ax_clr, "(c)", y_offset=-0.24)

    # ---------- (d) 距目标距离随时间步变化 ----------
    _style_axis_box(ax_dist, grid_axis="both")
    ax_dist.axhline(5.0, color="#555555", linestyle="--", linewidth=0.9, zorder=1)
    ax_dist.plot(df_flat21["t"], df_flat21["dist_goal"], zorder=3, **STYLE_FLAT21)
    ax_dist.plot(df_flat26["t"], df_flat26["dist_goal"], zorder=4, **STYLE_FLAT26)
    ax_dist.plot(df_hrl["t"], df_hrl["dist_goal"], zorder=5, **STYLE_HRL)

    ax_dist.scatter([t_c21], [float(c_f21["dist_goal"])], s=42, marker="X", color="black", zorder=7)
    ax_dist.scatter([t_c26], [float(c_f26["dist_goal"])], s=42, marker="X", color="black", zorder=7)
    final_dist = float(df_hrl["dist_goal"].iloc[-1])
    ax_dist.scatter([t_hrl_end], [final_dist], s=26, color="black", marker="o", zorder=7)

    ax_dist.text(
        panel_d_cfg["succ_label_x"],
        panel_d_cfg.get("succ_label_y", 6.8),
        "成功半径 (5 mm)",
        fontsize=7.5,
        color="#333333",
        ha=panel_d_cfg.get("succ_label_ha", "left"),
        va="bottom",
    )
    if "reach_ann" in panel_d_cfg:
        ra = panel_d_cfg["reach_ann"]
        ax_dist.annotate(
            ra["text"],
            xy=(t_hrl_end, final_dist),
            xytext=ra["xytext"],
            ha=ra.get("ha", "right"),
            va=ra.get("va", "center"),
            fontsize=7.6,
            color="black",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="#999999", linewidth=0.55),
            arrowprops=dict(arrowstyle="->", color="black", linewidth=0.8, shrinkA=1, shrinkB=3),
            zorder=9,
        )

    ax_dist.set_xlim(*panel_d_cfg["xlim"])
    ax_dist.set_ylim(*panel_d_cfg["ylim"])
    ax_dist.set_xlabel("步数", labelpad=3)
    ax_dist.set_ylabel("距目标距离 (mm)", labelpad=3)
    _add_subplot_label(ax_dist, "(d)", y_offset=-0.24)

    # ---------- 底部统一水平图例 ----------
    handles = [
        Line2D([0], [0], label=legend_labels["hrl"], **STYLE_HRL),
        Line2D([0], [0], label=legend_labels["flat26"], **STYLE_FLAT26),
        Line2D([0], [0], label=legend_labels["flat21"], **STYLE_FLAT21),
        Line2D([0], [0], label=legend_labels["obs"], **STYLE_OBS),
    ]
    if show_detour_subgoals and "detour" in legend_labels:
        handles.append(
            Line2D(
                [0], [0],
                color="none",
                marker="D",
                markersize=5.6,
                markerfacecolor="white",
                markeredgecolor="black",
                markeredgewidth=1.1,
                label=legend_labels["detour"],
            )
        )
    handles.append(
        Line2D(
            [0], [0],
            color="none",
            marker="X",
            markersize=6.2,
            markerfacecolor="black",
            markeredgecolor="black",
            label=legend_labels["collision"],
        )
    )

    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.008),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#999999",
        framealpha=1.0,
        columnspacing=1.5,
        handlelength=2.1,
        handletextpad=0.5,
        labelspacing=0.40,
        borderpad=0.35,
        fontsize=8.3,
    )
    leg.get_frame().set_linewidth(0.65)

    return save_patent_jpg(fig, out_path, 14.03, 11.69)


# ==============================================================================
# 图 6：终点封堵场景（guard, Episode 7）三模型轨迹与安全余量对比
# ==============================================================================
def generate_fig6(output_dir: Path) -> Path:
    ep7_ab_path = DATA_ROOT / "ablation_patent" / "trajectories" / "ep0007_guard_trajectories.csv"
    t1_traj_path = DATA_ROOT / "test1" / "test1_trajectories.csv"

    df_ab = pd.read_csv(ep7_ab_path)
    df_t1_all = pd.read_csv(t1_traj_path)
    # 显式过滤，剔除 hrl5_best_low_only
    df_t1 = df_t1_all[(df_t1_all["episode"] == 7) & (df_t1_all["model"].isin(["hrl5_best", "flat26"]))].copy()

    df_hrl_ab = df_ab[df_ab["model"] == "hrl5_best"].sort_values("t").reset_index(drop=True)
    df_f21 = df_ab[df_ab["model"] == "flat21_base"].sort_values("t").reset_index(drop=True)
    df_hrl_t1 = df_t1[df_t1["model"] == "hrl5_best"].sort_values("t").reset_index(drop=True)
    df_f26 = df_t1[df_t1["model"] == "flat26"].sort_values("t").reset_index(drop=True)

    # 强制跨文件一致性断言
    assert len(df_hrl_ab) == 55 and int(df_hrl_ab["t"].iloc[-1]) == 54
    assert len(df_hrl_t1) == 55 and int(df_hrl_t1["t"].iloc[-1]) == 54
    assert np.isclose(df_hrl_ab["clearance"].min(), 5.935789, atol=1e-4)
    assert np.isclose(df_hrl_t1["clearance"].min(), 5.935789, atol=1e-4)
    for col in ("t", "option", "ee_x", "ee_y", "ee_z", "obstacle_x", "obstacle_y", "obstacle_z", "clearance", "dist_goal"):
        assert np.allclose(
            df_hrl_ab[col].to_numpy(dtype=float),
            df_hrl_t1[col].to_numpy(dtype=float),
            atol=1e-6,
            equal_nan=True,
        ), f"Episode 7 hrl5_best 跨文件列 {col} 不一致"

    assert int(df_f21[df_f21["collision"] == True].iloc[0]["t"]) == 37
    assert int(df_f26[df_f26["collision"] == True].iloc[0]["t"]) == 42

    target_xyz = (
        float(df_hrl_ab["target_x"].iloc[0]),
        float(df_hrl_ab["target_y"].iloc[0]),
        float(df_hrl_ab["target_z"].iloc[0]),
    )

    out_path = output_dir / "fig6_guard_ep0007_comparison.jpg"
    return _plot_2x2_trajectory_comparison(
        out_path=out_path,
        df_hrl=df_hrl_ab,
        df_flat26=df_f26,
        df_flat21=df_f21,
        target_xyz=target_xyz,
        legend_labels={
            "hrl": "本文方法 (安全到达, 54步)",
            "flat26": "中间对照 (碰撞, \U0001D461=42)",
            "flat21": "传统基线 (碰撞, \U0001D461=37)",
            "obs": "障碍物路径",
            "detour": "绕行子目标",
            "collision": "碰撞位置",
        },
        panel_a_cfg=dict(
            xlim=(-94, 14),
            ylim=(-88, 12),
            xticks=[-80, -60, -40, -20, 0],
            yticks=[-80, -60, -40, -20, 0],
            start_xytext=(-14, 5),
            target_xytext=(-24, -56),
            coll_f21_tag=dict(text="\U0001D461=37", xytext=(-21, -43), ha="left", va="center"),
            coll_f26_tag=dict(text="\U0001D461=42", xytext=(-80, -17), ha="center", va="bottom"),
            subgoal_tag=dict(text="绕行子目标", xytext=(-65, -77.5), ha="center", va="top"),
        ),
        panel_b_cfg=dict(
            xlim=(0, 60),
            ylim=(-355, -264),
            tz_label_x=2.0,
            tz_label_dy=-7.8,
            tz_label_ha="left",
        ),
        panel_c_cfg=dict(
            xlim=(0, 62),
            ylim=(-8, 66),
            zero_label_x=2.0,
            zero_label_y=1.6,
            zero_label_ha="left",
            risk_label_x=60.8,
            risk_label_y=26.3,
            risk_label_ha="right",
            risk_label_text="风险中断阈值\n(25 mm)",
            annotations=[
                dict(
                    text="绕行重规划\n(\U0001D461=29~32)",
                    xy=(30.5, 25.0),
                    xytext=(30.5, 51.0),
                    ha="center",
                    va="center",
                ),
                dict(
                    text="最小余量\n5.94 mm",
                    xy=(54, 6.2),
                    xytext=(54.5, 17.5),
                    ha="center",
                    va="center",
                ),
            ],
        ),
        panel_d_cfg=dict(
            xlim=(0, 60),
            ylim=(-2, 105),
            succ_label_x=2.0,
            succ_label_y=7.2,
            succ_label_ha="left",
            reach_ann=dict(
                text="\U0001D461=54 安全到达\n(3.59 mm)",
                xytext=(15.5, 22.0),
                ha="center",
                va="center",
            ),
        ),
        show_detour_subgoals=True,
    )


# ==============================================================================
# 图 7：横穿场景（cross, Episode 60, seed=20261180）三模型轨迹与安全余量对比
# ==============================================================================
def generate_fig7(output_dir: Path) -> Path:
    f21_pkl_path = DATA_ROOT / "ablation_patent" / "_cache" / "flat21_base_ep500_seed20261120_real.pkl"
    hrl_pkl_path = DATA_ROOT / "ablation_patent" / "_cache" / "hrl5_best_ep500_seed20261120_real.pkl"
    t1_traj_path = DATA_ROOT / "test1" / "test1_trajectories.csv"

    with open(f21_pkl_path, "rb") as f:
        p_f21 = pickle.load(f)
    with open(hrl_pkl_path, "rb") as f:
        p_hrl = pickle.load(f)

    row_f21 = p_f21["rows"][60]
    row_hrl = p_hrl["rows"][60]
    assert row_f21["episode"] == 60 and row_f21["seed"] == 20261180 and row_f21["obstacle_curriculum_level"] == "cross"
    assert row_hrl["episode"] == 60 and row_hrl["seed"] == 20261180 and row_hrl["obstacle_curriculum_level"] == "cross"

    df_f21 = pd.DataFrame(p_f21["trajs"][60]).sort_values("t").reset_index(drop=True)
    df_hrl_pkl = pd.DataFrame(p_hrl["trajs"][60]).sort_values("t").reset_index(drop=True)

    df_t1_all = pd.read_csv(t1_traj_path)
    # 显式过滤，严禁引入 hrl5_best_low_only
    df_t1 = df_t1_all[(df_t1_all["episode"] == 60) & (df_t1_all["model"].isin(["hrl5_best", "flat26"]))].copy()
    df_hrl_csv = df_t1[df_t1["model"] == "hrl5_best"].sort_values("t").reset_index(drop=True)
    df_f26 = df_t1[df_t1["model"] == "flat26"].sort_values("t").reset_index(drop=True)

    # 强制跨文件（pkl vs test1_trajectories.csv）一致性断言
    assert len(df_hrl_csv) == 44 and int(df_hrl_csv["t"].iloc[-1]) == 43
    assert len(df_hrl_pkl) == 44 and int(df_hrl_pkl["t"].iloc[-1]) == 43
    assert np.isclose(row_hrl["min_obstacle_clearance"], 4.708672, atol=1e-4)
    assert np.isclose(df_hrl_csv["clearance"].min(), 4.708672, atol=1e-4)
    assert np.isclose(row_f21["min_obstacle_clearance"], -4.375295, atol=1e-4)
    assert np.isclose(df_f26["clearance"].min(), -5.442528, atol=1e-4)

    for col in ("t", "ee_x", "ee_y", "ee_z", "obstacle_x", "obstacle_y", "obstacle_z", "clearance", "dist_goal"):
        assert np.allclose(
            df_hrl_pkl[col].to_numpy(dtype=float),
            df_hrl_csv[col].to_numpy(dtype=float),
            atol=1e-6,
            equal_nan=True,
        ), f"Episode 60 hrl5_best 跨文件列 {col} 不一致"

    assert int(df_f21[df_f21["collision"] == True].iloc[0]["t"]) == 27
    assert int(df_f26[df_f26["collision"] == True].iloc[0]["t"]) == 28

    # 确认 ep 60 中 hrl5_best 无非零绕行选项
    non_zero_opt = df_hrl_csv[df_hrl_csv["option"].notna() & (df_hrl_csv["option"] != 0)]
    has_detour = len(non_zero_opt) > 0
    assert not has_detour, "预期 ep 60 为直达模式底层双分支避障"

    target_xyz = (
        float(row_hrl["target_x"]),
        float(row_hrl["target_y"]),
        float(row_hrl["target_z"]),
    )

    out_path = output_dir / "fig7_cross_trajectory_comparison.jpg"
    return _plot_2x2_trajectory_comparison(
        out_path=out_path,
        df_hrl=df_hrl_csv,
        df_flat26=df_f26,
        df_flat21=df_f21,
        target_xyz=target_xyz,
        legend_labels={
            "hrl": "本文方法 (安全到达, 43步)",
            "flat26": "中间对照 (碰撞, \U0001D461=28)",
            "flat21": "传统基线 (碰撞, \U0001D461=27)",
            "obs": "障碍物路径",
            "collision": "碰撞位置",
        },
        panel_a_cfg=dict(
            xlim=(-18, 82),
            ylim=(-12, 82),
            xticks=[-10, 0, 20, 40, 60, 80],
            yticks=[0, 20, 40, 60, 80],
            start_xytext=(-6, 12),
            target_xytext=(20, 70),
            coll_f21_tag=dict(text="\U0001D461=27", xytext=(26, 26), ha="right", va="center"),
            coll_f26_tag=dict(text="\U0001D461=28", xytext=(64, 34), ha="center", va="bottom"),
        ),
        panel_b_cfg=dict(
            xlim=(0, 46),
            ylim=(-354, -264),
            tz_label_x=1.5,
            tz_label_dy=-7.5,
            tz_label_ha="left",
        ),
        panel_c_cfg=dict(
            xlim=(0, 46),
            ylim=(-10, 68),
            zero_label_x=1.5,
            zero_label_y=1.6,
            zero_label_ha="left",
            risk_label_x=1.5,
            risk_label_y=23.5,
            risk_label_ha="left",
            risk_label_va="top",
            risk_label_text="风险中断阈值\n(25 mm)",
            annotations=[
                dict(
                    text="动态避障\n最小余量 4.71 mm",
                    xy=(28, 4.9),
                    xytext=(31.0, 54.0),
                    ha="center",
                    va="center",
                ),
            ],
        ),
        panel_d_cfg=dict(
            xlim=(0, 46),
            ylim=(-2, 116),
            succ_label_x=1.5,
            succ_label_y=7.5,
            succ_label_ha="left",
            reach_ann=dict(
                text="\U0001D461=43 安全到达\n(4.79 mm)",
                xytext=(21.0, 26.0),
                ha="center",
                va="center",
            ),
        ),
        show_detour_subgoals=False,
    )


def generate_all(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> List[str]:
    """生成全部 4 幅专利实验数据附图（图 4～图 7）并返回输出路径列表。"""
    configure_matplotlib()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        generate_fig4(out_dir),
        generate_fig5(out_dir),
        generate_fig6(out_dir),
        generate_fig7(out_dir),
    ]
    for p in outputs:
        print(f"[OK] Generated: {p}")
    return [str(p) for p in outputs]


if __name__ == "__main__":
    generate_all(DEFAULT_OUTPUT_DIR)
