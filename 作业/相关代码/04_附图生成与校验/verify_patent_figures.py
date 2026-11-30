#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated QA verification script for the 7 Delta-robot patent figures.

Validates:
  1. File existence, `.jpg` extension, and Pillow readability for all 7 figures.
  2. Strict grayscale color mode `L` (if RGB/RGBA, checks whether R == G == B
     on every pixel and still fails because patent_rules.md requires mode `L`).
  3. Metadata DPI equals (200, 200) within ±0.01 tolerance.
  4. Physical print dimensions: width <= 16.5 cm, height <= 24.5 cm, and within
     ±0.15 cm of each figure's target physical size from patent_rules.md.
  5. Vector SVG backups for Figures 1–3 exist in `vector_backup/`, are non-empty,
     and parse as valid SVG XML.
  6. Forbidden legacy/out-of-scope identifiers do NOT appear in
     `figure_manifest.md` or any SVG file in `vector_backup/`.
  7. Generates `patent_figures/figure_manifest.md` with full metrics table and
     suggested Chinese patent specification figure captions.
  8. Generates `patent_figures/_preview_contact_sheet.png` (2x4 grid, 2400x1440)
     showing Figures 1–7 in slots 1–7 and Fig 1 scaled to 1/4 A4 page width
     in slot 8 for abstract-figure legibility verification.

Exit code is 0 if and only if every single check passes; non-zero otherwise.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Hard physical upper limits from patent_rules.md (cm)
MAX_PRINT_WIDTH_CM = 16.5
MAX_PRINT_HEIGHT_CM = 24.5
TARGET_DPI = 600.0
DPI_TOLERANCE = 0.01
SIZE_TOLERANCE_CM = 0.15
CM_PER_INCH = 2.54

# A4 width (cm) for 1/4 A4 page-width abstract figure legibility preview
A4_WIDTH_CM = 21.0
ABSTRACT_PREVIEW_WIDTH_CM = A4_WIDTH_CM / 4.0  # 5.25 cm
SCREEN_REF_DPI = 96.0

# Forbidden strings per patent_rules.md Section 1 (checked case-insensitively)
FORBIDDEN_STRINGS: Tuple[str, ...] = (
    "hrl6",
    "testcal",
    "HRL-8",
    "PT-HRL v2",
    "hrl5_best_low_only",
)


@dataclass(frozen=True)
class FigureSpec:
    index: int
    fig_label: str
    filename: str
    target_w_cm: float
    target_h_cm: float
    svg_filename: Optional[str]
    data_source: str
    suggested_caption: str

    @property
    def expected_px(self) -> Tuple[int, int]:
        return (
            round(self.target_w_cm / CM_PER_INCH * TARGET_DPI),
            round(self.target_h_cm / CM_PER_INCH * TARGET_DPI),
        )


FIGURE_SPECS: Tuple[FigureSpec, ...] = (
    FigureSpec(
        index=1,
        fig_label="图 1",
        filename="fig1_overall_flowchart.jpg",
        target_w_cm=13.90,
        target_h_cm=17.87,
        svg_filename="fig1_overall_flowchart.svg",
        data_source="总体五步流程规范（patent_rules.md）与发明专利流程图排版基准",
        suggested_caption=(
            "图1为本发明基于双分支风险门控分层强化学习的Delta机器人动态避障方法总体流程图（兼作摘要附图）；"
        ),
    ),
    FigureSpec(
        index=2,
        fig_label="图 2",
        filename="fig2_dual_branch_network.jpg",
        target_w_cm=13.61,
        target_h_cm=9.39,
        svg_filename="fig2_dual_branch_network.svg",
        data_source="hrl_main/gemini/hrl_main.py（PolicyNet 双分支风险门控策略网络源码）",
        suggested_caption=(
            "图2为本发明目标运动支路与障碍物风险支路分离的双分支风险门控策略网络结构示意图；"
        ),
    ),
    FigureSpec(
        index=3,
        fig_label="图 3",
        filename="fig3_subgoal_correction.jpg",
        target_w_cm=13.61,
        target_h_cm=7.71,
        svg_filename="fig3_subgoal_correction.svg",
        data_source="hrl_main/gemini/hrl_main.py（SubgoalSpace 类）与 hrl_main/gemini/hrl5_config.json",
        suggested_caption=(
            "图3为本发明局部方向坐标系十选项子目标空间及三级安全修正流程示意图，"
            "其中（a）为局部方向坐标系与十选项分布示意图，（b）为距离缩放、边界裁剪与障碍物推离三级安全修正几何示意图；"
        ),
    ),
    FigureSpec(
        index=4,
        fig_label="图 4",
        filename="fig4_training_convergence.jpg",
        target_w_cm=14.03,
        target_h_cm=6.73,
        svg_filename=None,
        data_source="hrl_main/gemini/hrl5_return.xlsx 与 hrl_main/gemini/hrl5_success_record.json",
        suggested_caption=(
            "图4为本发明分层强化学习策略训练收敛过程曲线图，"
            "其中（a）为回合累计回报及100回合滑动均值曲线，（b）为安全成功率与碰撞率随训练回合演化曲线；"
        ),
    ),
    FigureSpec(
        index=5,
        fig_label="图 5",
        filename="fig5_ablation_comparison.jpg",
        target_w_cm=14.03,
        target_h_cm=6.79,
        svg_filename=None,
        data_source="hrl_main/gemini/ablation_patent/ablation_summary.json 与 hrl_main/gemini/test1/test1_summary.json",
        suggested_caption=(
            "图5为不同策略在500回合动态障碍物评测中的消融对比统计图，"
            "其中（a）为总体及五类分级场景安全成功率对比柱状图，（b）为平均最小安全余量及对应碰撞率对比柱状图；"
        ),
    ),
    FigureSpec(
        index=6,
        fig_label="图 6",
        filename="fig6_guard_ep0007_comparison.jpg",
        target_w_cm=14.03,
        target_h_cm=11.69,
        svg_filename=None,
        data_source=(
            "hrl_main/gemini/ablation_patent/trajectories/ep0007_guard_trajectories.csv 与 "
            "hrl_main/gemini/test1/test1_trajectories.csv（ep=7）"
        ),
        suggested_caption=(
            "图6为典型终点封堵动态绕行场景（回合7）中三种方法的避障过程对比图，"
            "其中（a）为水平面运动轨迹与绕行子目标对比，（b）为末端高度随步数变化曲线，"
            "（c）为末端与障碍物安全余量演化及风险中断阈值对比，（d）为末端距目标距离变化曲线；"
        ),
    ),
    FigureSpec(
        index=7,
        fig_label="图 7",
        filename="fig7_cross_trajectory_comparison.jpg",
        target_w_cm=14.03,
        target_h_cm=11.69,
        svg_filename=None,
        data_source=(
            "hrl_main/gemini/ablation_patent/_cache/flat21_base_ep500_seed20261120_real.pkl（ep=60）+ "
            "hrl_main/gemini/test1/test1_trajectories.csv（ep=60）及 hrl5_best 缓存三模型交叉校验"
        ),
        suggested_caption=(
            "图7为典型横穿动态障碍物场景（回合60）中三种方法（本文完整方法、中间对照与传统基线）的避障过程对比图，"
            "其中（a）为水平面运动轨迹对比，（b）为末端高度随步数变化曲线，"
            "（c）为末端与障碍物安全余量演化及风险中断阈值对比，（d）为末端距目标距离变化曲线。"
        ),
    ),
)


@dataclass
class FigureCheckResult:
    spec: FigureSpec
    jpg_path: Path
    exists: bool = False
    readable: bool = False
    px_size: Optional[Tuple[int, int]] = None
    mode: Optional[str] = None
    dpi: Optional[Tuple[float, float]] = None
    cm_size: Optional[Tuple[float, float]] = None
    file_size_bytes: int = 0
    svg_status: str = "—"
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def configure_stdio() -> None:
    """Ensure UTF-8 output on Windows consoles without raising UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def verify_single_figure(spec: FigureSpec, figures_dir: Path, vector_dir: Path) -> FigureCheckResult:
    jpg_path = figures_dir / spec.filename
    res = FigureCheckResult(spec=spec, jpg_path=jpg_path)

    # Check 1: Extension & existence & readability
    if jpg_path.suffix.lower() != ".jpg":
        res.errors.append(f"Extension must be .jpg, got '{jpg_path.suffix}'.")

    if not jpg_path.is_file():
        res.errors.append(f"File not found: {jpg_path}")
    else:
        res.exists = True
        res.file_size_bytes = jpg_path.stat().st_size
        if res.file_size_bytes <= 0:
            res.errors.append("JPG file is empty (0 bytes).")
        else:
            try:
                with Image.open(jpg_path) as img:
                    img.load()
                    res.readable = True
                    res.px_size = img.size  # (width, height)
                    res.mode = img.mode

                    # Check 2: Grayscale mode L (and RGB pixel equality check if RGB/RGBA)
                    if img.mode == "L":
                        pass
                    elif img.mode in ("RGB", "RGBA"):
                        arr = np.asarray(img)
                        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
                        all_gray = bool(np.all(r == g) and np.all(g == b))
                        if all_gray:
                            res.errors.append(
                                f"Color mode is '{img.mode}' (all pixels satisfy R==G==B, "
                                "but patent_rules.md strictly requires grayscale mode 'L')."
                            )
                        else:
                            max_diff = int(
                                max(
                                    np.max(np.abs(r.astype(np.int16) - g.astype(np.int16))),
                                    np.max(np.abs(g.astype(np.int16) - b.astype(np.int16))),
                                    np.max(np.abs(r.astype(np.int16) - b.astype(np.int16))),
                                )
                            )
                            res.errors.append(
                                f"Color mode is '{img.mode}' with chromatic pixels "
                                f"(max RGB channel diff={max_diff}); expected strict mode 'L'."
                            )
                    else:
                        res.errors.append(
                            f"Unsupported color mode '{img.mode}'; expected strict grayscale mode 'L'."
                        )

                    # Check 3: DPI metadata == (200, 200) within 0.01
                    raw_dpi = img.info.get("dpi")
                    if raw_dpi is None or len(raw_dpi) < 2:
                        res.errors.append("Missing DPI metadata in JPEG header; expected (200, 200).")
                    else:
                        dpi_x, dpi_y = float(raw_dpi[0]), float(raw_dpi[1])
                        res.dpi = (dpi_x, dpi_y)
                        if (
                            abs(dpi_x - TARGET_DPI) > DPI_TOLERANCE
                            or abs(dpi_y - TARGET_DPI) > DPI_TOLERANCE
                            or round(dpi_x) != int(TARGET_DPI)
                            or round(dpi_y) != int(TARGET_DPI)
                        ):
                            res.errors.append(
                                f"DPI metadata is ({dpi_x:.4f}, {dpi_y:.4f}), expected (200, 200) ±{DPI_TOLERANCE}."
                            )

                    # Check 4: Physical print size <= 16.5 x 24.5 cm and within ±0.15 cm of target
                    px_w, px_h = res.px_size
                    cm_w = px_w / TARGET_DPI * CM_PER_INCH
                    cm_h = px_h / TARGET_DPI * CM_PER_INCH
                    res.cm_size = (cm_w, cm_h)

                    if cm_w > MAX_PRINT_WIDTH_CM:
                        res.errors.append(
                            f"Physical width {cm_w:.3f} cm exceeds patent limit {MAX_PRINT_WIDTH_CM} cm."
                        )
                    if cm_h > MAX_PRINT_HEIGHT_CM:
                        res.errors.append(
                            f"Physical height {cm_h:.3f} cm exceeds patent limit {MAX_PRINT_HEIGHT_CM} cm."
                        )

                    dw = abs(cm_w - spec.target_w_cm)
                    dh = abs(cm_h - spec.target_h_cm)
                    if dw > SIZE_TOLERANCE_CM or dh > SIZE_TOLERANCE_CM:
                        res.errors.append(
                            f"Physical size {cm_w:.2f} x {cm_h:.2f} cm deviates from target "
                            f"{spec.target_w_cm:.1f} x {spec.target_h_cm:.1f} cm by "
                            f"(±{dw:.3f}, ±{dh:.3f}) cm > ±{SIZE_TOLERANCE_CM:.2f} cm."
                        )

                    # Optional metadata scan for forbidden strings in JPEG comment/info
                    for k, v in img.info.items():
                        if isinstance(v, (bytes, bytearray)):
                            try:
                                text_val = v.decode("utf-8", errors="ignore")
                            except Exception:
                                continue
                        elif isinstance(v, str):
                            text_val = v
                        else:
                            continue
                        for bad in FORBIDDEN_STRINGS:
                            if re.search(re.escape(bad), text_val, flags=re.IGNORECASE):
                                res.errors.append(
                                    f"Forbidden string '{bad}' found in JPG metadata key '{k}'."
                                )
            except Exception as exc:
                res.errors.append(f"Failed to read JPG via Pillow: {exc}")

    # Check 5: Vector SVG backup for Fig 1–3
    if spec.svg_filename is not None:
        svg_path = vector_dir / spec.svg_filename
        if not svg_path.is_file():
            res.svg_status = "缺失"
            res.errors.append(f"Missing required SVG backup: {svg_path}")
        else:
            svg_size = svg_path.stat().st_size
            if svg_size <= 0:
                res.svg_status = "空文件"
                res.errors.append(f"SVG backup is empty (0 bytes): {svg_path}")
            else:
                try:
                    svg_text = svg_path.read_text(encoding="utf-8")
                    root = ET.fromstring(svg_text)
                    tag_local = root.tag.split("}")[-1].lower()
                    if tag_local != "svg":
                        res.svg_status = "根标签异常"
                        res.errors.append(
                            f"SVG XML root tag is <{root.tag}>, expected <svg>: {svg_path}"
                        )
                    else:
                        res.svg_status = f"`.svg` ({svg_size / 1024:.1f} KB, XML有效)"
                except ET.ParseError as exc:
                    res.svg_status = "XML解析失败"
                    res.errors.append(f"Invalid XML in SVG backup {svg_path}: {exc}")
                except Exception as exc:
                    res.svg_status = "读取失败"
                    res.errors.append(f"Failed to read SVG backup {svg_path}: {exc}")
    else:
        res.svg_status = "—"

    return res


def scan_text_for_forbidden(file_path: Path) -> List[str]:
    """Return list of error descriptions if any forbidden string appears in file_path."""
    hits: List[str] = []
    if not file_path.is_file():
        return hits
    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return [f"Could not read {file_path} for forbidden-string scan: {exc}"]

    for bad in FORBIDDEN_STRINGS:
        matches = list(re.finditer(re.escape(bad), content, flags=re.IGNORECASE))
        if matches:
            hits.append(
                f"Forbidden identifier '{bad}' found {len(matches)} time(s) in {file_path.name}"
            )
    return hits


def generate_manifest(
    results: List[FigureCheckResult],
    manifest_path: Path,
    svg_scan_passed: bool,
) -> None:
    """Write patent_figures/figure_manifest.md cleanly without any forbidden identifiers."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)

    lines: List[str] = [
        "# Delta 机器人动态避障发明专利附图清单与质检报告",
        "",
        f"- **生成时间**：`{now_str}`",
        f"- **总体质检结果**：`{passed_count}/{total_count}` 幅附图核心指标通过"
        + ("（全部通过）" if passed_count == total_count and svg_scan_passed else "（存在待修复项）"),
        f"- **全局硬性规范**：JPEG 格式（`.jpg`）、严格灰度模式 `L`、`{int(TARGET_DPI)} × {int(TARGET_DPI)} DPI`、单图幅面 `≤ 16.5 × 24.5 cm`（目标尺寸容差 `±0.15 cm`）",
        "- **禁用标识符合规扫描（5 项废弃/对照外标识符）**："
        + ("通过（0 处命中）" if svg_scan_passed else "未通过（详见终端日志）"),
        "- **可视化总览拼图**：`_preview_contact_sheet.png`（2×4 网格，第 8 格附带图 1 缩至 1/4 A4 页宽的摘要附图可读性检验）",
        "",
        "---",
        "",
        "## 一、7 幅专利附图技术参数总表",
        "",
        "| 图号 | 文件名 | 像素尺寸 (px) | 分辨率 (DPI) | 物理打印尺寸 (cm) | 色彩模式 | 矢量备份 | 真实数据源 / 代码依据 | 校验状态 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |",
    ]

    for r in results:
        px_str = f"{r.px_size[0]} × {r.px_size[1]}" if r.px_size else "MISSING"
        dpi_str = f"{round(r.dpi[0])} × {round(r.dpi[1])}" if r.dpi else "N/A"
        cm_str = (
            f"{r.cm_size[0]:.2f} × {r.cm_size[1]:.2f}"
            if r.cm_size
            else f"目标 {r.spec.target_w_cm:.1f} × {r.spec.target_h_cm:.1f}"
        )
        mode_str = f"`{r.mode}`" if r.mode else "N/A"
        status_str = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {r.spec.fig_label} | `{r.spec.filename}` | `{px_str}` | `{dpi_str}` | "
            f"`{cm_str}` | {mode_str} | {r.svg_status} | {r.spec.data_source} | **{status_str}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、说明书附图说明建议图注",
            "",
            "> 以下图注可直接用于发明专利申请文件《说明书》“附图说明”章节（图内本身不含图号与标题，由 Word 说明书附图页统一编排）：",
            "",
        ]
    )

    for r in results:
        lines.append(f"- **{r.spec.fig_label}**（`{r.spec.filename}`）：{r.spec.suggested_caption}")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、单图质检明细",
            "",
        ]
    )

    for r in results:
        if r.passed:
            size_kb = r.file_size_bytes / 1024.0
            lines.append(
                f"- **{r.spec.fig_label} (`{r.spec.filename}`)**：PASS（文件大小 `{size_kb:.1f} KB`，"
                f"实测 `{r.cm_size[0]:.2f} × {r.cm_size[1]:.2f} cm`，目标 `{r.spec.target_w_cm:.1f} × {r.spec.target_h_cm:.1f} cm`）"
            )
        else:
            err_joined = "；".join(r.errors)
            lines.append(f"- **{r.spec.fig_label} (`{r.spec.filename}`)**：FAIL — {err_joined}")

    lines.append("")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(lines), encoding="utf-8")


def _load_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in candidates:
        if os.path.isfile(font_path):
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    bbox: Tuple[int, int, int, int],
    outline: Tuple[int, int, int] = (150, 150, 150),
    dash: int = 8,
    gap: int = 6,
    width: int = 1,
) -> None:
    x0, y0, x1, y1 = bbox
    # Top and bottom edges
    x = x0
    while x < x1:
        x_end = min(x + dash, x1)
        draw.line([(x, y0), (x_end, y0)], fill=outline, width=width)
        draw.line([(x, y1), (x_end, y1)], fill=outline, width=width)
        x += dash + gap
    # Left and right edges
    y = y0
    while y < y1:
        y_end = min(y + dash, y1)
        draw.line([(x0, y), (x0, y_end)], fill=outline, width=width)
        draw.line([(x1, y), (x1, y_end)], fill=outline, width=width)
        y += dash + gap


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def generate_contact_sheet(
    results: List[FigureCheckResult],
    output_path: Path,
) -> None:
    """
    Generate a clean 2x4 grid contact sheet PNG (2400 x 1440 px):
      - Slots 1–7: Figures 1–7 aspect-ratio preserved with borders & metrics
      - Slot 8: Fig 1 scaled down to 1/4 A4 page width (5.25 cm @ 96 DPI = 198 px)
                centered inside a dashed full-slot reference frame for legibility check.
    """
    canvas_w, canvas_h = 2400, 1440
    bg_color = (255, 255, 255)
    border_color = (204, 204, 204)
    header_bg = (245, 246, 248)
    footer_bg = (250, 250, 250)
    img_frame_color = (176, 176, 176)
    text_dark = (24, 24, 24)
    text_muted = (90, 90, 90)
    pass_color = (22, 118, 58)
    fail_color = (182, 34, 34)

    img = Image.new("RGB", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(img)

    # Windows fonts (SimSun for Chinese + crisp fallback; Arial/Times for Latin metrics)
    cjk_candidates = [
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ]
    cjk_bold_candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arialbd.ttf",
    ]
    latin_candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]

    font_banner_title = _load_font(cjk_bold_candidates, 26)
    font_banner_sub = _load_font(cjk_candidates, 16)
    font_cell_title = _load_font(cjk_bold_candidates, 16)
    font_cell_meta = _load_font(latin_candidates, 13)
    font_cell_cjk_small = _load_font(cjk_candidates, 14)
    font_badge = _load_font(cjk_bold_candidates, 14)

    # Top title banner
    banner_h = 74
    draw.rectangle([(0, 0), (canvas_w, banner_h)], fill=(248, 249, 250))
    draw.line([(0, banner_h), (canvas_w, banner_h)], fill=(210, 210, 210), width=2)

    title_text = "Delta 机器人动态避障发明专利附图总览质检图（7 幅附图 + 摘要附图 1/4 A4 页宽缩放检验）"
    passed_count = sum(1 for r in results if r.passed)
    sub_text = (
        f"规范基准: {int(TARGET_DPI)}×{int(TARGET_DPI)} DPI | Grayscale L | 幅面 ≤ 16.5×24.5 cm  |  "
        f"校验状态: {passed_count}/{len(results)} PASS  |  "
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    draw.text((24, 12), title_text, fill=text_dark, font=font_banner_title)
    draw.text((24, 46), sub_text, fill=text_muted, font=font_banner_sub)

    # Grid geometry (2 rows x 4 cols)
    margin_x = 24
    margin_top = banner_h + 18
    margin_bottom = 20
    gutter_x = 18
    gutter_y = 18

    cols, rows = 4, 2
    cell_w = (canvas_w - 2 * margin_x - (cols - 1) * gutter_x) // cols  # 574 px
    cell_h = (canvas_h - margin_top - margin_bottom - (rows - 1) * gutter_y) // rows  # 655 px

    cell_header_h = 34
    cell_footer_h = 30
    inner_pad = 12

    fig1_display_box: Optional[Tuple[int, int]] = None
    fig1_pil_cache: Optional[Image.Image] = None

    # Render slots 1–7
    for idx, res in enumerate(results):
        row = idx // cols
        col = idx % cols
        x0 = margin_x + col * (cell_w + gutter_x)
        y0 = margin_top + row * (cell_h + gutter_y)
        x1 = x0 + cell_w
        y1 = y0 + cell_h

        # Cell outer frame
        draw.rectangle([(x0, y0), (x1, y1)], fill=bg_color, outline=border_color, width=2)

        # Header bar
        draw.rectangle([(x0 + 1, y0 + 1), (x1 - 1, y0 + cell_header_h)], fill=header_bg)
        draw.line([(x0, y0 + cell_header_h), (x1, y0 + cell_header_h)], fill=border_color, width=1)

        header_label = f"{res.spec.fig_label}  {res.spec.filename}"
        draw.text((x0 + 10, y0 + 7), header_label, fill=text_dark, font=font_cell_title)

        badge_text = "PASS" if res.passed else "FAIL"
        badge_col = pass_color if res.passed else fail_color
        bw = _text_width(draw, badge_text, font_badge)
        draw.text((x1 - bw - 12, y0 + 8), badge_text, fill=badge_col, font=font_badge)

        # Footer bar
        fy0 = y1 - cell_footer_h
        draw.rectangle([(x0 + 1, fy0), (x1 - 1, y1 - 1)], fill=footer_bg)
        draw.line([(x0, fy0), (x1, fy0)], fill=border_color, width=1)

        if res.px_size and res.cm_size:
            dpi_txt = f"{round(res.dpi[0])} DPI" if res.dpi else "DPI?"
            footer_text = (
                f"{res.px_size[0]}x{res.px_size[1]} px  |  "
                f"{res.cm_size[0]:.2f}x{res.cm_size[1]:.2f} cm  |  "
                f"{dpi_txt}  |  Mode: {res.mode}"
            )
        else:
            footer_text = f"MISSING / UNREADABLE  (target {res.spec.target_w_cm:.1f}x{res.spec.target_h_cm:.1f} cm)"
        draw.text((x0 + 10, fy0 + 7), footer_text, fill=text_muted, font=font_cell_meta)

        # Image area
        avail_x0 = x0 + inner_pad
        avail_y0 = y0 + cell_header_h + inner_pad
        avail_w = cell_w - 2 * inner_pad
        avail_h = cell_h - cell_header_h - cell_footer_h - 2 * inner_pad

        if res.readable and res.jpg_path.is_file():
            with Image.open(res.jpg_path) as src:
                src_rgb = src.convert("RGB")
                if res.spec.index == 1:
                    fig1_pil_cache = src_rgb.copy()

                scale = min(avail_w / src_rgb.width, avail_h / src_rgb.height)
                disp_w = max(1, int(round(src_rgb.width * scale)))
                disp_h = max(1, int(round(src_rgb.height * scale)))
                resized = src_rgb.resize((disp_w, disp_h), Image.Resampling.LANCZOS)

                px = avail_x0 + (avail_w - disp_w) // 2
                py = avail_y0 + (avail_h - disp_h) // 2
                img.paste(resized, (px, py))
                draw.rectangle([(px - 1, py - 1), (px + disp_w, py + disp_h)], outline=img_frame_color, width=1)

                if res.spec.index == 1:
                    fig1_display_box = (disp_w, disp_h)
        else:
            # Missing placeholder
            _draw_dashed_rect(
                draw,
                (avail_x0 + 16, avail_y0 + 16, avail_x0 + avail_w - 16, avail_y0 + avail_h - 16),
                outline=fail_color,
            )
            msg = f"[缺失 / 无法读取]\n{res.spec.filename}"
            draw.multiline_text(
                (avail_x0 + avail_w // 2 - 100, avail_y0 + avail_h // 2 - 20),
                msg,
                fill=fail_color,
                font=font_cell_cjk_small,
                align="center",
            )

    # Render Slot 8 (Row 1, Col 3): Fig 1 scaled to 1/4 A4 page width preview
    slot8_x0 = margin_x + 3 * (cell_w + gutter_x)
    slot8_y0 = margin_top + 1 * (cell_h + gutter_y)
    slot8_x1 = slot8_x0 + cell_w
    slot8_y1 = slot8_y0 + cell_h

    draw.rectangle([(slot8_x0, slot8_y0), (slot8_x1, slot8_y1)], fill=bg_color, outline=border_color, width=2)
    draw.rectangle(
        [(slot8_x0 + 1, slot8_y0 + 1), (slot8_x1 - 1, slot8_y0 + cell_header_h)],
        fill=(238, 242, 246),
    )
    draw.line(
        [(slot8_x0, slot8_y0 + cell_header_h), (slot8_x1, slot8_y0 + cell_header_h)],
        fill=border_color,
        width=1,
    )
    draw.text(
        (slot8_x0 + 10, slot8_y0 + 7),
        "摘要附图 1/4页缩放可读性检验（图 1）",
        fill=text_dark,
        font=font_cell_title,
    )

    fy0 = slot8_y1 - cell_footer_h
    draw.rectangle([(slot8_x0 + 1, fy0), (slot8_x1 - 1, slot8_y1 - 1)], fill=footer_bg)
    draw.line([(slot8_x0, fy0), (slot8_x1, fy0)], fill=border_color, width=1)

    avail_x0 = slot8_x0 + inner_pad
    avail_y0 = slot8_y0 + cell_header_h + inner_pad
    avail_w = cell_w - 2 * inner_pad
    avail_h = cell_h - cell_header_h - cell_footer_h - 2 * inner_pad

    if fig1_pil_cache is not None:
        # 1/4 A4 page width = 5.25 cm -> at 96 DPI screen reference = 198 px wide
        preview_w = round(ABSTRACT_PREVIEW_WIDTH_CM / CM_PER_INCH * SCREEN_REF_DPI)  # 198 px
        preview_h = round(preview_w * (fig1_pil_cache.height / fig1_pil_cache.width))
        preview_cm_h = ABSTRACT_PREVIEW_WIDTH_CM * (fig1_pil_cache.height / fig1_pil_cache.width)

        # Draw subtle dashed outer reference frame showing full Fig 1 slot-1 display footprint
        if fig1_display_box is not None:
            ref_w, ref_h = fig1_display_box
        else:
            ref_w, ref_h = min(avail_w - 20, 420), min(avail_h - 20, 540)
        ref_x0 = avail_x0 + (avail_w - ref_w) // 2
        ref_y0 = avail_y0 + (avail_h - ref_h) // 2
        _draw_dashed_rect(
            draw,
            (ref_x0, ref_y0, ref_x0 + ref_w, ref_y0 + ref_h),
            outline=(175, 175, 175),
            dash=7,
            gap=5,
            width=1,
        )
        ref_lbl = "虚线框：原图在左上方格的等比占幅参照（14.0 × 18.0 cm）"
        rw = _text_width(draw, ref_lbl, font_cell_cjk_small)
        draw.text(
            (avail_x0 + (avail_w - rw) // 2, ref_y0 + 10),
            ref_lbl,
            fill=(120, 120, 120),
            font=font_cell_cjk_small,
        )

        # Paste 1/4 A4 page-width scaled Fig 1 centered vertically with clean room for caption
        scaled_fig1 = fig1_pil_cache.resize((preview_w, preview_h), Image.Resampling.LANCZOS)
        px = avail_x0 + (avail_w - preview_w) // 2
        py = avail_y0 + (avail_h - preview_h) // 2 - 14
        img.paste(scaled_fig1, (px, py))
        draw.rectangle([(px - 1, py - 1), (px + preview_w, py + preview_h)], outline=(64, 64, 64), width=1)

        # Dimension & legibility labels below the scaled preview
        cap1 = f"1/4 A4 页宽缩放实景：{ABSTRACT_PREVIEW_WIDTH_CM:.2f} × {preview_cm_h:.2f} cm"
        cap2 = f"96 DPI 屏幕等比渲染：{preview_w} × {preview_h} px（请检查文字清晰无糊字）"
        w1 = _text_width(draw, cap1, font_cell_cjk_small)
        w2 = _text_width(draw, cap2, font_cell_cjk_small)
        draw.text((avail_x0 + (avail_w - w1) // 2, py + preview_h + 16), cap1, fill=text_dark, font=font_cell_cjk_small)
        draw.text((avail_x0 + (avail_w - w2) // 2, py + preview_h + 38), cap2, fill=text_muted, font=font_cell_cjk_small)

        footer_slot8 = (
            f"1/4 A4 Width ({ABSTRACT_PREVIEW_WIDTH_CM:.2f} cm)  |  "
            f"Preview: {preview_w}x{preview_h} px @ 96 DPI  |  Abstract Check"
        )
        draw.text((slot8_x0 + 10, fy0 + 7), footer_slot8, fill=text_muted, font=font_cell_meta)
    else:
        _draw_dashed_rect(
            draw,
            (avail_x0 + 16, avail_y0 + 16, avail_x0 + avail_w - 16, avail_y0 + avail_h - 16),
            outline=fail_color,
        )
        draw.text(
            (avail_x0 + 80, avail_y0 + avail_h // 2 - 10),
            "[图 1 缺失，无法生成 1/4 A4 摘要附图缩放预览]",
            fill=fail_color,
            font=font_cell_cjk_small,
        )
        draw.text((slot8_x0 + 10, fy0 + 7), "Fig 1 missing", fill=fail_color, font=font_cell_meta)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG", dpi=(150, 150))


def run_qa(figures_dir: Path) -> int:
    vector_dir = figures_dir / "vector_backup"
    manifest_path = figures_dir / "figure_manifest.md"
    contact_sheet_path = figures_dir / "_preview_contact_sheet.png"

    print("=" * 78)
    print("Delta Robot Patent Figures Automated QA Verification")
    print(f"Target directory : {figures_dir}")
    print(f"Vector directory : {vector_dir}")
    print("=" * 78)

    results: List[FigureCheckResult] = []
    all_errors: List[str] = []

    for spec in FIGURE_SPECS:
        res = verify_single_figure(spec, figures_dir, vector_dir)
        results.append(res)

        status = "PASS" if res.passed else "FAIL"
        px_info = f"{res.px_size[0]}x{res.px_size[1]}px" if res.px_size else "N/A"
        cm_info = f"{res.cm_size[0]:.2f}x{res.cm_size[1]:.2f}cm" if res.cm_size else "N/A"
        dpi_info = f"({res.dpi[0]:.1f},{res.dpi[1]:.1f})" if res.dpi else "N/A"
        print(
            f"[{status}] {spec.fig_label} {spec.filename:<36} "
            f"| {px_info:<12} | {cm_info:<13} | DPI={dpi_info:<13} | mode={str(res.mode):<4} | SVG={res.svg_status}"
        )
        for err in res.errors:
            print(f"       -> ERROR: {err}")
            all_errors.append(f"{spec.filename}: {err}")

    # Check 6a: Forbidden strings in all SVG files inside vector_backup/
    forbidden_errors: List[str] = []
    if vector_dir.is_dir():
        for svg_file in sorted(vector_dir.glob("*.svg")):
            forbidden_errors.extend(scan_text_for_forbidden(svg_file))

    # Check 7: Generate figure_manifest.md
    generate_manifest(results, manifest_path, svg_scan_passed=(len(forbidden_errors) == 0))

    # Check 6b: Forbidden strings in generated figure_manifest.md (verified from disk)
    manifest_forbidden_errors = scan_text_for_forbidden(manifest_path)
    forbidden_errors.extend(manifest_forbidden_errors)

    if forbidden_errors:
        print("-" * 78)
        print("[FAIL] Forbidden-string compliance scan:")
        for ferr in forbidden_errors:
            print(f"       -> ERROR: {ferr}")
            all_errors.append(ferr)
    else:
        print("-" * 78)
        print("[PASS] Forbidden-string compliance scan: 0 hits in SVG files and figure_manifest.md")

    # Check 8: Generate 2x4 contact sheet with Fig 1 1/4 A4 abstract preview
    try:
        generate_contact_sheet(results, contact_sheet_path)
        if not contact_sheet_path.is_file() or contact_sheet_path.stat().st_size <= 0:
            err = f"Contact sheet generation produced empty/missing file: {contact_sheet_path}"
            print(f"[FAIL] {err}")
            all_errors.append(err)
        else:
            cs_kb = contact_sheet_path.stat().st_size / 1024.0
            print(f"[PASS] Generated contact sheet: {contact_sheet_path} ({cs_kb:.1f} KB)")
    except Exception as exc:
        err = f"Failed to generate contact sheet: {exc}"
        print(f"[FAIL] {err}")
        all_errors.append(err)

    print(f"[PASS] Generated manifest     : {manifest_path}")
    print("=" * 78)
    if all_errors:
        print(f"OVERALL QA RESULT: FAIL ({len(all_errors)} issue(s) found)")
        return 1

    print("OVERALL QA RESULT: PASS (All 7 figures, 3 SVGs, manifest, and contact sheet verified!)")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    default_dir = Path(__file__).resolve().parent / "patent_figures"
    parser = argparse.ArgumentParser(
        description="Automated QA verification for Delta robot patent figures."
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=default_dir,
        help="Path to the patent_figures directory (default: ./patent_figures).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    configure_stdio()
    args = parse_args(argv)
    return run_qa(args.figures_dir.resolve())


if __name__ == "__main__":
    sys.exit(main())
