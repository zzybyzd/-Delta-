# -*- coding: utf-8 -*-
"""
Delta 机器人动态避障发明专利附图（图 1～图 3）程序化矢量绘制与 200 DPI 灰度渲染脚本。

严格遵循 c:\\19039\\Desktop\\训练代码\\Delta\\PPO\\patent_rules.md：
- 图 1：fig1_overall_flowchart.jpg (14.0 x 18.0 cm -> 1102 x 1417 px @ 200 DPI) + .svg
- 图 2：fig2_dual_branch_network.jpg (14.5 x 10.0 cm -> 1142 x 787 px @ 200 DPI) + .svg
- 图 3：fig3_subgoal_correction.jpg (15.0 x 8.5 cm -> 1181 x 669 px @ 200 DPI) + .svg
- 严格纯黑白/灰度（Pillow mode == 'L'），200x200 DPI，quality=95, subsampling=0
- 字体：中文宋体 SimSun，英文/数字/数学变量/单位 Times New Roman
- 图内严禁出现“图1”“说明书附图”等总图号或页眉
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageFilter
import numpy as np


VIEWBOX_DPI = 200
DPI = 600
CM_PER_INCH = 2.54

BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def cm_to_px(cm: float, dpi: int = VIEWBOX_DPI) -> int:
    return int(round(cm / CM_PER_INCH * dpi))


def _enhance_lineart_grayscale(gray: Image.Image) -> Image.Image:
    """对纯黑白/灰度矢量线稿执行去灰雾压黑与轻度微锐化，显著提升宋体细横画清晰度。"""
    arr = np.asarray(gray, dtype=np.float32)
    # 保护浅灰底纹 (>= 226) 与纯白背景，同时将抗锯齿稀释发灰的文字/线条像素 (0~215) 压实变黑
    dark_mask = arr < 218.0
    t = np.clip(arr / 218.0, 0.0, 1.0)
    darkened = (np.power(t, 1.55) * 218.0)
    out = np.where(dark_mask, darkened, arr)
    # 消除极轻微近白底噪，保持纸面纯白
    out = np.where(out >= 248.0, 255.0, out)
    enhanced = Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), mode="L")
    enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=0.85, percent=115, threshold=3))
    arr2 = np.asarray(enhanced, dtype=np.uint8)
    arr2 = np.where(arr2 >= 249, 255, arr2)
    return Image.fromarray(arr2, mode="L")


def xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _find_browser() -> str:
    for path in BROWSER_CANDIDATES:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "未找到可用的无头浏览器（Edge 或 Chrome），请检查浏览器安装路径。"
    )


def _svg_header(width_cm: float, height_cm: float, w_px: int, h_px: int, extra_css: str = "") -> str:
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{width_cm:.2f}cm" height="{height_cm:.2f}cm"
     viewBox="0 0 {w_px} {h_px}"
     shape-rendering="geometricPrecision"
     text-rendering="geometricPrecision">
  <defs>
    <style><![CDATA[
      text {{
        font-family: "Times New Roman", "SimSun", serif;
        fill: #000000;
        stroke: #000000;
        stroke-width: 0.34;
        stroke-linejoin: round;
        paint-order: stroke;
      }}
      .math {{
        font-family: "Times New Roman", serif;
        font-style: italic;
      }}
      .math-bold {{
        font-family: "Times New Roman", serif;
        font-style: italic;
        font-weight: 700;
      }}
      .rm {{
        font-family: "Times New Roman", serif;
        font-style: normal;
      }}
      .cn {{
        font-family: "SimSun", "Times New Roman", serif;
        font-style: normal;
      }}
      {extra_css}
    ]]></style>
    <marker id="arrow" viewBox="0 0 12 10" refX="10.2" refY="5"
            markerWidth="9.5" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 0.8 L 11 5 L 0 9.2 L 2.2 5 Z" fill="#000000"/>
    </marker>
    <marker id="arrow-sm" viewBox="0 0 12 10" refX="10.0" refY="5"
            markerWidth="7.8" markerHeight="6.6" orient="auto-start-reverse">
      <path d="M 0 1.0 L 10.8 5 L 0 9.0 L 2.0 5 Z" fill="#000000"/>
    </marker>
    <marker id="arrow-gray" viewBox="0 0 12 10" refX="10.0" refY="5"
            markerWidth="7.8" markerHeight="6.6" orient="auto-start-reverse">
      <path d="M 0 1.0 L 10.8 5 L 0 9.0 L 2.0 5 Z" fill="#444444"/>
    </marker>
    <marker id="dim-start" viewBox="0 0 10 10" refX="1.2" refY="5"
            markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 10 1.5 L 1.0 5 L 10 8.5 Z" fill="#333333"/>
    </marker>
    <marker id="dim-end" viewBox="0 0 10 10" refX="8.8" refY="5"
            markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1.5 L 9.0 5 L 0 8.5 Z" fill="#333333"/>
    </marker>
    <pattern id="hatch-obs" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="8" height="8" fill="#E6E6E6"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#666666" stroke-width="1.6"/>
    </pattern>
    <pattern id="hatch-obs-light" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
      <rect width="9" height="9" fill="#F2F2F2"/>
      <line x1="0" y1="0" x2="0" y2="9" stroke="#8C8C8C" stroke-width="1.3"/>
    </pattern>
  </defs>
  <rect x="0" y="0" width="{w_px}" height="{h_px}" fill="#FFFFFF"/>
'''


# =============================================================================
# 图 1：总体流程图（14.0 cm x 18.0 cm -> 1102 x 1417 px）
# =============================================================================

def build_fig1_svg() -> Tuple[str, int, int]:
    w_cm, h_cm = 14.0, 18.0
    W, H = cm_to_px(w_cm), cm_to_px(h_cm)  # 1102 x 1417

    parts: List[str] = [_svg_header(w_cm, h_cm, W, H)]

    sep_x1, sep_x2 = 20, 1082
    step_cx = 82
    box_cx = 562.0
    rect_w = 776.0
    io_w = 720.0
    io_skew = 22.0
    dia_w = 560.0
    dia_h = 96.0

    stroke_box = 2.4
    stroke_arrow = 2.2
    font_box = 26.0
    font_step = 28.0
    font_branch = 25.0
    line_gap = 32.0

    def draw_capsule(y_top: float, label: str, w: float = 200.0, h: float = 44.0) -> Tuple[float, float]:
        x = box_cx - w / 2.0
        r = h / 2.0
        cy = y_top + h / 2.0
        parts.append(
            f'  <rect x="{x:.1f}" y="{y_top:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{r:.1f}" ry="{r:.1f}" fill="#FFFFFF" stroke="#000000" stroke-width="{stroke_box}"/>'
        )
        parts.append(
            f'  <text x="{box_cx:.1f}" y="{cy + font_box * 0.35:.1f}" text-anchor="middle" '
            f'font-size="{font_box:.1f}">{xml_escape(label)}</text>'
        )
        return y_top, y_top + h

    def draw_rect(
        y_top: float,
        lines: List[str],
        w: float = rect_w,
        h: float = 50.0,
        font_size: float = font_box,
    ) -> Tuple[float, float, float, float]:
        x = box_cx - w / 2.0
        parts.append(
            f'  <rect x="{x:.1f}" y="{y_top:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="#FFFFFF" stroke="#000000" stroke-width="{stroke_box}"/>'
        )
        n = len(lines)
        cy = y_top + h / 2.0
        if n == 1:
            parts.append(
                f'  <text x="{box_cx:.1f}" y="{cy + font_size * 0.35:.1f}" '
                f'text-anchor="middle" font-size="{font_size:.1f}">{xml_escape(lines[0])}</text>'
            )
        else:
            start_y = cy - (n - 1) * line_gap / 2.0 + font_size * 0.35
            for i, ln in enumerate(lines):
                parts.append(
                    f'  <text x="{box_cx:.1f}" y="{start_y + i * line_gap:.1f}" '
                    f'text-anchor="middle" font-size="{font_size:.1f}">{xml_escape(ln)}</text>'
                )
        return y_top, y_top + h, x, x + w

    def draw_parallelogram(
        y_top: float,
        label: str,
        w: float = io_w,
        h: float = 50.0,
        skew: float = io_skew,
        font_size: float = font_box,
    ) -> Tuple[float, float]:
        half_w = w / 2.0
        p1 = (box_cx - half_w + skew / 2.0, y_top)
        p2 = (box_cx + half_w + skew / 2.0, y_top)
        p3 = (box_cx + half_w - skew / 2.0, y_top + h)
        p4 = (box_cx - half_w - skew / 2.0, y_top + h)
        pts = " ".join(f"{px:.1f},{py:.1f}" for px, py in (p1, p2, p3, p4))
        parts.append(
            f'  <polygon points="{pts}" fill="#FFFFFF" stroke="#000000" stroke-width="{stroke_box}"/>'
        )
        cy = y_top + h / 2.0
        parts.append(
            f'  <text x="{box_cx:.1f}" y="{cy + font_size * 0.35:.1f}" '
            f'text-anchor="middle" font-size="{font_size:.1f}">{xml_escape(label)}</text>'
        )
        return y_top, y_top + h

    def draw_diamond(
        y_top: float,
        lines: List[str],
        w: float = dia_w,
        h: float = dia_h,
        font_size: float = font_box,
    ) -> Tuple[float, float, float, float, float]:
        cy = y_top + h / 2.0
        pts = (
            f"{box_cx:.1f},{y_top:.1f} "
            f"{box_cx + w / 2.0:.1f},{cy:.1f} "
            f"{box_cx:.1f},{y_top + h:.1f} "
            f"{box_cx - w / 2.0:.1f},{cy:.1f}"
        )
        parts.append(
            f'  <polygon points="{pts}" fill="#FFFFFF" stroke="#000000" stroke-width="{stroke_box}"/>'
        )
        n = len(lines)
        start_y = cy - (n - 1) * line_gap / 2.0 + font_size * 0.35
        for i, ln in enumerate(lines):
            parts.append(
                f'  <text x="{box_cx:.1f}" y="{start_y + i * line_gap:.1f}" '
                f'text-anchor="middle" font-size="{font_size:.1f}">{xml_escape(ln)}</text>'
            )
        return y_top, y_top + h, box_cx - w / 2.0, box_cx + w / 2.0, cy

    def draw_v_arrow(y1: float, y2: float) -> None:
        parts.append(
            f'  <line x1="{box_cx:.1f}" y1="{y1:.1f}" x2="{box_cx:.1f}" y2="{y2 - 2.0:.1f}" '
            f'stroke="#000000" stroke-width="{stroke_arrow}" marker-end="url(#arrow-sm)"/>'
        )

    def draw_sep(y: float) -> None:
        parts.append(
            f'  <line x1="{sep_x1}" y1="{y:.1f}" x2="{sep_x2}" y2="{y:.1f}" '
            f'stroke="#333333" stroke-width="1.8" stroke-dasharray="10,7"/>'
        )

    def draw_step_label(y_center: float, label: str) -> None:
        parts.append(
            f'  <text x="{step_cx:.1f}" y="{y_center + font_step * 0.35:.1f}" '
            f'text-anchor="middle" font-size="{font_step:.1f}">{xml_escape(label)}</text>'
        )

    # 顶部“开始”起止框（圆角胶囊）
    s_top, s_bot = draw_capsule(22.0, "开始")
    draw_v_arrow(s_bot, 92.0)

    # 步骤一：输入（平行四边形）→ 处理（矩形）→ 输出（平行四边形）
    io1a = draw_parallelogram(92.0, "Delta 机器人模型与五级动态障碍物仿真参数", w=690.0)
    draw_v_arrow(io1a[1], 168.0)
    r1b = draw_rect(168.0, ["构建五级动态障碍物环境，计算余量、接近速度与 TTC"])
    draw_v_arrow(r1b[1], 244.0)
    io1c = draw_parallelogram(244.0, "得到 15 维底层状态与 16 维高层动态风险状态", w=670.0)
    draw_step_label((io1a[0] + io1c[1]) / 2.0, "步骤一")
    draw_sep(315.0)

    # 步骤二：处理（矩形）→ 处理（矩形）→ 输出（平行四边形）
    draw_v_arrow(io1c[1], 336.0)
    r2a = draw_rect(336.0, ["构建目标运动支路与障碍物风险支路分离的双分支网络"])
    draw_v_arrow(r2a[1], 412.0)
    r2b = draw_rect(412.0, ["经风险门控动态加权与跨支路特征相乘进行四路融合"])
    draw_v_arrow(r2b[1], 488.0)
    io2c = draw_parallelogram(488.0, "输出离散动作分布（底层 26 维 / 高层 10 维）", w=670.0)
    draw_step_label((r2a[0] + io2c[1]) / 2.0, "步骤二")
    draw_sep(559.0)

    # 步骤三：处理（矩形）→ 处理（矩形）→ 输出（平行四边形）
    draw_v_arrow(io2c[1], 580.0)
    r3a = draw_rect(580.0, ["基于实测单步位移建立局部方向坐标系十选项子目标空间"])
    draw_v_arrow(r3a[1], 656.0)
    r3b = draw_rect(656.0, ["对绕行/退避执行距离缩放、边界裁剪与障碍物推离修正"])
    draw_v_arrow(r3b[1], 732.0)
    io3c = draw_parallelogram(732.0, "得到满足可达性与安全边界的合法子目标", w=640.0)
    draw_step_label((r3a[0] + io3c[1]) / 2.0, "步骤三")
    draw_sep(803.0)

    # 步骤四：处理 → 处理 → 菱形判断（否：右侧实线回流；是：向下）→ 输出（平行四边形）
    draw_v_arrow(io3c[1], 824.0)
    r4a = draw_rect(824.0, ["直达模式热启动底层参数，引入高危进度降权引导奖励"])
    draw_v_arrow(r4a[1], 900.0)
    r4b = draw_rect(900.0, ["结合遇险提前中断重规划与变步长高层更新开展联合训练"])
    draw_v_arrow(r4b[1], 976.0)
    d4_top, d4_bot, _, d4_right, d4_cy = draw_diamond(
        976.0, ["分层策略训练", "是否收敛？"], w=dia_w, h=dia_h
    )

    # “否”分支：右侧实线折线返回至联合训练处理框右边框中点（符合专利流程图规范）
    loop_x = 1012.0
    r4b_cy = (r4b[0] + r4b[1]) / 2.0
    parts.append(
        f'  <polyline points="{d4_right:.1f},{d4_cy:.1f} {loop_x:.1f},{d4_cy:.1f} '
        f'{loop_x:.1f},{r4b_cy:.1f} {r4b[3] + 2.0:.1f},{r4b_cy:.1f}" '
        f'fill="none" stroke="#000000" stroke-width="{stroke_arrow}" '
        f'marker-end="url(#arrow-sm)"/>'
    )
    parts.append(
        f'  <text x="{loop_x + 28.0:.1f}" y="{(d4_cy + r4b_cy) / 2.0 + 8.5:.1f}" '
        f'text-anchor="middle" font-size="{font_branch:.1f}">否</text>'
    )

    # “是”分支：向下进入收敛模型输出框
    draw_v_arrow(d4_bot, 1108.0)
    parts.append(
        f'  <text x="{box_cx + 30.0:.1f}" y="{(d4_bot + 1108.0) / 2.0 + 7.5:.1f}" '
        f'text-anchor="middle" font-size="{font_branch:.1f}">是</text>'
    )
    io4d = draw_parallelogram(1108.0, "获得收敛的分层动态避障策略模型", w=590.0)
    draw_step_label((r4a[0] + io4d[1]) / 2.0, "步骤四")
    draw_sep(1179.0)

    # 步骤五：处理（矩形）→ 输出（平行四边形）
    draw_v_arrow(io4d[1], 1200.0)
    r5a = draw_rect(1200.0, ["部署收敛分层策略至 Delta 机器人在线闭环实时规划"])
    draw_v_arrow(r5a[1], 1276.0)
    io5b = draw_parallelogram(1276.0, "输出关节增量控制指令，实现动态安全避障", w=660.0)
    draw_step_label((r5a[0] + io5b[1]) / 2.0, "步骤五")

    # 底部“结束”起止框（圆角胶囊）
    draw_v_arrow(io5b[1], 1352.0)
    draw_capsule(1352.0, "结束")

    parts.append("</svg>\n")
    return "\n".join(parts), W, H


# =============================================================================
# 图 2：双分支风险门控策略网络结构图（14.5 cm x 10.0 cm -> 1142 x 787 px）
# =============================================================================

def build_fig2_svg() -> Tuple[str, int, int]:
    w_cm, h_cm = 14.5, 10.0
    W, H = cm_to_px(w_cm), cm_to_px(h_cm)  # 1142 x 787

    parts: List[str] = [_svg_header(w_cm, h_cm, W, H)]

    sw_box = 2.3
    sw_wire = 2.1

    def rect_box(
        x: float,
        y: float,
        w: float,
        h: float,
        lines: List[str],
        font_size: float = 21.5,
        line_h: float = 29.0,
        fill: str = "#FFFFFF",
        stroke: str = "#000000",
        stroke_width: float = sw_box,
        dash: str = "",
    ) -> None:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"{dash_attr}/>'
        )
        cx = x + w / 2.0
        cy = y + h / 2.0
        n = len(lines)
        start_y = cy - (n - 1) * line_h / 2.0 + font_size * 0.35
        for i, ln in enumerate(lines):
            parts.append(
                f'  <text x="{cx:.1f}" y="{start_y + i * line_h:.1f}" '
                f'text-anchor="middle" font-size="{font_size:.1f}">{ln}</text>'
            )

    def math_sub(base: str, sub: str, font_size: float = 22.5, sub_italic: bool = False) -> str:
        sub_cls = "math" if sub_italic else "rm"
        sub_sz = font_size * 0.72
        return (
            f'<tspan class="math" font-size="{font_size:.1f}">{base}</tspan>'
            f'<tspan class="{sub_cls}" font-size="{sub_sz:.1f}" dy="{font_size * 0.24:.1f}">{sub}</tspan>'
            f'<tspan dy="{-font_size * 0.24:.1f}"> </tspan>'
        )

    def arrow_line(x1: float, y1: float, x2: float, y2: float, head: bool = True) -> None:
        mk = ' marker-end="url(#arrow-sm)"' if head else ""
        parts.append(
            f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#000000" stroke-width="{sw_wire}"{mk}/>'
        )

    def dot(cx: float, cy: float, r: float = 3.6) -> None:
        parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#000000"/>')

    # ----- 1. 左侧双支路输入（宽 186 px，充裕左右留白） -----
    y_top = 128.0
    y_bot = 508.0

    rect_box(
        18, 64, 186, 128,
        [
            "目标运动特征",
            "（底层6维 /",
            "高层7维）",
        ],
        font_size=21.5,
        line_h=30.0,
        fill="#F7F7F7",
    )
    rect_box(
        18, 422, 186, 172,
        [
            "障碍物风险特征",
            "（9维：相对位姿、",
            "速度、余量、",
            "接近速度、TTC）",
        ],
        font_size=20.0,
        line_h=30.0,
        fill="#F7F7F7",
    )

    arrow_line(204, y_top, 224, y_top)
    arrow_line(204, y_bot, 224, y_bot)

    # ----- 2. 双支路编码器（宽 172 px，文字左右留白充足） -----
    rect_box(
        226, 74, 172, 108,
        [
            "全连接+层归一化",
            "+Tanh（×2）",
        ],
        font_size=19.5,
        line_h=30.0,
    )
    rect_box(
        226, 454, 172, 108,
        [
            "全连接+层归一化",
            "+Tanh（×2）",
        ],
        font_size=19.5,
        line_h=30.0,
    )

    # 编码器出口张量符号标注 h_g 与 h_o
    parts.append(
        f'  <text x="415" y="{y_top - 12:.1f}" text-anchor="middle">'
        f'{math_sub("h", "g", 23.5, sub_italic=True)}</text>'
    )
    parts.append(
        f'  <text x="414" y="{y_bot - 12:.1f}" text-anchor="middle">'
        f'{math_sub("h", "o", 23.5, sub_italic=True)}</text>'
    )

    # ----- 3. 中部零交叉四路调制与直连拓扑 -----
    bus_x = 432.0
    op_x = 656.0
    concat_x = 750.0

    # 3.1 顶部直连通道：h_g 直接进入拼接块
    y_lane1 = y_top  # 128
    arrow_line(398, y_lane1, concat_x - 2, y_lane1)
    parts.append(
        f'  <text x="536" y="{y_lane1 - 12:.1f}" text-anchor="middle" font-size="19.5" fill="#333333">'
        f'目标直连支路</text>'
    )

    # 3.2 第二通道：跨支路关联映射（宽 162 px，留白充足）
    y_lane2 = 274.0
    rect_box(
        452, 226, 162, 96,
        [
            "跨支路关联映射",
            "线性投影+Tanh",
        ],
        font_size=19.0,
        line_h=30.0,
    )
    dot(op_x, y_lane1)
    arrow_line(op_x, y_lane1, op_x, y_lane2 - 23)
    arrow_line(614, y_lane2, op_x - 23, y_lane2)
    # ⊙ 算子节点（逐元素相乘）
    parts.append(
        f'  <circle cx="{op_x:.1f}" cy="{y_lane2:.1f}" r="20.0" fill="#FFFFFF" stroke="#000000" stroke-width="2.3"/>'
    )
    parts.append(
        f'  <circle cx="{op_x:.1f}" cy="{y_lane2:.1f}" r="4.0" fill="#000000"/>'
    )
    arrow_line(op_x + 20, y_lane2, concat_x - 2, y_lane2)
    parts.append(
        f'  <text x="713" y="{y_lane2 - 12:.1f}" text-anchor="middle">'
        f'{math_sub("h", "inter", 22.0, sub_italic=False)}</text>'
    )

    # 3.3 第三通道：障碍物直连支路 h_o
    y_lane3 = 398.0
    arrow_line(bus_x, y_lane3, concat_x - 2, y_lane3)
    parts.append(
        f'  <text x="546" y="{y_lane3 - 12:.1f}" text-anchor="middle" font-size="19.5" fill="#333333">'
        f'障碍物直连支路</text>'
    )
    parts.append(
        f'  <text x="713" y="{y_lane3 - 12:.1f}" text-anchor="middle">'
        f'{math_sub("h", "o", 22.5, sub_italic=True)}</text>'
    )

    # 3.4 第四通道：风险门控加权（h_o 与 g_risk 在 ⊗ 相乘 -> g_risk·h_o）
    y_lane4 = y_bot  # 508
    y_gate = 668.0
    arrow_line(398, y_lane4, op_x - 23, y_lane4)
    parts.append(
        f'  <line x1="{bus_x:.1f}" y1="{y_lane2:.1f}" x2="{bus_x:.1f}" y2="{y_gate:.1f}" '
        f'stroke="#000000" stroke-width="{sw_wire}"/>'
    )
    dot(bus_x, y_lane4)
    dot(bus_x, y_lane3)
    arrow_line(bus_x, y_lane2, 450, y_lane2)

    # ⊗ 算子节点
    parts.append(
        f'  <circle cx="{op_x:.1f}" cy="{y_lane4:.1f}" r="20.0" fill="#FFFFFF" stroke="#000000" stroke-width="2.3"/>'
    )
    d_x = 12.0
    parts.append(
        f'  <line x1="{op_x - d_x:.1f}" y1="{y_lane4 - d_x:.1f}" '
        f'x2="{op_x + d_x:.1f}" y2="{y_lane4 + d_x:.1f}" stroke="#000000" stroke-width="2.1"/>'
    )
    parts.append(
        f'  <line x1="{op_x - d_x:.1f}" y1="{y_lane4 + d_x:.1f}" '
        f'x2="{op_x + d_x:.1f}" y2="{y_lane4 - d_x:.1f}" stroke="#000000" stroke-width="2.1"/>'
    )
    arrow_line(op_x + 20, y_lane4, concat_x - 2, y_lane4)
    parts.append(
        f'  <text x="716" y="{y_lane4 - 14:.1f}" text-anchor="middle">'
        f'{math_sub("g", "risk", 20.0, sub_italic=False)}'
        f'<tspan class="rm" font-size="20.0">·</tspan>'
        f'{math_sub("h", "o", 20.0, sub_italic=True)}</text>'
    )

    # 3.5 底部风险门控支路（虚线分组框）
    parts.append(
        f'  <rect x="446" y="592" width="286" height="150" fill="#FAFAFA" '
        f'stroke="#666666" stroke-width="1.6" stroke-dasharray="7,5"/>'
    )
    parts.append(
        f'  <text x="458" y="618" text-anchor="start" font-size="19.5" fill="#222222">风险门控支路</text>'
    )
    arrow_line(bus_x, y_gate, 456, y_gate)
    rect_box(
        458, 632, 124, 76,
        [
            "全连接+LN",
            "+Tanh",
        ],
        font_size=19.0,
        line_h=27.0,
    )
    arrow_line(582, y_gate, 598, y_gate)
    rect_box(
        600, 632, 114, 76,
        [
            "负偏置",
            "Sigmoid",
        ],
        font_size=19.0,
        line_h=27.0,
    )
    arrow_line(op_x, 632, op_x, y_lane4 + 23)
    parts.append(
        f'  <text x="{op_x + 12:.1f}" y="576" text-anchor="start">'
        f'{math_sub("g", "risk", 20.5, sub_italic=False)}'
        f'<tspan class="rm" font-size="20.0">∈ (0, 1)</tspan></text>'
    )

    # ----- 4. 右侧四路特征拼接（宽 116 px，公式留白充裕）与融合决策头 -----
    concat_w = 116.0
    parts.append(
        f'  <rect x="{concat_x:.1f}" y="88" width="{concat_w:.1f}" height="464" '
        f'fill="#F2F2F2" stroke="#000000" stroke-width="{sw_box}"/>'
    )
    ccx = concat_x + concat_w / 2.0
    parts.append(
        f'  <text x="{ccx:.1f}" y="220" text-anchor="middle" font-size="21.5">四路特征</text>'
    )
    parts.append(
        f'  <text x="{ccx:.1f}" y="250" text-anchor="middle" font-size="21.5">拼接</text>'
    )
    parts.append(
        f'  <text x="{ccx:.1f}" y="294" text-anchor="middle" font-size="20.5">'
        f'<tspan class="rm">[ </tspan>{math_sub("h", "g", 20.5, True)}<tspan class="rm">,</tspan></text>'
    )
    parts.append(
        f'  <text x="{ccx:.1f}" y="330" text-anchor="middle" font-size="20.5">'
        f'{math_sub("h", "o", 20.5, True)}<tspan class="rm">,</tspan></text>'
    )
    parts.append(
        f'  <text x="{ccx:.1f}" y="366" text-anchor="middle" font-size="20.0">'
        f'{math_sub("g", "risk", 20.0, False)}<tspan class="rm">·</tspan>'
        f'{math_sub("h", "o", 20.0, True)}<tspan class="rm">,</tspan></text>'
    )
    parts.append(
        f'  <text x="{ccx:.1f}" y="402" text-anchor="middle" font-size="20.5">'
        f'{math_sub("h", "inter", 20.5, False)}<tspan class="rm"> ]</tspan></text>'
    )

    head_x = 896.0
    head_w = 228.0
    head_cx = head_x + head_w / 2.0

    arrow_line(concat_x + concat_w, 168, head_x - 2, 168)

    rect_box(
        head_x, 108, head_w, 120,
        [
            "融合全连接+LN",
            "+Tanh（×2）",
        ],
        font_size=21.5,
        line_h=32.0,
    )
    arrow_line(head_cx, 228, head_cx, 286)

    rect_box(
        head_x, 288, head_w, 118,
        [
            "输出层",
            "（幅度截断 [-10, 10]）",
        ],
        font_size=20.5,
        line_h=32.0,
    )
    arrow_line(head_cx, 406, head_cx, 464)

    rect_box(
        head_x, 466, head_w, 178,
        [
            "离散动作分布",
            "底层：26维关节增量",
            "高层：10维子目标选项",
        ],
        font_size=20.5,
        line_h=34.0,
        fill="#EFEFEF",
        stroke_width=2.6,
    )

    # 左下角简洁算子图例
    parts.append(
        f'  <rect x="18" y="658" width="380" height="84" fill="#FFFFFF" '
        f'stroke="#888888" stroke-width="1.4" stroke-dasharray="5,4"/>'
    )
    parts.append(
        '  <circle cx="44" cy="684" r="10" fill="#FFFFFF" stroke="#000000" stroke-width="1.8"/>'
        '  <circle cx="44" cy="684" r="2.5" fill="#000000"/>'
        '  <text x="64" y="691" font-size="19.5">逐元素相乘（特征交互）</text>'
    )
    parts.append(
        '  <circle cx="44" cy="720" r="10" fill="#FFFFFF" stroke="#000000" stroke-width="1.8"/>'
        '  <line x1="38" y1="714" x2="50" y2="726" stroke="#000000" stroke-width="1.7"/>'
        '  <line x1="38" y1="726" x2="50" y2="714" stroke="#000000" stroke-width="1.7"/>'
        '  <text x="64" y="727" font-size="19.5">门控标量加权（风险调制）</text>'
    )

    parts.append("</svg>\n")
    return "\n".join(parts), W, H


# =============================================================================
# 图 3：目标对齐局部坐标系十选项与三级安全修正图（15.0 cm x 8.5 cm -> 1181 x 669 px）
# =============================================================================

def build_fig3_svg() -> Tuple[str, int, int]:
    w_cm, h_cm = 15.0, 8.5
    W, H = cm_to_px(w_cm), cm_to_px(h_cm)  # 1181 x 669

    parts: List[str] = [_svg_header(w_cm, h_cm, W, H)]

    def math_sub(base: str, sub: str, font_size: float = 20.5, bold: bool = False, sub_italic: bool = False) -> str:
        cls_b = "math-bold" if bold else "math"
        cls_s = "math" if sub_italic else "rm"
        sub_sz = font_size * 0.72
        return (
            f'<tspan class="{cls_b}" font-size="{font_size:.1f}">{base}</tspan>'
            f'<tspan class="{cls_s}" font-size="{sub_sz:.1f}" dy="{font_size * 0.24:.1f}">{sub}</tspan>'
            f'<tspan dy="{-font_size * 0.24:.1f}"></tspan>'
        )

    # 居中淡虚线分隔左右两个子图，使视觉分区一目了然
    parts.append(
        '  <line x1="576" y1="36" x2="576" y2="594" stroke="#CCCCCC" stroke-width="1.3" stroke-dasharray="6,6"/>'
    )

    # =========================================================================
    # 子图 (a)：目标对齐局部坐标系与十选项布局（x = 18 .. 564, y = 26 .. 600）
    # 构图原则：主轴 p -> g 严格水平向右，减少内部辅助虚线，一眼看清三类动作（直达/侧绕/退避）
    # =========================================================================
    px0, py0 = 142.0, 314.0
    gx, gy = 510.0, 314.0
    cx, cy = 338.0, 314.0
    rx_ring, ry_ring = 52.0, 138.0

    # 1. 主轴水平虚线 p -> g
    parts.append(
        f'  <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{gy:.1f}" '
        f'stroke="#666666" stroke-width="1.7" stroke-dasharray="7,5"/>'
    )

    # 2. 前向侧绕圆环（精简结构：仅保留清晰椭圆边界 + 单根半径 L_l + 45° 扇角，去掉 8 条杂乱蛛网射线）
    parts.append(
        f'  <ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx_ring:.1f}" ry="{ry_ring:.1f}" '
        f'fill="#F8F8F8" fill-opacity="0.72" stroke="#222222" stroke-width="2.1"/>'
    )

    # 8 个均匀分布绕行点（θ = (k-1)*45°）
    opt_coords = []
    for k in range(1, 9):
        th = (k - 1) * math.pi / 4.0
        ox = cx + rx_ring * math.cos(th)
        oy = cy - ry_ring * math.sin(th)
        opt_coords.append((k, th, ox, oy))

    # 仅绘一条至点 2 的淡虚线，与竖直半径 L_l 构成清晰 45° 扇区
    o2x, o2y = opt_coords[1][2], opt_coords[1][3]
    o3x, o3y = opt_coords[2][2], opt_coords[2][3]
    parts.append(
        f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{o2x:.1f}" y2="{o2y:.1f}" '
        f'stroke="#888888" stroke-width="1.3" stroke-dasharray="4,3"/>'
    )
    # 45° 小弧线
    arc_pts = []
    for i in range(13):
        ang = math.pi / 4.0 + (math.pi / 4.0) * i / 12.0
        ax = cx + rx_ring * 0.36 * math.cos(ang)
        ay = cy - ry_ring * 0.36 * math.sin(ang)
        arc_pts.append(f"{ax:.1f},{ay:.1f}")
    parts.append(
        f'  <polyline points="{" ".join(arc_pts)}" fill="none" stroke="#333333" stroke-width="1.5"/>'
    )
    parts.append(
        f'  <text x="{cx + 22:.1f}" y="{cy - 68:.1f}" text-anchor="middle" '
        f'class="rm" font-size="16.5">45°</text>'
    )

    # 侧向半径 L_l 双向箭头（圆心 -> 点 3）
    parts.append(
        f'  <line x1="{cx:.1f}" y1="{cy - 4:.1f}" x2="{o3x:.1f}" y2="{o3y + 8:.1f}" '
        f'stroke="#222222" stroke-width="1.6" marker-start="url(#dim-start)" marker-end="url(#dim-end)"/>'
    )
    parts.append(
        f'  <text x="{cx - 12:.1f}" y="{(cy + o3y) / 2 + 5:.1f}" text-anchor="end">'
        f'{math_sub("L", "l", 20.5, sub_italic=True)}</text>'
    )

    # 绘制 8 个绕行点与编号 1~8
    label_offsets = {
        1: (18, 6),
        2: (19, -4),
        3: (0, -16),
        4: (-20, -4),
        5: (-19, 6),
        6: (-20, 14),
        7: (0, 25),
        8: (20, 14),
    }
    for k, _, ox, oy in opt_coords:
        parts.append(
            f'  <circle cx="{ox:.1f}" cy="{oy:.1f}" r="5.5" fill="#FFFFFF" stroke="#000000" stroke-width="2.1"/>'
        )
        dx_l, dy_l = label_offsets[k]
        parts.append(
            f'  <text x="{ox + dx_l:.1f}" y="{oy + dy_l:.1f}" text-anchor="middle" '
            f'class="rm" font-size="18.5">{k}</text>'
        )
    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="#000000"/>')

    # 3. 简洁正交局部基 (u, v, w)：u 水平向右，w 竖直向上，v 斜向右下（3D 直观透视）
    u_tip = (px0 + 86.0, py0)
    w_tip = (px0, py0 - 84.0)
    v_tip = (px0 + 48.0, py0 + 48.0)
    for (tx, ty) in [u_tip, w_tip, v_tip]:
        parts.append(
            f'  <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" '
            f'stroke="#000000" stroke-width="2.6" marker-end="url(#arrow-sm)"/>'
        )
    parts.append(
        f'  <text x="{u_tip[0] + 4:.1f}" y="{u_tip[1] - 10:.1f}" class="math-bold" font-size="22.0">u</text>'
    )
    parts.append(
        f'  <text x="{w_tip[0] - 14:.1f}" y="{w_tip[1] + 4:.1f}" text-anchor="end" class="math-bold" font-size="22.0">w</text>'
    )
    parts.append(
        f'  <text x="{v_tip[0] + 10:.1f}" y="{v_tip[1] + 14:.1f}" class="math-bold" font-size="22.0">v</text>'
    )

    # 4. 动态障碍物 p_obs（左上方空区）与反向退避选项 9（左下方空区）
    obs_x, obs_y = 204.0, 168.0
    rvx, rvy = obs_x - px0, obs_y - py0
    rv_len = math.hypot(rvx, rvy)
    r_ux, r_uy = rvx / rv_len, rvy / rv_len
    Lb = 142.0
    opt9_x, opt9_y = px0 - Lb * r_ux, py0 - Lb * r_uy

    # 虚线对准线 p_obs -> p，直观展示退避方向即“远离障碍物反方向”
    parts.append(
        f'  <line x1="{obs_x:.1f}" y1="{obs_y:.1f}" x2="{px0:.1f}" y2="{py0:.1f}" '
        f'stroke="#666666" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )
    parts.append(
        f'  <circle cx="{obs_x:.1f}" cy="{obs_y:.1f}" r="22.0" fill="url(#hatch-obs)" '
        f'stroke="#000000" stroke-width="2.0"/>'
    )
    parts.append(f'  <circle cx="{obs_x:.1f}" cy="{obs_y:.1f}" r="3.6" fill="#000000"/>')
    parts.append(
        f'  <text x="{obs_x - 6:.1f}" y="{obs_y - 34:.1f}" text-anchor="middle" font-size="19.5">'
        f'动态障碍物 {math_sub("p", "obs", 20.0, bold=True)}</text>'
    )

    # 选项 9 实线箭头与简洁 L_b 标注（省去多余外部标尺线）
    parts.append(
        f'  <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{opt9_x + 7 * r_ux:.1f}" y2="{opt9_y + 7 * r_uy:.1f}" '
        f'stroke="#000000" stroke-width="2.3" marker-end="url(#arrow-sm)"/>'
    )
    parts.append(
        f'  <rect x="{opt9_x - 6.5:.1f}" y="{opt9_y - 6.5:.1f}" width="13.0" height="13.0" '
        f'fill="#FFFFFF" stroke="#000000" stroke-width="2.2"/>'
    )
    parts.append(
        f'  <text x="{(px0 + opt9_x) / 2 - 14:.1f}" y="{(py0 + opt9_y) / 2 + 4:.1f}" text-anchor="end">'
        f'{math_sub("L", "b", 20.5, sub_italic=True)}</text>'
    )
    parts.append(
        f'  <text x="{opt9_x + 6:.1f}" y="{opt9_y + 34:.1f}" text-anchor="middle" font-size="19.5">'
        f'选项9：退避</text>'
    )

    # 5. 水平前向距离 L_f 标注（置于下方完全无交叉区域）
    lf_y = 524.0
    parts.append(
        f'  <line x1="{px0:.1f}" y1="{py0 + 10:.1f}" x2="{px0:.1f}" y2="{lf_y + 8:.1f}" '
        f'stroke="#888888" stroke-width="1.1" stroke-dasharray="4,3"/>'
    )
    parts.append(
        f'  <line x1="{cx:.1f}" y1="{cy + ry_ring + 30:.1f}" x2="{cx:.1f}" y2="{lf_y + 8:.1f}" '
        f'stroke="#888888" stroke-width="1.1" stroke-dasharray="4,3"/>'
    )
    parts.append(
        f'  <line x1="{px0 + 2:.1f}" y1="{lf_y:.1f}" x2="{cx - 2:.1f}" y2="{lf_y:.1f}" '
        f'stroke="#333333" stroke-width="1.5" marker-start="url(#dim-start)" marker-end="url(#dim-end)"/>'
    )
    parts.append(
        f'  <text x="{(px0 + cx) / 2:.1f}" y="{lf_y + 26:.1f}" text-anchor="middle">'
        f'{math_sub("L", "f", 20.5, sub_italic=True)}</text>'
    )

    # 6. 末端点 p 与目标点 g（选项 0）及侧绕总注
    parts.append(f'  <circle cx="{px0:.1f}" cy="{py0:.1f}" r="6.2" fill="#000000"/>')
    parts.append(
        f'  <text x="{px0 - 16:.1f}" y="{py0 - 12:.1f}" text-anchor="end" font-size="19.5">'
        f'末端 <tspan class="math-bold" font-size="21.0">p</tspan></text>'
    )

    parts.append(
        f'  <circle cx="{gx:.1f}" cy="{gy:.1f}" r="9.0" fill="#FFFFFF" stroke="#000000" stroke-width="2.2"/>'
    )
    parts.append(f'  <circle cx="{gx:.1f}" cy="{gy:.1f}" r="4.0" fill="#000000"/>')
    parts.append(
        f'  <text x="{gx - 8:.1f}" y="{gy - 46:.1f}" text-anchor="middle" font-size="19.5">选项0：</text>'
    )
    parts.append(
        f'  <text x="{gx - 8:.1f}" y="{gy - 20:.1f}" text-anchor="middle" font-size="19.5">'
        f'直达终点 <tspan class="math-bold" font-size="21.0">g</tspan></text>'
    )

    parts.append(
        '  <text x="480" y="454" text-anchor="middle" font-size="19.5">选项1~8：侧绕</text>'
    )
    parts.append(
        '  <text x="480" y="480" text-anchor="middle" font-size="18.5">（间隔 45°）</text>'
    )

    # =========================================================================
    # 子图 (b)：非直达子目标三级安全修正过程（极简重组构图，零引线、三步大跨度一眼看懂）
    # 构图逻辑：
    # - 左侧为安全工作空间虚线框，右侧留出宽敞外部区域放 g_raw 与 g_1；
    # - 三级修正按三个彼此分明的方向展开，每步箭头 >= 58 px，无需任何折线引线：
    #   ① 距离缩放：g_raw -> g_1（沿径向拉回最大可达圆边上，仍在工作空间右边界外）
    #   ② 边界裁剪：g_1 -> g_2（水平向左拉回安全工作空间右边界，落入障碍物禁区内）
    #   ③ 障碍物推离：g_2 -> g_sub（向左上方推出 21.0 mm 障碍物禁区外并保持在安全盒内）
    # =========================================================================
    ws_x1, ws_y1, ws_x2, ws_y2 = 602.0, 108.0, 876.0, 524.0
    bp_x, bp_y = 776.0, 356.0
    R_max = 162.0

    ang_b = math.radians(-12.0)
    ux_b, uy_b = math.cos(ang_b), math.sin(ang_b)
    graw_x, graw_y = bp_x + 306.0 * ux_b, bp_y + 306.0 * uy_b       # (1075.3, 292.4)
    g1_x, g1_y = bp_x + R_max * ux_b, bp_y + R_max * uy_b           # (934.5, 322.3)
    g2_x, g2_y = ws_x2, g1_y                                         # (876.0, 322.3)

    bobs_x, bobs_y = 860.0, 352.0
    R_safe = 66.0  # 21.0 mm（碰撞半径 16.0 mm + 推离裕度 5.0 mm）
    push_ang = math.radians(-130.0)
    gsub_x = bobs_x + R_safe * math.cos(push_ang)                    # (817.6, 301.4)
    gsub_y = bobs_y + R_safe * math.sin(push_ang)

    # 严格几何断言：确保三步关系 100% 符合 SubgoalSpace.decode 数学定义
    assert bp_x - R_max > ws_x1 + 6.0
    assert bp_y - R_max > ws_y1 + 20.0
    assert bp_y + R_max < ws_y2 - 2.0
    assert g1_x > ws_x2 + 45.0
    assert math.hypot(graw_x - bp_x, graw_y - bp_y) > R_max + 100.0
    assert abs(math.hypot(g1_x - bp_x, g1_y - bp_y) - R_max) < 1e-6
    assert math.hypot(g1_x - bobs_x, g1_y - bobs_y) > R_safe + 8.0
    assert math.hypot(g2_x - bobs_x, g2_y - bobs_y) < R_safe - 25.0
    assert abs(math.hypot(gsub_x - bobs_x, gsub_y - bobs_y) - R_safe) < 1e-6
    assert ws_x1 + 20.0 < gsub_x < ws_x2 - 20.0 and ws_y1 + 20.0 < gsub_y < ws_y2 - 20.0
    assert math.hypot(gsub_x - bp_x, gsub_y - bp_y) < R_max - 30.0

    # 1. 安全工作空间边界（单个虚线框 + 底部单行清晰范围）
    parts.append(
        f'  <rect x="{ws_x1:.1f}" y="{ws_y1:.1f}" width="{ws_x2 - ws_x1:.1f}" height="{ws_y2 - ws_y1:.1f}" '
        f'fill="#FCFCFC" stroke="#222222" stroke-width="2.1" stroke-dasharray="10,6"/>'
    )
    parts.append(
        f'  <text x="{ws_x1 + 16:.1f}" y="{ws_y1 + 32:.1f}" text-anchor="start" font-size="19.0" fill="#222222">'
        f'安全工作空间</text>'
    )
    parts.append(
        '  <text x="878" y="566" text-anchor="middle" font-size="18.0" fill="#222222">'
        '安全工作空间：<tspan class="math">x</tspan>, <tspan class="math">y</tspan> ∈ [-130, 130] mm, '
        '<tspan class="math">z</tspan> ∈ [-345, -271] mm</text>'
    )

    # 2. 最大可达圆（点划线，单个简洁圆心与半径标注）
    parts.append(
        f'  <circle cx="{bp_x:.1f}" cy="{bp_y:.1f}" r="{R_max:.1f}" fill="none" '
        f'stroke="#555555" stroke-width="1.8" stroke-dasharray="12,5,3,5"/>'
    )
    rad_ang = math.radians(146.0)
    rx_m = bp_x + R_max * math.cos(rad_ang)
    ry_m = bp_y + R_max * math.sin(rad_ang)
    parts.append(
        f'  <line x1="{bp_x:.1f}" y1="{bp_y:.1f}" x2="{rx_m:.1f}" y2="{ry_m:.1f}" '
        f'stroke="#555555" stroke-width="1.5" marker-end="url(#arrow-gray)"/>'
    )
    parts.append(
        f'  <text x="{bp_x - 24:.1f}" y="{bp_y + 104:.1f}" text-anchor="middle" font-size="18.0" fill="#333333">'
        f'最大可达圆</text>'
    )
    parts.append(
        f'  <text x="{bp_x - 24:.1f}" y="{bp_y + 128:.1f}" text-anchor="middle" font-size="18.5" fill="#222222">'
        f'{math_sub("ρ", "max", 19.0)}<tspan class="rm">·</tspan>'
        f'<tspan class="math" font-size="19.0">K</tspan><tspan class="rm">·</tspan>'
        f'<tspan class="math" font-size="19.0">δ</tspan></text>'
    )

    # 3. 单个简洁的障碍物安全禁区圆（21.0 mm = 碰撞包络 + 推离裕度）
    parts.append(
        f'  <circle cx="{bobs_x:.1f}" cy="{bobs_y:.1f}" r="{R_safe:.1f}" fill="url(#hatch-obs-light)" '
        f'stroke="#000000" stroke-width="2.0"/>'
    )
    parts.append(f'  <circle cx="{bobs_x:.1f}" cy="{bobs_y:.1f}" r="4.5" fill="#000000"/>')
    parts.append(
        f'  <text x="{bobs_x - 10:.1f}" y="{bobs_y + 28:.1f}" text-anchor="end" '
        f'paint-order="stroke" stroke="#FFFFFF" stroke-width="5.5" stroke-linejoin="round">'
        f'{math_sub("p", "obs", 19.5, bold=True)}</text>'
    )
    # 简洁半径箭头指向右下方空白标注区（文字整体置于可达圆弧右侧 x=948 以外，零接触！）
    obs_rad_ang = math.radians(40.0)
    orx = bobs_x + R_safe * math.cos(obs_rad_ang)
    ory = bobs_y + R_safe * math.sin(obs_rad_ang)
    parts.append(
        f'  <line x1="{bobs_x:.1f}" y1="{bobs_y:.1f}" x2="{orx:.1f}" y2="{ory:.1f}" '
        f'stroke="#222222" stroke-width="1.5" marker-end="url(#arrow-sm)"/>'
    )
    parts.append(
        f'  <text x="952" y="420" text-anchor="start" font-size="18.5">障碍物禁区</text>'
    )
    parts.append(
        f'  <text x="952" y="445" text-anchor="start" font-size="18.0" fill="#333333">'
        f'(<tspan class="math">R</tspan> = 21.0 mm)</text>'
    )

    # 4. 淡虚线径向引导 p -> g_1（直观呈现①沿径向缩放）
    parts.append(
        f'  <line x1="{bp_x:.1f}" y1="{bp_y:.1f}" x2="{g1_x:.1f}" y2="{g1_y:.1f}" '
        f'stroke="#888888" stroke-width="1.3" stroke-dasharray="4,4"/>'
    )

    # 5. 三级修正加粗主箭头（① 144 px、② 58.5 px、③ 62 px，方向分明）
    def step_arrow(x1: float, y1: float, x2: float, y2: float, trim: float = 10.0) -> None:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        sx, sy = x1 + dx / L * 7.5, y1 + dy / L * 7.5
        ex, ey = x2 - dx / L * trim, y2 - dy / L * trim
        parts.append(
            f'  <line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
            f'stroke="#000000" stroke-width="2.7" marker-end="url(#arrow-sm)"/>'
        )

    step_arrow(graw_x, graw_y, g1_x, g1_y, trim=10.0)
    step_arrow(g1_x, g1_y, g2_x, g2_y, trim=10.0)
    step_arrow(g2_x, g2_y, gsub_x, gsub_y, trim=11.0)

    # 6. 关键点绘制与零碰撞直标
    # 末端 p
    parts.append(f'  <circle cx="{bp_x:.1f}" cy="{bp_y:.1f}" r="6.2" fill="#000000"/>')
    parts.append(
        f'  <text x="{bp_x - 14:.1f}" y="{bp_y + 6:.1f}" text-anchor="end" font-size="19.5">'
        f'末端 <tspan class="math-bold" font-size="21.0">p</tspan></text>'
    )

    # g_raw（原始候选）
    parts.append(
        f'  <circle cx="{graw_x:.1f}" cy="{graw_y:.1f}" r="6.2" fill="#FFFFFF" stroke="#000000" stroke-width="2.2"/>'
    )
    parts.append(
        f'  <text x="{graw_x - 8:.1f}" y="{graw_y - 36:.1f}" text-anchor="middle">'
        f'{math_sub("g", "raw", 21.0, bold=True)}</text>'
    )
    parts.append(
        f'  <text x="{graw_x - 8:.1f}" y="{graw_y - 14:.1f}" text-anchor="middle" font-size="18.5">（原始候选）</text>'
    )

    # g_1
    parts.append(
        f'  <circle cx="{g1_x:.1f}" cy="{g1_y:.1f}" r="5.6" fill="#FFFFFF" stroke="#000000" stroke-width="2.2"/>'
    )
    parts.append(
        f'  <text x="{g1_x + 12:.1f}" y="{g1_y + 24:.1f}" text-anchor="start">'
        f'{math_sub("g", "1", 19.5, bold=True)}</text>'
    )

    # g_2（带白描边光晕，在斜线底纹上清晰醒目）
    parts.append(
        f'  <circle cx="{g2_x:.1f}" cy="{g2_y:.1f}" r="5.6" fill="#FFFFFF" stroke="#000000" stroke-width="2.2"/>'
    )
    parts.append(
        f'  <text x="{g2_x + 11:.1f}" y="{g2_y + 25:.1f}" text-anchor="start" '
        f'paint-order="stroke" stroke="#FFFFFF" stroke-width="5.5" stroke-linejoin="round">'
        f'{math_sub("g", "2", 19.5, bold=True)}</text>'
    )

    # g_sub（合法子目标，置于圆内左侧纯白宽敞空区，完全远离圆弧与末端 p）
    parts.append(
        f'  <circle cx="{gsub_x:.1f}" cy="{gsub_y:.1f}" r="8.5" fill="#FFFFFF" stroke="#000000" stroke-width="2.4"/>'
    )
    parts.append(f'  <circle cx="{gsub_x:.1f}" cy="{gsub_y:.1f}" r="4.0" fill="#000000"/>')
    parts.append(
        f'  <text x="{gsub_x - 20:.1f}" y="{gsub_y - 6:.1f}" text-anchor="end">'
        f'{math_sub("g", "sub", 21.0, bold=True)}</text>'
    )
    parts.append(
        f'  <text x="{gsub_x - 16:.1f}" y="{gsub_y + 18:.1f}" text-anchor="end" font-size="18.0">（合法子目标）</text>'
    )

    # 三级步骤编号标注（全部置于纯白空区，与圆弧、虚线盒、箭线零碰撞！）
    # ① 距离缩放：紧贴箭头①下方空白处
    parts.append(
        '  <text x="1032" y="348" text-anchor="middle" font-size="19.5">① 距离缩放</text>'
    )
    # ② 边界裁剪：置于可达圆弧右上方纯白空区（y=218 距圆弧 > 45 px），配极短细虚线指向箭头②中点
    parts.append(
        '  <text x="962" y="216" text-anchor="middle" font-size="19.5">② 边界裁剪</text>'
    )
    parts.append(
        '  <line x1="940" y1="224" x2="906" y2="314" stroke="#666666" stroke-width="1.2" stroke-dasharray="3,2"/>'
    )
    # ③ 障碍物推离：置于可达圆内部上方纯白空区（y=248 低于圆顶弧 y=200，高于障碍物圆顶 y=286，左于右边界 x=876）
    parts.append(
        '  <text x="794" y="246" text-anchor="middle" font-size="19.0">③ 推离障碍物</text>'
    )
    parts.append(
        '  <line x1="816" y1="254" x2="844" y2="306" stroke="#666666" stroke-width="1.2" stroke-dasharray="3,2"/>'
    )

    # =========================================================================
    # 子图标签 (a) 与 (b)
    # =========================================================================
    parts.append(
        '  <text x="292" y="644" text-anchor="middle" class="rm" font-size="25.0">(a)</text>'
    )
    parts.append(
        '  <text x="878" y="644" text-anchor="middle" class="rm" font-size="25.0">(b)</text>'
    )

    parts.append("</svg>\n")
    return "\n".join(parts), W, H


# =============================================================================
# 无头浏览器高分辨率渲染 + Pillow 灰度与 200 DPI 后处理
# =============================================================================

FORBIDDEN_TOKENS = ("hrl6", "testcal", "HRL-8", "PT-HRL v2", "hrl5_best_low_only")


def render_svg_to_jpg(
    svg_content: str,
    target_w: int,
    target_h: int,
    svg_path: Path,
    jpg_path: Path,
    browser_path: str,
) -> None:
    lower_svg = svg_content.lower()
    for token in FORBIDDEN_TOKENS:
        if token.lower() in lower_svg:
            raise ValueError(f"SVG 中检测到违禁标识符: {token}")
    ET.fromstring(svg_content.encode("utf-8"))

    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg_content, encoding="utf-8")

    # 600 DPI 印刷级输出：使用 300 DPI 真实大尺寸 CSS 视口 × 2 倍设备像素比 -> 直接原生渲染 600 DPI 矢量像素
    css_w = max(1, int(round(target_w / 2.0)))
    css_h = max(1, int(round(target_h / 2.0)))
    scale_factor = 2

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{
    width: {css_w}px;
    height: {css_h}px;
    overflow: hidden;
    background: #FFFFFF;
    -webkit-font-smoothing: antialiased;
  }}
  svg {{
    display: block;
    width: {css_w}px;
    height: {css_h}px;
  }}
</style>
</head>
<body>
{svg_content}
</body>
</html>
"""
    with tempfile.TemporaryDirectory(prefix="patent_svg_") as tmpdir:
        tmp = Path(tmpdir)
        html_file = tmp / "figure.html"
        png_file = tmp / "render.png"
        user_data_dir = tmp / "profile"
        html_file.write_text(html_content, encoding="utf-8")

        file_url = html_file.resolve().as_uri()
        cmd = [
            browser_path,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--disable-extensions",
            "--disable-background-networking",
            f"--user-data-dir={str(user_data_dir)}",
            f"--force-device-scale-factor={scale_factor}",
            f"--window-size={css_w},{css_h}",
            f"--screenshot={str(png_file)}",
            file_url,
        ]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not png_file.is_file():
            raise RuntimeError(
                f"无头浏览器渲染失败 (code={proc.returncode}): "
                f"{proc.stderr.decode('utf-8', errors='replace')}"
            )

        with Image.open(png_file) as im:
            im.load()
            rw, rh = im.size
            expected_ratio = target_w / target_h
            actual_ratio = rw / rh
            if abs(actual_ratio - expected_ratio) / expected_ratio > 0.015:
                raise RuntimeError(
                    f"渲染长宽比异常: got {rw}x{rh} ({actual_ratio:.4f}), "
                    f"expected {target_w}x{target_h} ({expected_ratio:.4f})"
                )
            gray = im.convert("L")
            if gray.size != (target_w, target_h):
                gray = gray.resize((target_w, target_h), Image.Resampling.LANCZOS)
            gray = _enhance_lineart_grayscale(gray)
            jpg_path.parent.mkdir(parents=True, exist_ok=True)
            gray.save(
                jpg_path,
                format="JPEG",
                dpi=(DPI, DPI),
                quality=99,
                subsampling=0,
            )


def generate_all(output_dir: str, vector_dir: str) -> List[str]:
    """生成图 1～图 3 的矢量备份 .svg 与最终 300 DPI 灰度 .jpg 文件。"""
    out_path = Path(output_dir)
    vec_path = Path(vector_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    vec_path.mkdir(parents=True, exist_ok=True)

    browser = _find_browser()
    specs = [
        ("fig1_overall_flowchart", build_fig1_svg, 13.90, 17.87),
        ("fig2_dual_branch_network", build_fig2_svg, 13.61, 9.39),
        ("fig3_subgoal_correction", build_fig3_svg, 13.61, 7.71),
    ]

    generated: List[str] = []
    for stem, builder, w_cm, h_cm in specs:
        svg_str, _, _ = builder()
        w_px = cm_to_px(w_cm, DPI)
        h_px = cm_to_px(h_cm, DPI)
        svg_file = vec_path / f"{stem}.svg"
        jpg_file = out_path / f"{stem}.jpg"
        render_svg_to_jpg(svg_str, w_px, h_px, svg_file, jpg_file, browser)
        with Image.open(jpg_file) as check_im:
            assert check_im.mode == "L", f"{jpg_file} mode={check_im.mode} != L"
            assert check_im.size == (w_px, h_px), f"{jpg_file} size={check_im.size}"
            dpi_meta = check_im.info.get("dpi")
            assert dpi_meta is not None and round(dpi_meta[0]) == DPI and round(dpi_meta[1]) == DPI, (
                f"{jpg_file} dpi={dpi_meta}"
            )
        generated.append(str(jpg_file))
        print(f"[OK] {jpg_file} ({w_px}x{h_px} px, {DPI} DPI, mode=L) + {svg_file}")

    return generated


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    generate_all(
        output_dir=str(base / "patent_figures"),
        vector_dir=str(base / "patent_figures" / "vector_backup"),
    )
