# -*- coding: utf-8 -*-
"""
Delta 机器人动态避障发明专利全套附图（图 1～图 7）统一入口脚本。
用法：
  D:\Program\Anaconda\envs\python310\python.exe generate_patent_figures.py
  D:\Program\Anaconda\envs\python310\python.exe generate_patent_figures.py --only-svg
  D:\Program\Anaconda\envs\python310\python.exe generate_patent_figures.py --only-data
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "patent_figures"
DEFAULT_VECTOR_DIR = DEFAULT_OUTPUT_DIR / "vector_backup"


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 Delta 机器人专利全套附图（图 1～图 7）")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only-svg", action="store_true", help="仅生成图 1～图 3（SVG 原理框图与矢量备份）")
    group.add_argument("--only-data", action="store_true", help="仅生成图 4～图 7（真实实验数据附图）")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="输出 JPG 目录（默认 patent_figures）",
    )
    parser.add_argument(
        "--vector-dir",
        type=str,
        default=str(DEFAULT_VECTOR_DIR),
        help="图 1～图 3 SVG 矢量备份目录（默认 patent_figures/vector_backup）",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    vec_dir = Path(args.vector_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vec_dir.mkdir(parents=True, exist_ok=True)

    generated: List[str] = []

    if not args.only_data:
        import patent_diagrams_svg

        svg_outputs = patent_diagrams_svg.generate_all(str(out_dir), str(vec_dir))
        generated.extend(svg_outputs)

    if not args.only_svg:
        import patent_plots_data

        data_outputs = patent_plots_data.generate_all(str(out_dir))
        generated.extend(data_outputs)

    print(f"\n[DONE] 共生成 {len(generated)} 幅专利附图：")
    for path in generated:
        print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
