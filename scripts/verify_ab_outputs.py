#!/usr/bin/env python3
"""T-0561 验收脚本：A/B 重训产物是否齐备。

只做「存在且非空」与「报告含外部 checker 字样」两类断言，
不解释指标、不重算分母——指标口径由 reports/重训AB_2026-11-29.md 负责。

跨平台：只用 pathlib，不调用 head/grep/awk，Windows / Linux / FreeBSD 行为一致。

用法：
    python scripts/verify_ab_outputs.py [--root <仓库根>]
退出码：0 全齐；1 有缺失。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REQUIRED_FILES = (
    "lightprism_runs/300m_ab_a/model.pt",
    "lightprism_runs/300m_ab_b/model.pt",
    "lightprism_runs/300m_ab_a/train_log.json",
    "lightprism_runs/300m_ab_b/train_log.json",
    "reports/unconstrained_eval_ab_a.json",
    "reports/unconstrained_eval_ab_b.json",
    "reports/重训AB_2026-11-29.md",
)

REPORT_PATH = "reports/重训AB_2026-11-29.md"
REPORT_MUST_CONTAIN = "外部 checker"

# 原始 300m_2000 产物不许被覆盖：只检查它仍在，不检查内容。
BASELINE_FILES = (
    "lightprism_runs/300m_2000/model.pt",
    "lightprism_runs/300m_2000/train_log.json",
)


def check(root: Path) -> list[str]:
    problems: list[str] = []

    for rel in REQUIRED_FILES:
        p = root / rel
        if not p.exists():
            problems.append(f"缺失: {rel}")
        elif not p.is_file():
            problems.append(f"不是文件: {rel}")
        elif p.stat().st_size == 0:
            problems.append(f"空文件: {rel}")

    report = root / REPORT_PATH
    if report.is_file() and report.stat().st_size > 0:
        text = report.read_text(encoding="utf-8", errors="replace")
        if REPORT_MUST_CONTAIN not in text:
            problems.append(f"报告缺字样「{REPORT_MUST_CONTAIN}」: {REPORT_PATH}")

    for rel in BASELINE_FILES:
        p = root / rel
        if not p.exists():
            problems.append(f"基线产物丢失（不许覆盖 300m_2000）: {rel}")

    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-0561 A/B 产物验收")
    ap.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent.parent),
        help="仓库根目录（默认本脚本上一级）",
    )
    args = ap.parse_args(argv)
    root = Path(args.root).expanduser().resolve()

    problems = check(root)

    print(f"检查根目录: {root}")
    for rel in REQUIRED_FILES:
        p = root / rel
        if p.is_file():
            print(f"  [OK]   {rel}  ({p.stat().st_size} B)")
        else:
            print(f"  [MISS] {rel}")

    if problems:
        print("\n验收未通过：")
        for item in problems:
            print(f"  - {item}")
        return 1

    print("\n验收通过：A/B 两份 checkpoint、两份无约束评测、报告均齐备，300m_2000 未被覆盖。")
    return 0


if __name__ == "__main__":
    sys.exit(main())