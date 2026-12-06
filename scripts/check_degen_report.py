"""T-0654 报告自检：退化排查报告的必备结论与证据是否都在。

只做两件事：
1. 报告存在且体量合理（不是空壳）；
2. 关键数字/作业号都在，防止后续改报告时把证据写丢。

用法：python scripts/check_degen_report.py [报告路径]
"""
from __future__ import annotations

import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "reports" / "退化排查_2026-12.md"

# 必须在报告里出现的锚点：(说明, 子串)
ANCHORS: list[tuple[str, str]] = [
    ("四条判定", "排除为主因"),
    ("数据排除项数字", "0.07%"),
    ("数据排除项作业号", "1345582"),
    ("采样对照作业号", "1345583"),
    ("采样对照重复行", "11/60"),
    ("预算排除项截断", "179/220"),
    ("主因占比", "58.2%"),
    ("能跑通但答案错", "45"),
    ("语义 0/220", "0/220"),
    ("对 T-0630 的影响", "T-0630"),
    ("对 T-0580 的影响", "T-0580"),
]

MIN_BYTES = 2000


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else DEFAULT
    if not path.exists():
        print(f"FAIL 报告不存在：{path}")
        return 1
    raw = path.read_bytes()
    if len(raw) < MIN_BYTES:
        print(f"FAIL 报告过短：{len(raw)} 字节 < {MIN_BYTES}")
        return 1
    text = raw.decode("utf-8")

    missing = [(why, sub) for why, sub in ANCHORS if sub not in text]
    if missing:
        print(f"FAIL 报告缺 {len(missing)} 处证据锚点：")
        for why, sub in missing:
            print(f"  - {why}: 未找到 {sub!r}")
        return 1

    print(f"OK {path.name}：{len(raw)} 字节，{len(ANCHORS)} 处锚点齐全")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
