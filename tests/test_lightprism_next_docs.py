#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1780 判据：README / 训练与推理 / 系列小结口径一致与诚实边界。"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
DOC = REPO / "docs" / "训练与推理.md"
SUMMARY = REPO / "reports" / "lightprism-next小结_2026-12.md"


def _all_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in (README, DOC, SUMMARY))


def test_files_exist_and_required_keywords():
    for p in (README, DOC, SUMMARY):
        assert p.is_file(), p
        assert len(p.read_text(encoding="utf-8")) > 500
    t = _all_text()
    for kw in ("lightprism-next", "三面板", "配对", "可插拔", "950M",
               "probe_power_insufficient", "PAIRCAUSAL", "blocked", "Wilson"):
        assert kw in t, kw


def test_commands_and_protocol_links_present():
    t = _all_text()
    for cmd in ("scripts/audit_probe_power.py", "scripts/diag_l1_breakdown.py",
                "scripts/run_diag_l1_breakdown.py",
                "scripts/build_repair_pairs.py --causal-build",
                "scripts/build_repair_pairs.py --selftest"):
        assert cmd in t, cmd
    for ref in ("reports/DIAG协议_2026-12.md",
                "reports/探针判别力审计_2026-12.md",
                "reports/diag_l1_breakdown_2026-12.md",
                "reports/配对修复数据协议_2026-12.md",
                "reports/配对修复数据_2026-12.md",
                "reports/下一单变量训练预注册_PAIRCAUSAL_2026-12.md",
                "reports/PAIRCAUSAL真训_2026-12.md",
                "reports/950M门槛复核_2026-12.md",
                "reports/lightprism-next小结_2026-12.md"):
        assert ref in t, ref
    # 引用的报告/文档路径：存在的必须是仓内文件且不是空引用
    for m in set(re.findall(r"(?:reports|docs)/[^\s`)\]|，,。;；]+", t)):
        p = REPO / m
        if p.exists():
            assert p.is_file(), m
        else:
            # 未产出项必须在文中明确标记（未交付/尚未产出/待 T-1778）
            assert any(k in t for k in ("未交付", "尚未产出", "待 T-1778")), m


def test_plugin_default_off_and_950m_not_started():
    t = _all_text()
    assert "默认全关" in t or "默认关闭" in t
    assert "enabled=False" in t or "block_selection=None" in t
    assert "不启动" in t and "950M" in t
    assert "未启动" in t
    assert "950,111,232" in t and "849,447,936" in t
    # 不能把 950M 写成已启动/已完成
    for bad in ("950M 已启动", "950M 已训练完成", "已启动 950M 训练"):
        assert bad not in t


def test_unknown_no_go_blocked_not_claimed_as_pass_or_go():
    t = _all_text()
    s = SUMMARY.read_text(encoding="utf-8")
    # T-1774 必须是 blocked，不能在小结中被写成 pass
    line_1774 = next(line for line in s.splitlines() if "| T-1774 |" in line)
    assert "blocked" in line_1774
    assert "未伪造" in line_1774 or "未启动" in line_1774
    # T-1776/T-1777/T-1778 必须明确未交付，不能写 go
    for tid in ("T-1776", "T-1777", "T-1778"):
        line = next(line for line in s.splitlines() if f"| {tid} |" in line)
        assert "未交付" in line, tid
        assert "| go |" not in line and "pass" not in line.lower()
    # T-1775 是 not_ready，不是 go
    line_1775 = next(line for line in s.splitlines() if "| T-1775 |" in line)
    assert "not_ready" in line_1775
    # 不能出现把 unknown/no-go 写成 pass/go 的断言式短语
    for bad in ("未知项均为 pass", "全部 go", "全部通过（950M）"):
        assert bad not in t
    # 诚实边界必须覆盖合成数据/未启动 950M/未接光学硬件/未实现 lightharness 编辑日志
    for kw in ("合成任务", "不代表真实 lightharness 编辑日志", "未接光学硬件",
               "未实现 lightharness 编辑日志", "不启动 950M"):
        assert kw in s or kw in t, kw


def test_report_numbers_consistent_with_summary():
    s = SUMMARY.read_text(encoding="utf-8")
    # 关键数字来自已落盘报告
    for kw in ("241", "1,456", "FIX n=10", "27.8pp", "402 行",
               "4,784", "18/18", "40%", "28d9b0386bb1ed570acd1ef019f530d04c38d8ba4bd8ec95e3738951182e9277"):
        assert kw in s, kw
    # 950M 数字一致
    assert "950,111,232" in s and "849,447,936" in s
    assert "306" in s and "2.46" in s
    # 小节结构与引用
    for h in ("## 1. 结果总表", "## 2. 关键结论", "## 3. 诚实边界", "## 4. 复现入口"):
        assert h in s
