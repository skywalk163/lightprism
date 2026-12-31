#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1779 判据：950M 门禁复核报告字段、资源外推与“不启动训练”声明。"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "reports" / "950M门槛复核_2026-12.md"


def _text() -> str:
    assert REPORT.is_file()
    return REPORT.read_text(encoding="utf-8")


def test_report_exists_and_six_gates():
    t = _text()
    # 五项门禁 + 逐条证据/状态
    for i in range(1, 6):
        assert f"| {i} |" in t or f"门禁 {i}" in t
    for kw in ("门禁 1", "门禁 2", "门禁 3", "门禁 4", "门禁 5",
               "T-1770", "T-1774", "T-1778", "owner", "签字"):
        assert kw in t, kw
    assert "未全部通过" in t or "未全部通过" in t.replace(" ", "")
    assert "不启动任何 950M 训练" in t
    assert "本卡不启动任何 950M 训练" in t


def test_resource_estimate_fields():
    t = _text()
    for kw in ("950,111,232", "849,447,936", "configs/1b.json",
               "320,122,368", "253,013,504", "3.357", "29.0 s/step",
               "306 步", "20.05M token", "40 GB", "外推", "误差", "回滚",
               "Wilson", "max_new_tokens=480", "constrain_structure=true"):
        assert kw in t, kw
    assert "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259" in t
    assert "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7" in t


def test_owner_signature_blank_not_forged():
    t = _text()
    m = re.search(r"Owner 签字[:：]\s*([^\n]*)", t)
    assert m, "缺 owner 签字栏"
    sig = m.group(1)
    # 只允许留空下划线（占位），不得出现具体签名/日期
    assert re.fullmatch(r"[_\s]*", sig.split("日期")[0]), sig
    assert "未代签" in t


def test_no_false_claims_of_started_or_completed_950m():
    t = _text()
    # 不得出现“已启动/已训练完成”之类虚假结论（允许在否定句里出现）
    for bad in ("已启动 950M", "已启动任何 950M", "950M 已训练完成", "950M 已跑完"):
        assert bad not in t, bad
    assert "未启动" in t or "不启动" in t
    # 明确当前阻塞项
    for kw in ("阻塞", "未通过", "not_ready"):
        assert kw in t, kw
    # 必须引用真实报告路径
    for p in ("reports/diag_l1_breakdown_2026-12.md",
              "reports/probe_power_audit_2026-12.md",
              "reports/paircausal_summary_2026-12.json",
              "reports/PRISM块选择探测_2026-12.md"):
        assert p in t, p
