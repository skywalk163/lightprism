#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1773 判据：PAIRCAUSAL 单变量预注册报告字段/数字/边界。"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "reports" / "下一单变量训练预注册_PAIRCAUSAL_2026-12.md"


def _t() -> str:
    assert REPORT.is_file()
    return REPORT.read_text(encoding="utf-8")


def test_report_exists_and_single_variable():
    t = _t()
    for kw in ("唯一变量", "PAIRCAUSAL", "MIX2", "4,500", "5%", "15%",
               "79,311", "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"):
        assert kw in t, kw
    # 数据 sha（T-1772 审计）与行数
    m = re.search(r"4,500[^\n]*`([0-9a-f]{64})`", t)
    assert m, "缺 4,500 条数据 sha256"
    assert m.group(1) != "0" * 64


def test_init_sha_and_hyperparams():
    t = _t()
    for kw in ("f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7",
               "4900", "306", "1024", "batch-size 4", "grad-accum 16", "3e-4",
               "warmup 0", "seed 20261112", "--no-loss-mask", "literal-loss-weight 1.0",
               "copy-loss-weight 1.0", "structure-weight 0.3", "prompt-style task",
               "device cuda", "amp auto", "activation-checkpointing", "eval-every 25",
               "keep-best 1", "keep-last 1", "best_val/best_step"):
        assert kw in t, kw
    assert "c0ef890" in t  # decisions sha 占位/引用


def test_eval_protocol_and_thresholds():
    t = _t()
    for kw in ("L0 60", "L1 60", "贪心", "max_new_tokens=480",
               "constrain_structure=true", "max_same_token_run=0",
               "500", "edit-level F1", "Wilson 95%", "ECE",
               "51/60", "15/60", "25/60", "52/60", "+5pp", "0.02",
               "20–24", "20/60", "partial", "fail", "pass"):
        assert kw in t, kw
    # 安全门与判定顺序
    assert "安全门" in t
    assert "单 seed" in t and "第二 seed" in t
    assert "val_loss" in t


def test_no_out_of_scope_completed_claims():
    t = _t()
    # 预注册不得声称已经训练完成/已有结果
    for bad in ("训练已完成", "已完成训练", "实测结果：", "已完成 PAIRCAUSAL 真训"):
        assert bad not in t, bad
    assert ("未训练" in t or "不训练" in t or "零训练" in t)
    assert "T-1774" in t


def test_references_exist_and_consistent():
    t = _t()
    assert "reports/repair_pairs_audit_2026-12.json" in t
    assert "reports/diag_l1_breakdown_2026-12.json" in t
    audit_path = REPO / "reports" / "repair_pairs_audit_2026-12.json"
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        # 报告里的数据 sha 必须与审计 JSON 一致
        sha = audit["files"]["train"]["sha256"]
        assert sha in t
        assert audit["files"]["train"]["rows"] == 4500
        assert abs(audit["gates"]["token_ratio_le_15pct"]["share_of_total_after_append"]) <= 0.15
        assert abs(audit["gates"]["token_ratio_le_15pct"]["ratio_to_mix2"]) <= 0.20
