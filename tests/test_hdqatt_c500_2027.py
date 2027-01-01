#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1808 判据：HDQAtt 分层量化 C500 真机探测产物（静态 + 门槛纯逻辑；无 torch）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
J = REPO / "reports" / "hdqatt_probe_2027-01.json"
MD = REPO / "reports" / "HDQAtt分层量化探测_2027-01.md"
SCRIPT = REPO / "scripts" / "probe_hdqatt.py"
FULL_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
SLIM_SHA = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
PLANS = ["token_rows_int8_blocks_fp16", "token_rows_int8_blocks_int8", "token_rows_int4_blocks_int4"]


def _load():
    spec = importlib.util.spec_from_file_location("probe_hdqatt", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


hq = _load()


def _j():
    return json.loads(J.read_text(encoding="utf-8"))


def test_artifacts_exist_and_small():
    for p in (J, MD, SCRIPT):
        assert p.is_file() and p.stat().st_size > 500, p
    assert J.stat().st_size < 300_000


def test_checkpoint_provenance_and_platform():
    d = _j()
    assert d["task"] == "T-1808"
    ck = d["base_checkpoint"]
    assert ck["found"] is True and ck["sha_match"] is True
    assert ck["mode"] == "slim" and ck["slim"] is True
    assert ck["sha256"] == SLIM_SHA and ck["source_sha256"] == FULL_SHA
    assert ck["expected_sha256"] == FULL_SHA and ck["step"] == 4900
    assert ck["provenance"] == "slim_source_sha_match"
    assert d["platform"]["device"] == "cuda"
    assert d["platform"]["gpu"] == "MetaX C500"
    assert d["platform"]["cuda_available"] is True
    assert d["checkpoint_unchanged"] is True


def test_three_plans_metrics_and_gate_consistency():
    d = _j()
    gates = d["gates"]
    assert gates == {"L0_counts_toward_min": 59, "L1_semantic_ok_min": 21,
                     "decision_acc_drop_max_pp": 1.0, "ECE_worsen_max": 0.03,
                     "memory_reduction_min": 0.20}
    rows = d["scan_results"]
    assert [r["plan"] for r in rows] == PLANS
    by = {r["plan"]: r for r in rows}
    for r in rows:
        g = r["G2"]
        for k in ("L0_counts_toward", "L1_semantic_ok", "L1_check_pass"):
            assert isinstance(g[k], int), k
        assert r["decision_token_accuracy"] is not None
        assert r["decision_acc_drop_pp"] is not None
        assert r["validation_ECE"] is not None and r["ECE_worsen"] is not None
        assert r["memory_reduction"] is not None and r["memory_reduction"] > 0
        assert r["status"] == "evaluated"
        # 门槛纯逻辑与产物决策一致
        expect = hq.decide_entry(
            L0=g["L0_counts_toward"], L1=g["L1_semantic_ok"],
            decision_acc_drop_pp=r["decision_acc_drop_pp"],
            ece_worsen=r["ECE_worsen"], memory_reduction=r["memory_reduction"])
        assert r["decision"] == expect, r["plan"]

    a = by["token_rows_int8_blocks_fp16"]
    b = by["token_rows_int8_blocks_int8"]
    c = by["token_rows_int4_blocks_int4"]
    # fp16 blocks：质量/acc/ECE 过，但权重降幅 10.5% < 20% → no-go
    assert a["G2"]["L0_counts_toward"] == 60 and a["G2"]["L1_semantic_ok"] == 22
    assert a["G2"]["L1_check_pass"] == 59
    assert a["decision_acc_drop_pp"] <= 1.0 and a["ECE_worsen"] <= 0.03
    assert a["memory_reduction"] < 0.20 and a["decision"] == "no-go"
    # int8 blocks：五门槛全过 → go（权重降幅 ~50%）
    assert b["G2"]["L0_counts_toward"] == 60 and b["G2"]["L1_semantic_ok"] == 22
    assert b["decision_acc_drop_pp"] <= 1.0 and b["ECE_worsen"] <= 0.03
    assert b["memory_reduction"] >= 0.20 and b["decision"] == "go"
    # int4：L1 语义 18 < 21 且 ECE 恶化 0.1333 > 0.03 → no-go
    assert c["G2"]["L0_counts_toward"] == 60 and c["G2"]["L1_semantic_ok"] == 18
    assert c["ECE_worsen"] > 0.03 and c["decision"] == "no-go"
    # 全局决策 = 任一方案 go；未测方案不存在（3 个都有 measured 数字）
    assert d["decision"] == ("go" if any(r["decision"] == "go" for r in rows) else "no-go")
    assert d["decision"] == "go"
    assert len(rows) == 3 and all(r["decision"] in ("go", "no-go") for r in rows)


def test_control_tokens_unchanged_and_no_writeback_policy():
    d = _j()
    ct = d["control_tokens"]
    assert ct["count"] == 28 and ct["decision_count"] == 19 and ct["validation_count"] == 9
    assert "不写回/不覆盖原 checkpoint" in d["method"]["checkpoint_policy"]
    # 原脚本门槛常量未被放宽
    assert hq.GATES == {"L0_counts_toward_min": 59, "L1_semantic_ok_min": 21,
                        "decision_acc_drop_max_pp": 1.0, "ECE_worsen_max": 0.03,
                        "memory_reduction_min": 0.20}
    assert [p["name"] for p in hq.PLANS] == PLANS
    # 未测不写 go
    assert hq.decide_entry(L0=None, L1=22, decision_acc_drop_pp=0.0, ece_worsen=0.0,
                           memory_reduction=0.5) == "no-go"


def test_markdown_content():
    md = MD.read_text(encoding="utf-8")
    for kw in ("T-1808", "结论：**go**", SLIM_SHA, FULL_SHA, "mode=slim", "MetaX C500",
               "token_rows_int8_blocks_fp16", "token_rows_int8_blocks_int8",
               "token_rows_int4_blocks_int4", "checkpoint 未被修改：True",
               "| token_rows_int8_blocks_int8 | 60 | 22 | 59 | 0.866774 | -0.0 | 0.6 | 0.0 |",
               "| token_rows_int4_blocks_int4 | 60 | 18 | 48 |"):
        assert kw in md, kw
