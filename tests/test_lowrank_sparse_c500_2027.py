#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1807 判据：ENLighten 低秩+稀疏 C500 真机压缩探测产物（静态；无 torch）。"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
J = REPO / "reports" / "enlighten_lowrank_sparse_2027-01.json"
MD = REPO / "reports" / "ENLighten压缩探测_2027-01.md"
FULL_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
SLIM_SHA = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"


def _j():
    return json.loads(J.read_text(encoding="utf-8"))


def test_artifacts_exist_and_small():
    for p in (J, MD):
        assert p.is_file() and p.stat().st_size > 500, p
    assert J.stat().st_size < 300_000


def test_checkpoint_provenance_slim_only():
    d = _j()
    ck = d["base_checkpoint"]
    assert ck["found"] is True and ck["sha_match"] is True
    assert ck["mode"] == "slim" and ck["slim"] is True
    assert ck["sha256"] == SLIM_SHA
    assert ck["source_sha256"] == FULL_SHA
    assert ck["expected_sha256"] == FULL_SHA
    assert ck["step"] == 4900
    assert ck["sha256"] != ck["source_sha256"]  # 不伪造 full sha


def test_evaluation_real_c500_and_val_loss_protocol():
    d = _j()
    ev = d["evaluation"]
    assert ev["status"] == "evaluated"
    assert ev["device"] == "cuda"
    assert ev["gpu"] == "MetaX C500"
    assert ev["val_loss_baseline"] is not None and ev["val_loss_baseline"] > 0
    assert ev["val_loss_tokens"] == 1165
    assert d["checkpoint_unchanged"] is True
    assert d["task"] == "T-1807"


def test_scan_results_metrics_gates_and_no_fake_go():
    d = _j()
    gates = d["gates"]
    assert gates["L0_counts_toward_min"] == 59
    assert gates["L1_semantic_ok_min"] == 21
    assert gates["val_loss_rel_increase_max"] == 0.05
    assert gates["param_or_memory_reduction_min"] == 0.3
    rows = d["scan_results"]
    assert len(rows) == 2
    by = {(round(r["rank_ratio"], 4), round(r["sparsity"], 4)): r for r in rows}
    a = by[(0.5, 0.3)]
    b = by[(0.25, 0.5)]
    for r in rows:
        assert r["status"] == "evaluated"
        assert r["compression"]["param_reduction"] >= 0.0
        assert r["val_loss"] is not None and r["val_loss_rel_increase"] is not None
        g = r["G2"]
        assert g["L0_counts_toward"] is not None
        assert g["L1_semantic_ok"] is not None
        assert g["L1_check_pass"] is not None
        assert r["decision"] == "no-go"
        # 三门槛逐项核对：val_loss 增幅 >5% 或 L0<59 或 L1<21 或降幅<30% 任一不达标即 no-go
        ok = (g["L0_counts_toward"] >= 59 and g["L1_semantic_ok"] >= 21
              and r["val_loss_rel_increase"] <= 0.05
              and r["compression"]["param_reduction"] >= 0.3)
        assert not ok
    assert a["G2"]["L0_counts_toward"] == 60 and a["G2"]["L1_semantic_ok"] == 0
    assert a["G2"]["L1_check_pass"] == 6
    assert abs(a["val_loss_rel_increase"] - 0.508070404287336) < 1e-9
    assert abs(a["compression"]["param_reduction"] - 0.2927) < 1e-3
    assert b["G2"]["L0_counts_toward"] == 41 and b["G2"]["L1_semantic_ok"] == 0
    assert abs(b["val_loss_rel_increase"] - 2.484907891784815) < 1e-9
    assert abs(b["compression"]["param_reduction"] - 0.6464) < 1e-3
    # 未测不写 go；全局 no-go
    assert d["decision"] in ("go", "no-go")
    assert d["decision"] == "no-go"
    assert all(r["decision"] != "go" for r in rows)


def test_markdown_content():
    md = MD.read_text(encoding="utf-8")
    for kw in ("T-1807", "C500 真机", "no-go", SLIM_SHA, FULL_SHA, "step=4900",
               "| 0.5 | 0.3 | 0.2927 |", "| 0.25 | 0.5 | 0.6464 |", "2.4849",
               "原 checkpoint 未被写回：True"):
        assert kw in md, kw
