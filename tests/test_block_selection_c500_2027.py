#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1806 判据：PRISM 块选择 C500 真机基准（静态 + 插件默认关闭纯逻辑；无 torch）。"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
J = REPO / "reports" / "prism_block_selection_bench_2027-01.json"
MD = REPO / "reports" / "PRISM块选择探测_2027-01.md"

FULL_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
SLIM_SHA = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"


def _j():
    return json.loads(J.read_text(encoding="utf-8"))


def test_artifacts_exist_nonempty():
    for p in (J, MD):
        assert p.is_file() and p.stat().st_size > 500, p
    assert J.stat().st_size < 300_000


def test_platform_device_and_checkpoint_provenance():
    d = _j()
    plat = d["platform"]
    assert plat["device"] == "cuda"
    assert plat["gpu"] == "MetaX C500"
    assert plat["cuda_available"] is True
    assert plat["fallback"] is False
    q = d["quality_eval"]
    assert q["status"] == "measured"
    assert q["checkpoint"] == "/workspace/work/MIX2_best.pt"
    pv = q["checkpoint_provenance"]
    assert pv["file_sha256"] == SLIM_SHA and pv["source_sha256"] == FULL_SHA
    assert pv["step"] == 4900 and pv["slim"] is True and pv["mode"] == "slim"
    assert pv["provenance"] == "slim_source_sha_match"
    assert pv["file_sha256"] != pv["source_sha256"]


def test_attention_and_model_bench_dense_vs_budgets():
    d = _j()
    att = d["attention_bench"]
    mod = d["model_bench"]
    assert len(att) == 6 and len(mod) == 6
    assert {r["budget"] for r in att} == {"dense", "0.5", "0.25"}
    assert {r["seq_len"] for r in att} == {2048, 4096}
    assert {r["budget"] for r in mod} == {"dense", "0.5", "0.25"}
    for r in att:
        assert r["prefill_ms"] is not None and r["decode_step_ms"] is not None
        assert r["peak_memory_mb"] is not None and r["repeats"] == 3
    for r in mod:
        assert r["prefill_ms"] is not None and 0.0 < r["argmax_agreement_vs_dense"] <= 1.0
    dense_rows = [r for r in mod if r["budget"] == "dense"]
    assert all(r["argmax_agreement_vs_dense"] == 1.0 and r["ppl_delta_pct"] == 0.0 for r in dense_rows)


def test_quality_eval_dense_vs_sparse_and_gate():
    d = _j()
    q = d["quality_eval"]
    pb = {r["budget"]: r for r in q["per_budget"]}
    assert set(pb) == {"dense", "0.5", "0.25"}
    dense = pb["dense"]
    assert dense["n"] == 30 and dense["semantic_ok"] == 12 and dense["check_pass"] == 30
    assert dense["speedup_vs_dense"] == 1.0
    assert dense["elapsed_s"] > 0 and dense["peak_memory_mb"] > 0
    for b in ("0.5", "0.25"):
        r = pb[b]
        assert r["n"] == 30 and r["elapsed_s"] > 0
        assert r["speedup_vs_dense"] is not None
        # 质量门槛：semantic_ok / check_pass 下降 ≤1 题且必须有加速
        assert r["semantic_ok"] <= dense["semantic_ok"]
        assert r["check_pass"] <= dense["check_pass"]
    # 0.5：语义掉 2 题 + 无加速；0.25：语义掉 12 题 + 无加速 → 都不过门槛
    assert pb["0.5"]["semantic_ok"] == 10 and pb["0.5"]["speedup_vs_dense"] < 1.0
    assert pb["0.25"]["speedup_vs_dense"] < 1.0
    assert q["readiness"] == "no-go" and q["passing_budgets"] == []
    assert d["readiness"] == "no-go"
    assert q["thresholds"]["semantic_drop_max_questions"] == 1
    assert q["thresholds"]["check_pass_drop_max_questions"] == 1
    assert q["thresholds"]["require_speedup_vs_dense"] is True


def test_plugin_default_disabled_and_gate_logic_pure():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bs", REPO / "scripts" / "bench_block_selection.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # 质量门槛纯逻辑：未测不写 go
    assert mod.quality_gate_decision([])["readiness"] == "not_ready"
    dense = {"budget": "dense", "semantic_ok": 12, "check_pass": 30, "elapsed_s": 100.0}
    slower = {"budget": "0.5", "semantic_ok": 12, "check_pass": 30, "elapsed_s": 120.0, "speedup_vs_dense": 0.8333}
    g = mod.quality_gate_decision([dense, slower])
    assert g["readiness"] == "no-go" and g["passing"] == []
    block = (REPO / "src" / "lightprism" / "plugins" / "block_selection.py").read_text(encoding="utf-8")
    assert "enabled: bool = False" in block or "enabled=False" in block


def test_markdown_content():
    md = MD.read_text(encoding="utf-8")
    for kw in ("C500 真机", "MetaX C500", "readiness：**no-go**", SLIM_SHA, FULL_SHA,
               "slim_source_sha_match", "| 2048 | dense |", "| 4096 | 0.25 |",
               "| dense | 30 | 12 | 30 |", "| 0.5 | 30 | 10 | 30 |",
               "插件默认关闭"):
        assert kw in md, kw
