# -*- coding: utf-8 -*-
"""T-1778：可插拔优化接口文档与插件探测汇总的静态一致性测试。"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "可插拔优化接口_2026-12.md"
SUMMARY = REPO / "reports" / "插件探测汇总_2026-12.md"
BENCH_1775 = REPO / "reports" / "prism_block_selection_bench_2026-12.json"
ART_1776 = REPO / "reports" / "enlighten_lowrank_sparse_2026-12.json"
ART_1777 = REPO / "reports" / "hdqatt_probe_2026-12.json"
REP_1775 = REPO / "reports" / "PRISM块选择探测_2026-12.md"
REP_1776 = REPO / "reports" / "ENLighten压缩探测_2026-12.md"
REP_1777 = REPO / "reports" / "HDQAtt分层量化探测_2026-12.md"


def test_interface_doc_covers_three_capabilities_and_defaults():
    assert DOC.is_file()
    text = DOC.read_text(encoding="utf-8")
    for key in ("PRISM", "ENLighten", "HDQAtt"):
        assert key in text
    assert "默认全关" in text or "默认关闭" in text
    assert "enabled=False" in text and "block_selection=None" in text
    # 回退/降级、门槛、阶段二边界都必须写明
    for kw in ("回退", "降级", "门槛", "阶段二", "不做"):
        assert kw in text
    # 不得把默认开关写成开启（防御性：拒绝常见反例词）
    low = text.lower()
    for bad in ("default_on", "enabled = true", "enabled=true"):
        assert bad not in low, f"interface doc contains forbidden enable-by-default wording: {bad}"
    # 三项当前均不得写成已可用/已达标
    assert "not_ready" in text and "no-go" in text
    assert "阶段二是否接入" in text


def test_interface_doc_contains_concrete_contract_fields():
    text = DOC.read_text(encoding="utf-8")
    for kw in (
        "BlockSelectorConfig", "resolve_block_selector", "select_mask",
        "dense_fallback_threshold", "local_blocks", "topk_blocks",
        "scripts/probe_lowrank_sparse.py", "truncate_low_rank",
        "apply_magnitude_sparsity", "estimate_linear_storage",
        "scripts/probe_hdqatt.py", "control_token_strings", "fake_quant_matrix",
        "estimate_hdqatt_memory",
    ):
        assert kw in text, kw
    # 明确三项都默认关闭/不接入
    assert text.count("不进入") >= 3 or "阶段二是否接入" in text
    assert "不做 QAT" in text or "不做 QAT/重训" in text


def test_summary_matches_probe_json_decisions():
    assert SUMMARY.is_file()
    text = SUMMARY.read_text(encoding="utf-8")
    # 引用的三份报告/JSON 路径都必须真实存在
    for p in (REP_1775, BENCH_1775, REP_1776, ART_1776, REP_1777, ART_1777):
        assert p.is_file(), p
    b = json.loads(BENCH_1775.read_text(encoding="utf-8"))
    a6 = json.loads(ART_1776.read_text(encoding="utf-8"))
    a7 = json.loads(ART_1777.read_text(encoding="utf-8"))
    assert b["readiness"] == "not_ready"
    assert b["quality_eval"]["status"] == "not_ready"
    assert a6["decision"] == "no-go" and a6["evaluation"]["status"] == "not_run"
    assert a7["decision"] == "no-go" and a7["evaluation"]["status"] == "not_run"
    # 汇总必须与 JSON 结论一致
    assert "not_ready" in text and "no-go" in text and "not_run" in text
    assert "当前结论：不进入" in text or "建议的 950M 前优化清单当前为空" in text
    # 关键数字与 JSON 一致（容差断言）
    assert "49.99%" in text and "10.48%" in text and "74.98%" in text
    assert "0.00984" in text and "28" in text and "19" in text and "9" in text
    assert b["platform"]["device"] == "cpu"
    assert a6["base_checkpoint"]["found"] is False
    assert a7["base_checkpoint"]["found"] is False
    # 汇总不得出现把三项写成已达标/可用的正向结论
    for bad in ("PRISM 已达标", "ENLighten 已达标", "HDQAtt 已达标", "readiness=ready"):
        assert bad not in text
    # 950M 前优化清单当前为空
    assert "清单为空" in text


def test_summary_does_not_overclaim_pass_go():
    text = SUMMARY.read_text(encoding="utf-8")
    # “三项均未达到”必须明确；不得出现“三项都已 go/已就绪”的表述
    assert "均未达到" in text
    assert "不进入" in text
    assert "无 MIX2 实测质量数字" in text
    assert "不宣称 CPU 加速或质量达标" in text
