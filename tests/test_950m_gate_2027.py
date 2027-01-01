#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1809 判据：950M 门禁复核与 lightprism-c500 小结的文档一致性（静态；无 torch）。"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "reports"
GATE = R / "950M门槛复核_2027-01.md"
SUMMARY = R / "lightprism-c500小结_2027-01.md"


def _load(name):
    return json.loads((R / name).read_text(encoding="utf-8"))


def test_artifacts_exist_small_and_no_large_files():
    for p in (GATE, SUMMARY):
        assert p.is_file() and p.stat().st_size > 2000, p
        assert p.stat().st_size < 100_000
    for n in ("mix2_decision_preds_2027-01.jsonl", "mix2_repair_smoke_preds_2027-01.jsonl"):
        assert (R / n).stat().st_size <= 2_000_000


def test_five_gates_and_explicit_no_950m_training():
    t = GATE.read_text(encoding="utf-8")
    for kw in ("门禁 1", "门禁 2", "门禁 3", "门禁 4", "门禁 5",
               "Owner 签字：____________________ 日期：__________",
               "五项门禁未全部通过，不启动任何 950M 训练，也不解锁 950M",
               "本卡不启动任何 950M 训练；五项门禁全部通过且 owner 签字后才能另开训练卡"):
        assert kw in t, kw
    # 不代签
    assert "Owner 签字：AI" not in t and "代签：" not in t
    # 未过项不能写成通过
    assert "| 1 | 三面板诊断结论已出，且已按归因完成至少一次单变量修复/验证 | **未通过" in t
    assert "| 2 | PAIRCAUSAL 结果已出且判定为 pass/partial，并有明确后续单变量 | **未通过" in t
    assert "| 5 | owner 签字栏 | **待签（留空）**" in t
    assert "| 3 | 插件汇总完成，三项均有明确 go/no-go、默认关闭与回退条件 | **通过**" in t
    assert "| 4 | 950M 资源评估：参数校验 + 单步耗时/显存基准（或外推并写清方法/误差）+ 建议步数/token/数据配方/评测/回滚 | **条件通过（参数校验 + 外推；未实测 950M）**" in t


def test_gate1_consistent_with_t1804_real_artifact():
    d = _load("diag_l1_breakdown_2027-01.json")
    t = GATE.read_text(encoding="utf-8")
    p = d["panels"]
    assert p["1a_decision_teacher_forced"]["status"] == "measured"
    assert p["3_repair_edit_f1"]["status"] == "measured"
    assert str(p["1a_decision_teacher_forced"]["accuracy_micro"]) in t
    assert str(p["2_validation_calibration"]["ece"]) in t
    assert str(p["3_repair_edit_f1"]["micro_f1"]) in t
    for item in d["attribution"]["attribution"]:
        assert item in t, item
    assert d["checkpoint"]["source_sha256"] in t
    assert d["checkpoint"]["actual_sha256"] in t


def test_gate2_blocked_not_pass():
    pc = _load("paircausal_summary_2027-01.json")
    t = GATE.read_text(encoding="utf-8")
    assert pc.get("verdict") == "blocked" or pc.get("status") == "blocked"
    assert pc.get("steps_completed") == 0
    assert "blocked" in t and "steps=0" in t
    assert "verdict=pass" not in t and "PAIRCAUSAL 判定 pass" not in t


def test_gate3_consistent_with_three_probe_artifacts():
    t = GATE.read_text(encoding="utf-8")
    prism = _load("prism_block_selection_bench_2027-01.json")
    enl = _load("enlighten_lowrank_sparse_2027-01.json")
    hdq = _load("hdqatt_probe_2027-01.json")
    assert prism["readiness"] == "no-go"
    assert enl["decision"] == "no-go"
    assert hdq["decision"] == "go"
    by = {r["plan"]: r for r in hdq["scan_results"]}
    assert by["token_rows_int8_blocks_int8"]["decision"] == "go"
    assert by["token_rows_int8_blocks_fp16"]["decision"] == "no-go"
    assert by["token_rows_int4_blocks_int4"]["decision"] == "no-go"
    assert str(prism["quality_eval"]["per_budget"][0]["semantic_ok"]) in t
    assert "no-go" in t and "token_rows_int8_blocks_int8" in t
    assert "默认关闭" in t and "回退条件" in t
    assert prism["quality_eval"]["plugin_default_enabled"] is False
    assert hdq["control_tokens"]["count"] == 28


def test_gate4_params_recipe_protocol_rollback():
    t = GATE.read_text(encoding="utf-8")
    cfg = json.loads((REPO / "configs" / "1b.json").read_text(encoding="utf-8"))
    assert cfg["dim"] == 1536 and cfg["n_layers"] == 30 and cfg["n_heads"] == 12
    assert cfg["vocab_size"] == 65536
    for kw in ("950,111,232", "849,447,936", "29.0 s/step", "2.46 h", "≥40GB",
               "8.63 s/step", "MIX2", "79,311", "b73d6167",
               "L0 60 + L1 60", "max_new_tokens=480", "constrain_structure=true",
               "max_same_token_run=0", "回滚 MIX2", "未实测 950M", "外推"):
        assert kw in t, kw


def test_summary_consistent_with_all_2027_artifacts():
    s = SUMMARY.read_text(encoding="utf-8")
    for card in ("T-1802", "T-1803", "T-1804", "T-1805", "T-1806", "T-1807", "T-1808", "T-1809", "T-1810"):
        assert card in s, card
    # T-1802 blocked_missing_sources / MIX2 数据缺失
    assert "blocked_missing_sources" in s and "79,311" in s and "b73d6167" in s
    # T-1803 no-go / 成本
    assert "no-go" in s and "1.47" in s and "17.26" in s
    # T-1804 数字
    assert "0.8667736757624398" in s and "fail_zero_signal" in s and "0/4784" in s
    # T-1805 blocked steps=0
    assert "T-1805" in s and "steps=0" in s and "blocked" in s
    # T-1806 / T-1807 / T-1808 核心数字
    assert "12/30" in s and "0.626" in s and "0.253" in s
    assert "29.27%" in s and "50.8%" in s and "248.5%" in s
    assert "49.99%" in s and "0.866774" in s and "0.1333" in s
    # 950M 未解锁声明
    assert "不启动任何 950M 训练" in s
    for kw in ("985" if False else "986357", "spec 333", "2 积分", "986332", "986259", "1954.4"):
        assert kw in s, kw
    # 一致性：小结引用的 verdict/decision 与 JSON 一致
    assert _load("paircausal_summary_2027-01.json").get("steps_completed") == 0
    assert _load("hdqatt_probe_2027-01.json")["decision"] == "go"
    assert _load("enlighten_lowrank_sparse_2027-01.json")["decision"] == "no-go"
    assert _load("prism_block_selection_bench_2027-01.json")["readiness"] == "no-go"


def test_no_g2_tokenspace_or_ladder_change_in_reports():
    # 报告声明未改 G2/题面/checker/TokenSpace；核对 ladder 文件行数仍为 60/60（未删题）
    for lv in ("L0", "L1"):
        d = json.loads((REPO / "data" / "eval" / "ladder" / f"{lv}.json").read_text(encoding="utf-8"))
        items = d["items"] if isinstance(d, dict) else d
        assert len(items) == 60
    hdq = _load("hdqatt_probe_2027-01.json")
    assert hdq["gates"]["L0_counts_toward_min"] == 59
    assert hdq["gates"]["L1_semantic_ok_min"] == 21
    assert hdq["control_tokens"]["decision_count"] == 19
    assert hdq["control_tokens"]["validation_count"] == 9
