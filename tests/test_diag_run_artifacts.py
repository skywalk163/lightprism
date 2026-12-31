#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1770 判据：三面板诊断产物 schema、判定一致性与反证。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_diag_l1_breakdown.py"
RESULT_JSON = REPO / "reports" / "diag_l1_breakdown_2026-12.json"
RESULT_MD = REPO / "reports" / "diag_l1_breakdown_2026-12.md"

ALLOWED_ATTRIBUTION = {
    "probe_power_insufficient", "curriculum_switch_timing",
    "validation_signal_problem", "missing_edit_supervision",
    "capacity_300m_insufficient", "unexplained",
}


def _load():
    spec = importlib.util.spec_from_file_location("run_diag_l1_breakdown", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


runmod = _load()


def _data():
    return json.loads(RESULT_JSON.read_text(encoding="utf-8"))


def test_schema_and_required_fields():
    d = _data()
    assert d["schema_version"] == 1
    assert d["task"] == "T-1770"
    assert d["checkpoint"]["expected_sha256"] == runmod.EXPECTED_CKPT_SHA
    assert len(d["checkpoint"]["expected_sha256"]) == 64
    assert d["checkpoint"]["path"]
    for key in ("verified", "loaded", "exists", "actual_sha256"):
        assert key in d["checkpoint"]
    assert d["probe"]["n"] == 30
    assert d["probe"]["set_sha256"] and len(d["probe"]["set_sha256"]) == 64
    assert set(d["panels"]) == {
        "1a_decision_teacher_forced", "1b_decision_free_generation",
        "2_validation_calibration", "3_repair_edit_f1",
    }
    assert d["platform"] and d["elapsed_s"] >= 0
    assert d["attribution"]["triggered"]
    assert set(d["attribution"]["attribution"]).issubset(ALLOWED_ATTRIBUTION)
    # 优先级顺序固定
    assert d["attribution"]["priority_order"][0] == "probe_power_insufficient"
    assert d["contrast"]["MIX3FIX"]["measured"] is False
    assert d["contrast"]["COPYFT"]["measured"] is False


def test_panel1b_and_panel2_numbers_from_mix2_archive():
    d = _data()
    p1b = d["panels"]["1b_decision_free_generation"]
    assert p1b["n"] == 30
    assert p1b["decision_token_count"] == 0
    assert p1b["total_tokens"] > 0
    assert p1b["decision_density_pooled"] == 0.0
    assert p1b["legal_decision_exact_match_rate"] is None  # 无真值决策序列，不编造
    p2 = d["panels"]["2_validation_calibration"]
    assert p2["n"] == 30
    assert p2["n_with_probs"] == 0
    # 无概率字段时校准指标必须为 null，不得伪造数字
    assert p2["ece"] is None
    assert p2["brier_multiclass"] is None
    assert p2["brier_pass_binary"] is None
    assert p2["blind_pass_rate_over_failures"] == 1.0
    assert p2["prediction_counts"] == {"PASS": 30}
    assert p2["err_total"] < p2["err_reliability_min"]
    assert p2["err_reliability"] == "仅方向参考"


def test_unavailable_panels_not_marked_pass():
    d = _data()
    p1a = d["panels"]["1a_decision_teacher_forced"]
    p3 = d["panels"]["3_repair_edit_f1"]
    assert p1a["status"] == "unavailable"
    assert p1a["available"] is False
    assert p1a["verdict"] == "low_power"
    assert p1a["verdict"] != "pass"
    assert p3["status"] == "unavailable"
    assert p3["available"] is False
    assert p3["n"] == 0
    assert p3["micro_f1"] is None
    assert "1a_decision_teacher_forced" in d["unavailable_panels"]
    assert "3_repair_edit_f1" in d["unavailable_panels"]


def test_attribution_matches_t1769_priority_and_no_unknown_pass():
    d = _data()
    assert d["t1769_audit"]["verdict"] == "probe_power_insufficient"
    assert d["attribution"]["attribution"][0] == "probe_power_insufficient"
    assert "capacity_300m_insufficient" not in d["attribution"]["triggered"]
    md = RESULT_MD.read_text(encoding="utf-8")
    for kw in ("三面板", "probe_power_insufficient", "unavailable", "低样本", "checkpoint"):
        assert kw in md
    assert "unknown" in md.lower() or "未测" in md


def test_determine_attribution_rules():
    # 无探针问题、1a 会读、1b 不吐 → curriculum_switch_timing
    r = runmod.determine_attribution(
        probe_low_power=False,
        p1a={"accuracy_micro": 0.8, "majority_class_baseline_macro": 0.5, "low_power_points": []},
        p1b={"decision_density_pooled": 0.0, "legal_decision_exact_match_rate": 0.0},
        p2={"n_with_probs": 0}, p3={"n": 0},
        probe_support_lt_20=False, probe_majority_ge_90=False, probe_width_gt_20pp=False,
    )
    assert r["triggered"] == ["curriculum_switch_timing"]
    # 探针 low_power 永远优先级 1
    r2 = runmod.determine_attribution(
        probe_low_power=True,
        p1a={"accuracy_micro": 0.9, "majority_class_baseline_macro": 0.5, "low_power_points": []},
        p1b={"decision_density_pooled": 0.0, "legal_decision_exact_match_rate": 0.0},
        p2={"n_with_probs": 0}, p3={"n": 0},
        probe_support_lt_20=True, probe_majority_ge_90=True, probe_width_gt_20pp=True,
    )
    assert r2["triggered"][0] == "probe_power_insufficient"
    # 面板 2 盲 PASS + 有概率 → validation_signal_problem
    r3 = runmod.determine_attribution(
        probe_low_power=False,
        p1a={"accuracy_micro": 0.2, "majority_class_baseline_macro": 0.9, "low_power_points": []},
        p1b={"decision_density_pooled": 0.0, "legal_decision_exact_match_rate": None},
        p2={"n_with_probs": 60, "ece": 0.2, "brier_multiclass": 0.4,
            "blind_pass_rate_over_failures": 0.5, "failure_recall": 0.1},
        p3={"n": 0}, probe_support_lt_20=False, probe_majority_ge_90=False,
        probe_width_gt_20pp=False,
    )
    assert "validation_signal_problem" in r3["triggered"]
    # 面板 3 n>=60 且 F1 低 → missing_edit_supervision
    r4 = runmod.determine_attribution(
        probe_low_power=False,
        p1a={"accuracy_micro": 0.2, "majority_class_baseline_macro": 0.9, "low_power_points": []},
        p1b={"decision_density_pooled": 0.0, "legal_decision_exact_match_rate": None},
        p2={"n_with_probs": 0}, p3={"n": 60, "micro_f1": 0.1, "normalized_exact_match_rate": 0.1},
        probe_support_lt_20=False, probe_majority_ge_90=False, probe_width_gt_20pp=False,
    )
    assert "missing_edit_supervision" in r4["triggered"]


def test_report_consistency_with_json():
    d = _data()
    md = RESULT_MD.read_text(encoding="utf-8")
    assert d["checkpoint"]["expected_sha256"] in md
    assert str(d["panels"]["1b_decision_free_generation"]["total_tokens"]) in md
    assert "probe_power_insufficient" in md
