#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1883 留出 500 修复误差解剖：分类、基线容差与报告字段校验。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MOD_PATH = REPO / "scripts" / "audit_repair_errors.py"


def _load():
    spec = importlib.util.spec_from_file_location("audit_repair_errors", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load()


def _rec(i, pre, gold):
    return {"sample_id": f"RP-{i}", "family": "L1-01", "template_family": "L1-01_t0",
            "task": "task", "bug": "bug", "pre_code": pre, "gold_post_code": gold,
            "post_expected_stdout": "2\n"}


def _pred(i, text_code, *, truncated=False, structure_ok=True):
    return {"sample_id": f"RP-{i}", "family": "L1-01", "generated_post_code": text_code,
            "generated_text": "<CODE>\n" + text_code + "\n</CODE>", "generated_tokens": 10,
            "truncated": truncated, "structure_ok": structure_ok, "structure_problems": []}


class _FakeChecker:
    def check(self, code):
        return {"check_pass": True, "stdout": "999\n", "error": ""}


def test_analyze_predictions_categories_and_metrics():
    recs = [
        _rec(1, "a b c", "a b d"),
        _rec(2, "a b c", "a b d"),
        _rec(3, "a b c", "a b d"),
        _rec(4, "a b c", "a b d"),
        _rec(5, "a b c d e f g", "a b c d e f h"),
        _rec(6, "a b c", "a b d"),
        _rec(7, "a b c", "a b d"),
    ]
    preds = [
        _pred(1, ""),
        _pred(2, "a b c"),
        _pred(3, "a b e", truncated=True),
        _pred(4, "a b"),            # delete c vs gold replace c->d -> wrong_op_type
        _pred(5, "a x c y e z g h"),  # 4 ops vs 1 gold op -> over_edit
        _pred(6, "a b e"),          # same op type replace, content differs, checker pass stdout mismatch -> semantic
        _pred(7, "a b e"),          # no checker -> other_edit_mismatch
    ]
    res = MOD.analyze_predictions(recs[:6], preds[:6], checker=_FakeChecker())
    cats = {r["sample_id"]: r["failure_category"] for r in res["detail"]}
    assert cats["RP-1"] == "empty_code"
    assert cats["RP-2"] == "no_edit"
    assert cats["RP-3"] == "truncated_or_structure_error"
    assert cats["RP-4"] == "wrong_op_type"
    assert cats["RP-5"] == "over_edit"
    assert cats["RP-6"] == "semantic_error"
    assert res["metrics"]["n"] == 6
    assert res["metrics"]["micro_f1"] == 0.0
    assert "top_failures" in res and len(res["top_failures"]) > 0
    assert "L1-01" in res["by_family"]
    res2 = MOD.analyze_predictions([recs[6]], [preds[6]])
    assert res2["detail"][0]["failure_category"] == "other_edit_mismatch"


def test_baseline_comparison_exact_tolerance_mismatch():
    exact_metrics = {
        "micro_precision": MOD.BASELINE_T1819["micro_precision"],
        "micro_recall": MOD.BASELINE_T1819["micro_recall"],
        "micro_f1": MOD.BASELINE_T1819["micro_f1"],
        "macro_f1": MOD.BASELINE_T1819["macro_f1"],
    }
    c0 = MOD.compare_baseline(exact_metrics)
    assert c0["consistency"] == "exact" and c0["exact_match_to_t1819"] is True
    near = dict(exact_metrics, micro_f1=exact_metrics["micro_f1"] + 0.0005)
    c1 = MOD.compare_baseline(near)
    assert c1["consistency"] == "within_tolerance" and c1["within_tolerance"] is True
    far = dict(exact_metrics, micro_f1=exact_metrics["micro_f1"] + 0.01)
    c2 = MOD.compare_baseline(far)
    assert c2["consistency"] == "mismatch_investigate" and c2["within_tolerance"] is False
    assert "tolerance_rule" in c2["baseline"]


def test_static_blocked_report_and_provenance(tmp_path):
    doc = MOD.static_doc()
    assert doc["task"] == "T-1883"
    assert doc["status"] == "blocked" and doc["measurement_status"] == "blocked"
    assert doc["expected_slim_sha256"] == MOD.EXPECTED_SLIM_SHA256
    assert doc["expected_eval_pairs_sha256"] == MOD.EXPECTED_EVAL_PAIRS_SHA256
    assert doc["baseline_t1819"]["micro_f1"] == 0.0018154311649016639
    assert doc["baseline_t1819"]["macro_f1"] == 0.0008
    assert doc["invariants"]["no_eval_or_threshold_modified"] is True
    assert doc["invariants"]["large_predictions_not_in_git"] is True
    assert doc["invariants"]["no_v100_or_high_cost_fallback"] is True
    md = MOD.render_markdown(doc)
    assert "blocked" in md and "0.0018154311649016639" in md
    out = MOD.main(["--write", "--out-json", str(tmp_path / "r.json"),
                    "--out-md", str(tmp_path / "r.md")])
    assert out == 0
    saved = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    for key in ("protocol", "baseline_t1819", "invariants", "measurement_status"):
        assert key in saved


def test_measurement_merge_creates_measured_report(tmp_path):
    measurement = {
        "schema_version": 1, "task": "T-1883", "status": "measured",
        "protocol": dict(MOD.PROTOCOL),
        "metrics": {"n": 500, "micro_precision": 0.0, "micro_recall": 0.0,
                    "micro_f1": 0.0, "macro_precision": 0.0, "macro_recall": 0.0,
                    "macro_f1": 0.0, "normalized_exact_match_n": 500,
                    "normalized_exact_match_hit": 0, "normalized_exact_match_rate": 0.0,
                    "pred_ops_total": 0, "gold_ops_total": 500, "matched_ops_total": 0},
        "baseline_comparison": MOD.compare_baseline({"micro_precision": 0.0, "micro_recall": 0.0,
                                                      "micro_f1": 0.0, "macro_f1": 0.0}),
        "by_family": {"L1-01": {"n": 100, "micro_f1": 0.0, "macro_f1": 0.0,
                                 "normalized_exact_match_rate": 0.0,
                                 "failure_category_counts": {"empty_code": 100}}},
        "failure_category_counts": {c: 0 for c in MOD.FAILURE_CATEGORIES},
        "top_failures": [{"sample_id": "x", "family": "L1-01", "failure_category": "empty_code",
                          "gold_ops_count": 1, "pred_ops_count": 0, "matched_ops": 0,
                          "f1": 0.0, "generated_excerpt": ""}],
        "details": {"path": r"G:\t\paircausal_audit\repair_error_predictions_2027-01d.jsonl",
                    "sha256": "0" * 64, "rows": 500},
    }
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(measurement, ensure_ascii=False), encoding="utf-8")
    rc = MOD.main(["--measurement", str(mp), "--write",
                   "--out-json", str(tmp_path / "r.json"), "--out-md", str(tmp_path / "r.md")])
    assert rc == 0
    doc = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert doc["status"] == "measured"
    assert doc["metrics"]["n"] == 500
    assert doc["details"]["rows"] == 500
    md = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "按族分解" in md and "Top 失败样本" in md
