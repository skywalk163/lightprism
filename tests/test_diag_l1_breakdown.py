# -*- coding: utf-8 -*-
"""T-1768：三面板诊断脚本的合成夹具测试（纯标准库，不联网、不要 GPU）。"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "diag_l1_breakdown.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("diag_l1_breakdown", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


diag = _load_module()


# ---------------------------------------------------------------------------
# 面板 1a
# ---------------------------------------------------------------------------
def _panel1a_fixture():
    rows = []
    # EDIT：25 条，gold FR=2 / RW=15 / PATCH=8；pred 正确 FR=1 / RW=12 / PATCH=4 → 17/25
    for i in range(2):
        rows.append({"point": "EDIT", "gold": "FR", "pred": "FR" if i < 1 else "RW"})
    for i in range(15):
        rows.append({"point": "EDIT", "gold": "RW", "pred": "RW" if i < 12 else "PATCH"})
    for i in range(8):
        rows.append({"point": "EDIT", "gold": "PATCH", "pred": "PATCH" if i < 4 else "RW"})
    # SAFE：12 条（<20 → low_power）；gold L0=8 / L1=4，正确 6 / 2
    for i in range(8):
        rows.append({"point": "SAFE", "gold": "L0", "pred": "L0" if i < 6 else "L1"})
    for i in range(4):
        rows.append({"decision_point": "SAFE", "label": "L1", "prediction": "L1" if i < 2 else "L0"})
    return rows


def test_panel1a_known_metrics_and_low_power():
    res = diag.compute_panel1a(_panel1a_fixture())
    assert res["panel"] == "1a_decision_teacher_forced"
    assert res["n"] == 37 and res["n_points"] == 2
    assert res["correct"] == 25
    assert res["accuracy_micro"] == pytest.approx(25 / 37)
    assert res["accuracy_macro"] == pytest.approx((0.68 + 8 / 12) / 2)

    edit = res["per_point"]["EDIT"]
    assert edit["n"] == 25 and edit["correct"] == 17
    assert edit["accuracy"] == pytest.approx(0.68)
    assert edit["wilson95"]["low"] == pytest.approx(0.48409913734576715, abs=1e-12)
    assert edit["wilson95"]["high"] == pytest.approx(0.8279501248310887, abs=1e-12)
    assert edit["majority_option"] == "<D:EDIT=RW>"
    assert edit["majority_class_baseline"] == pytest.approx(0.6)
    assert edit["uniform_random_by_point"] == pytest.approx(1 / 3)
    assert edit["minority_class_recall_macro"] == pytest.approx(0.5)
    assert edit["minority_class_recall_micro"] == pytest.approx(0.5)
    assert edit["low_power"] is False
    assert edit["verdict"] in ("pass", "unknown", "fail_zero_signal")

    safe = res["per_point"]["SAFE"]
    assert safe["n"] == 12 and safe["low_power"] is True
    assert safe["verdict"] == "low_power"
    assert res["low_power"] is True
    assert res["low_power_points"] == ["SAFE"]

    assert res["majority_class_baseline_macro"] == pytest.approx((0.6 + 8 / 12) / 2)
    assert res["majority_class_baseline_micro"] == pytest.approx(23 / 37)
    assert res["global_majority_class"]["option"] == "<D:EDIT=RW>"
    assert res["global_majority_class"]["baseline"] == pytest.approx(15 / 37)
    assert res["uniform_random_by_point_macro"] == pytest.approx(1 / 3)
    assert res["minority_class_recall_macro"] == pytest.approx(0.5)
    assert res["minority_class_recall_micro"] == pytest.approx(7 / 14)
    # 低样本不能写 pass
    assert res["verdict"] == "low_power"


def test_panel1a_scores_argmax_and_tie_break():
    rows = [
        {"point": "EDIT", "gold": "RW", "scores": {"FR": 0.2, "RW": 0.5, "PATCH": 0.3}},
        # 并列取 TokenSpace 选项顺序第一个（EDIT 选项顺序 FR, RW, PATCH → FR）
        {"point": "EDIT", "gold": "FR", "scores": {"FR": 0.4, "RW": 0.4, "PATCH": 0.2}},
        {"point": "EDIT", "gold": "PATCH", "scores": [0.1, 0.2, 0.7]},
        # 缺预测按答错计
        {"point": "EDIT", "gold": "RW"},
    ]
    res = diag.compute_panel1a(rows)
    edit = res["per_point"]["EDIT"]
    assert edit["correct"] == 3
    assert edit["pred_counts"] == {"RW": 1, "FR": 1, "PATCH": 1}
    assert res["missing_prediction_count"] == 1


def test_panel1a_empty_and_invalid():
    res = diag.compute_panel1a([])
    assert res["n"] == 0 and res["accuracy_micro"] == 0.0
    assert res["verdict"] == "low_power"
    with pytest.raises(ValueError, match="point"):
        diag.compute_panel1a([{"point": "NOPE", "gold": "X", "pred": "X"}])
    with pytest.raises(ValueError, match="gold"):
        diag.compute_panel1a([{"point": "EDIT", "gold": "NEW_FILE", "pred": "FR"}])


# ---------------------------------------------------------------------------
# 面板 1b
# ---------------------------------------------------------------------------
def test_panel1b_known_values():
    rows = [
        {"id": "q1", "text": "<CODE>x</CODE>\n<D:EDIT=PATCH>\n<V:PASS>",
         "tokens": 100, "gold_decisions": ["<D:EDIT=PATCH>"]},
        # 非法决策 token（NEW_FILE 不在 TokenSpace）+ 0 合法
        {"id": "q2", "text": "<D:EDIT=NEW_FILE> hello", "total_tokens": 50,
         "gold_decisions": ["<D:EDIT=PATCH>"]},
    ]
    res = diag.compute_panel1b(rows)
    assert res["n"] == 2
    assert res["decision_token_count"] == 2
    assert res["legal_decision_token_count"] == 1
    assert res["tasks_with_decision_tokens"] == 2
    assert res["total_tokens"] == 150
    assert res["decision_density_pooled"] == pytest.approx(2 / 150)
    assert res["decision_density_mean_per_task"] == pytest.approx((1 / 100 + 1 / 50) / 2)
    assert res["legal_decision_rate"] == pytest.approx(0.5)
    assert res["exact_match_n"] == 2 and res["exact_match_hit"] == 1
    assert res["legal_decision_exact_match_rate"] == pytest.approx(0.5)
    assert res["illegal_decision_examples"] == ["<D:EDIT=NEW_FILE>"]
    assert "subword-token" in res["decision_density_policy"]


def test_panel1b_empty_and_contrast():
    res = diag.compute_panel1b([])
    assert res["n"] == 0
    assert res["decision_density_pooled"] is None
    assert res["legal_decision_rate"] is None
    assert res["legal_decision_exact_match_rate"] is None

    p1a = diag.compute_panel1a(_panel1a_fixture())
    p1b = diag.compute_panel1b([{"text": "<CODE>x</CODE>", "tokens": 30}])
    c = diag.build_contrast(p1a, p1b)
    assert c is not None
    assert c["free_generation_decision_tokens"] == 0
    assert c["teacher_forced_above_baseline"] is True
    assert c["label"] == "teacher_forced_knows_free_generation_silent"


# ---------------------------------------------------------------------------
# 面板 2
# ---------------------------------------------------------------------------
def test_panel2_calibration_known_values():
    rows = []
    for _ in range(5):
        rows.append({"gold": "PASS",
                     "probs": {"PASS": 0.9, "ERR=RUNTIME": 0.05, "ERR=CHECKER_FAIL": 0.05}})
    for _ in range(5):
        rows.append({"gold": "ERR=RUNTIME",
                     "probs": {"PASS": 0.3, "ERR=RUNTIME": 0.6, "ERR=CHECKER_FAIL": 0.1}})
    res = diag.compute_panel2(rows)
    assert res["n"] == 10 and res["n_with_probs"] == 10
    # 等频 10 箱、每箱 1 条：5 条 conf=0.6(acc=1, gap=0.4) + 5 条 conf=0.9(acc=1, gap=0.1)
    assert len(res["bins"]) == 10
    assert all(b["count"] == 1 for b in res["bins"])
    assert res["ece"] == pytest.approx(0.25)
    assert res["brier_multiclass"] == pytest.approx((0.015 + 0.26) / 2)
    assert res["failure_recall"] == pytest.approx(1.0)
    assert res["blind_pass_count"] == 0
    assert res["blind_pass_rate_over_failures"] == pytest.approx(0.0)
    assert res["pass_precision"] == pytest.approx(1.0)
    assert res["pass_recall"] == pytest.approx(1.0)
    assert res["label_counts"] == {"PASS": 5, "ERR=RUNTIME": 5, "ERR=CHECKER_FAIL": 0}
    assert res["err_reliability"] == "仅方向参考"  # ERR 合计 5 < 50


def test_panel2_equal_frequency_bin_sizes():
    rows = [{"gold": "PASS", "probs": {"PASS": 0.5 + i * 0.01,
                                        "ERR=RUNTIME": 0.25,
                                        "ERR=CHECKER_FAIL": 0.25}}
            for i in range(25)]
    res = diag.compute_panel2(rows)
    assert [b["count"] for b in res["bins"]] == [3, 3, 3, 3, 3, 2, 2, 2, 2, 2]
    assert sum(b["count"] for b in res["bins"]) == 25


def test_panel2_blind_pass_and_no_probs():
    rows = [
        {"gold": "PASS", "text": "<CODE>x</CODE>\n<V:PASS>"},
        {"gold": "ERR=RUNTIME", "text": "<CODE>x</CODE>\n<V:PASS>"},
        # decisions.jsonl 形状：只有真实观测，不是模型预测
        {"validation_code": "PASS", "final_ok": True, "validation_token_text": "<V:PASS>"},
    ]
    res = diag.compute_panel2(rows)
    assert res["n"] == 3 and res["n_with_probs"] == 0 and res["n_with_prediction"] == 2
    assert res["ece"] is None and res["brier_multiclass"] is None
    assert res["blind_pass_count"] == 1
    assert res["blind_pass_rate_over_failures"] == pytest.approx(1.0)
    assert res["blind_pass_rate_overall"] == pytest.approx(0.5)
    assert res["failure_recall"] == pytest.approx(0.0)
    assert res["pass_precision"] == pytest.approx(0.5)
    assert res["pass_recall"] == pytest.approx(1.0)
    assert res["err_total"] == 1 and res["err_reliability"] == "仅方向参考"


def test_panel2_empty_and_invalid():
    res = diag.compute_panel2([])
    assert res["n"] == 0 and res["ece"] is None
    assert res["failure_recall"] is None and res["pass_precision"] is None
    assert res["bins"] == []
    with pytest.raises(ValueError):
        diag.compute_panel2([{"gold": "PASS", "probs": {"PASS": 0.0, "ERR=RUNTIME": 0.0}}])
    with pytest.raises(ValueError):
        diag.compute_panel2([{"label": "ERR=SYNTAX"}])


# ---------------------------------------------------------------------------
# 面板 3
# ---------------------------------------------------------------------------
def test_panel3_edit_ops_and_f1():
    pre = "设 甲 为 1\n打印 甲\n"
    gold = "设 甲 为 2\n打印 甲\n"
    gen_ok = "设 甲 为 2\n打印 甲\n"
    gen_bad = "设 甲 为 1\n打印 甲 加 1\n"
    rows = [
        {"pre_code": pre, "gold_post_code": gold, "generated_post_code": gen_ok, "family": "famA"},
        {"pre_code": pre, "gold_post_code": gold, "generated_post_code": gen_bad, "family": "famA"},
    ]
    res = diag.compute_panel3(rows)
    assert res["panel"] == "3_repair_edit_f1"
    assert res["n"] == 2
    # sample1：replace ("1",)->("2",) 完全命中
    s1 = res["per_sample"][0]
    assert (s1["pred_ops_count"], s1["gold_ops_count"], s1["matched_ops"]) == (1, 1, 1)
    assert s1["precision"] == 1.0 and s1["recall"] == 1.0 and s1["f1"] == 1.0
    assert s1["normalized_exact_match"] is True
    # sample2：pred=insert ("加","1") 与 gold=replace 不匹配
    s2 = res["per_sample"][1]
    assert (s2["pred_ops_count"], s2["gold_ops_count"], s2["matched_ops"]) == (1, 1, 0)
    assert s2["precision"] == 0.0 and s2["f1"] == 0.0
    assert s2["normalized_exact_match"] is False

    assert res["matched_ops_total"] == 1
    assert res["micro_precision"] == pytest.approx(0.5)
    assert res["micro_recall"] == pytest.approx(0.5)
    assert res["micro_f1"] == pytest.approx(0.5)
    assert res["macro_precision"] == pytest.approx(0.5)
    assert res["macro_f1"] == pytest.approx(0.5)
    assert res["normalized_exact_match_rate"] == pytest.approx(0.5)
    fam = res["by_family"]["famA"]
    assert fam["n"] == 2 and fam["micro_f1"] == pytest.approx(0.5)


def test_panel3_no_op_whitespace_and_empty():
    code = "设 甲 为 1\n打印 甲\n"
    rows = [{"pre_code": code, "gold_post_code": code,
             "generated_post_code": "设 甲 为 1 \r\n\t打印   甲\r\n"}]
    res = diag.compute_panel3(rows)
    s = res["per_sample"][0]
    assert s["pred_ops_count"] == 0 and s["gold_ops_count"] == 0
    assert s["precision"] == 1.0 and s["recall"] == 1.0 and s["f1"] == 1.0
    assert s["normalized_exact_match"] is True
    assert res["normalized_exact_match_rate"] == 1.0

    empty = diag.compute_panel3([])
    assert empty["n"] == 0 and empty["micro_f1"] is None and empty["by_family"] == {}
    with pytest.raises(ValueError):
        diag.compute_panel3([{"pre_code": "x", "gold_post_code": "y"}])


def test_edit_ops_insert_delete_replace():
    pre = "a b c d"
    post = "a x c d e"
    ops = diag.extract_edit_ops(pre, post)
    # b→x 是 replace；末尾 +e 是 insert
    assert ("replace", ("b",), ("x",)) in ops
    assert ("insert", (), ("e",)) in ops
    ops2 = diag.extract_edit_ops("a b c", "a c")
    assert ops2 == [("delete", ("b",), ())]


# ---------------------------------------------------------------------------
# 端到端 / JSON schema / CLI
# ---------------------------------------------------------------------------
def test_run_diagnostics_schema_and_cli(tmp_path):
    dec_path = tmp_path / "decisions_pred.jsonl"
    dec_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in _panel1a_fixture()),
                        encoding="utf-8")
    gen_path = tmp_path / "gens.jsonl"
    gen_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
        {"id": "q1", "text": "<CODE>x</CODE>", "tokens": 100, "gold_decisions": ["<D:EDIT=PATCH>"]},
        {"id": "q2", "text": "x", "tokens": 50, "gold_decisions": ["<D:EDIT=PATCH>"]},
    ]), encoding="utf-8")
    val_path = tmp_path / "val.jsonl"
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
        {"gold": "PASS", "probs": {"PASS": 0.9, "ERR=RUNTIME": 0.05, "ERR=CHECKER_FAIL": 0.05}},
        {"gold": "ERR=RUNTIME", "probs": {"PASS": 0.3, "ERR=RUNTIME": 0.6, "ERR=CHECKER_FAIL": 0.1},
         "text": "<V:ERR=RUNTIME>"},
    ]), encoding="utf-8")
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text(json.dumps({
        "pre_code": "设 甲 为 1\n", "gold_post_code": "设 甲 为 2\n",
        "generated_post_code": "设 甲 为 2\n", "family": "L1-01",
    }, ensure_ascii=False) + "\n", encoding="utf-8")

    out_json = tmp_path / "out.json"
    out_md = tmp_path / "out.md"
    rc = diag.main(["--panel", "all", "--decisions", str(dec_path),
                    "--generations", str(gen_path), "--validation", str(val_path),
                    "--pairs", str(pairs_path),
                    "--out-json", str(out_json), "--out-md", str(out_md)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["task"] == "T-1768"
    assert set(data["panels"].keys()) == {
        "1a_decision_teacher_forced", "1b_decision_free_generation",
        "2_validation_calibration", "3_repair_edit_f1",
    }
    assert data["contrast"]["label"] == "teacher_forced_knows_free_generation_silent"
    p1a = data["panels"]["1a_decision_teacher_forced"]
    assert "low_power_points" in p1a and "low_power" in p1a["per_point"]["SAFE"]
    assert data["panels"]["1b_decision_free_generation"]["decision_token_count"] == 0
    assert data["panels"]["3_repair_edit_f1"]["micro_f1"] == 1.0
    md = out_md.read_text(encoding="utf-8")
    assert "面板 1a" in md and "面板 3" in md and "low_power" in md

    # 空输入分支：全部面板可跑、不抛异常
    empty = diag.run_diagnostics(panels="all")
    assert empty["panels"]["1a_decision_teacher_forced"]["n"] == 0
    assert empty["panels"]["1b_decision_free_generation"]["n"] == 0
    assert empty["panels"]["2_validation_calibration"]["n"] == 0
    assert empty["panels"]["3_repair_edit_f1"]["n"] == 0
    assert empty["contrast"]["label"] == "both_weak"


def test_freeze_probe_matches_frozen_constants():
    fr = diag.freeze_probe()
    assert fr["n"] == 30
    assert fr["ids"] == list(diag.PROBE_IDS)
    assert fr["source_file_sha256"] == diag.PROBE_SOURCE_SHA256
    assert fr["set_sha256"] == diag.PROBE_SET_SHA256
    assert fr["decode_config_sha256"] == diag.PROBE_CONFIG_SHA256
    assert len(fr["per_question_sha256"]) == 30
    assert all(len(q["sha256"]) == 64 for q in fr["per_question_sha256"])


def test_eval_json_rows_feed_1b_and_2():
    payload = {
        "L1_rows": [
            {"id": "L1-01-01", "text": "<CODE>x</CODE>\n<V:PASS>", "tokens": 40,
             "semantic_ok": False, "check_pass": True, "level": "L1"},
            {"id": "L1-01-02", "text": "<CODE>x</CODE>\n<D:NEXT=TEST>\n<V:PASS>", "tokens": 60,
             "semantic_ok": True, "check_pass": True, "level": "L1"},
        ],
        "L3_rows": [{"id": "L3-01", "text": "", "tokens": 10, "semantic_ok": True,
                     "check_pass": True, "level": "L3"}],
    }
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "eval.json"
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        res = diag.run_diagnostics(panels="all", eval_json=str(p), level="L1", limit=30)
    p1b = res["panels"]["1b_decision_free_generation"]
    assert p1b["n"] == 2 and p1b["decision_token_count"] == 1
    assert p1b["decision_density_pooled"] == pytest.approx(1 / 100)
    p2 = res["panels"]["2_validation_calibration"]
    assert p2["n"] == 2
    assert p2["label_counts"]["PASS"] == 1
    assert p2["label_counts"]["ERR=CHECKER_FAIL"] == 1
    # 两条都生成 <V:PASS>：其中真实失败的那条算盲 PASS
    assert p2["blind_pass_count"] == 1
