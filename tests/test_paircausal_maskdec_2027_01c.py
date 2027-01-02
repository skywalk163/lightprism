#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1839 判据：PAIRCAUSAL_MASKDEC 2027-01c 真训/评测产物（provenance、mask、判定一致）。"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "reports" / "paircausal_maskdec_summary_2027-01c.json"
G2 = REPO / "reports" / "t1358_paircausal_maskdec_g2_eval_2027-01c.json"
LOG = REPO / "reports" / "t1358_paircausal_maskdec_train_2027-01c.log"
MD = REPO / "reports" / "PAIRCAUSAL_MASKDEC真训_2027-01c.md"
RUNNER = REPO / "scripts" / "run_paircausal_maskdec_c500.sh"
OLD_01B = REPO / "reports" / "paircausal_summary_2027-01b.json"

INIT_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
MIX2_SHA = "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"
SLIM_SHA = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
PAIR_SHA = "ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2"
EVAL_SHA = "15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b"
MERGED_SHA = "ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839"
DEC_SHA = "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668"


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_task_prereg_and_maskdec_variable():
    s = _j(SUMMARY)
    assert s["task"] == "T-1839" and s["name"] == "PAIRCAUSAL_MASKDEC"
    assert s["status"] == "completed" and s["training_executed"] is True
    assert s["steps_requested"] == 306 and s["base_step"] == 4900
    assert s["total_steps_target"] == 5206 and s["steps_completed"] == 306
    pre = s["preregistration"]
    assert pre["variable"] == "PAIRCAUSAL_MASKDEC"
    assert pre["init_sha256"] == INIT_SHA and pre["init_file_sha256"] == SLIM_SHA
    assert pre["data_sha256"] == MIX2_SHA and pre["seed"] == 20261112
    m = pre["maskdec"]
    assert m["env"] == "PAIRCAUSAL_MASKDEC=1"
    assert m["masked_kinds"] == ["decision", "validation"]
    assert m["applied"] is True and m["expected_ok"] is True
    assert m["actual_runtime"]["pair_rows_seen"] == 4500
    assert m["actual_runtime"]["masked_decision_tokens"] == 18000
    assert m["actual_runtime"]["masked_validation_tokens"] == 9000
    assert m["actual_runtime"]["masked_total"] == 27000
    th = s["thresholds"]
    assert th["safety_gate"]["L0_counts_toward_min"] == 51 and th["safety_gate"]["L1_semantic_min"] == 15
    assert th["pass"] == {"L1_semantic_min": 25, "L1_check_pass_min": 52,
                          "edit_f1_improvement_pp_min": 5.0, "ece_worsen_max": 0.02}
    assert th["partial"]["L1_semantic_range"] == [20, 24]
    assert th["fail"]["L1_semantic_lt"] == 20
    assert s["eval_unchanged"] and s["checker_unchanged"] and s["g2_thresholds_unchanged"]


def test_data_init_provenance():
    s = _j(SUMMARY)
    d = s["data"]
    assert d["merged_rows_actual"] == 83811 and d["merged_sha256"] == MERGED_SHA
    assert d["mix2_sha256"] == MIX2_SHA and d["mix2_rows"] == 79311 and d["mix2_available"] is True
    assert d["pair_train_sha256"] == PAIR_SHA and d["pair_train_rows"] == 4500
    assert d["pair_eval_sha256"] == EVAL_SHA and d["pair_eval_rows"] == 500
    assert d["decisions_sha256"] == DEC_SHA and d["decisions_rows"] == 241
    ck = s["init_checkpoint"]
    assert ck["file_sha256"] == SLIM_SHA and ck["source_sha256"] == INIT_SHA
    assert ck["step"] == 4900 and ck["slim"] is True and ck["verified"] is True


def test_training_checkpoint_and_platform_real():
    s = _j(SUMMARY)
    tr = s["training"]
    assert tr["history_steps"] == 306 and tr["trainer_elapsed_s"] > 600
    assert tr["loss_min"] <= tr["loss_last"] <= 1.0 and tr["loss_mean"] > 0
    ck = s["checkpoint"]
    assert ck["best_exists"] is True and ck["last_exists"] is True
    assert re.fullmatch(r"[0-9a-f]{64}", ck["best_sha256"])
    assert re.fullmatch(r"[0-9a-f]{64}", ck["last_sha256"])
    assert ck["best_sha256"] != ck["last_sha256"]
    assert 4900 < ck["best_step"] <= 5206 and ck["best_val_loss"] > 0
    pl = s["platform"]
    assert isinstance(pl["task_id"], int) and pl["deleted"] is True
    assert pl["phase_after_stop"] == "STOPPED" and pl["delete_outcome"] == "DELETED"
    assert pl["points_consumed"] is not None and float(pl["points_consumed"]) > 0


def test_g2_and_panels_measured_consistent():
    s = _j(SUMMARY)
    g = _j(G2)
    assert g["name"] == "PAIRCAUSAL_MASKDEC"
    assert g["model"]["sha256"] == s["checkpoint"]["best_sha256"]
    L0, L1 = g["summary"]["L0"], g["summary"]["L1"]
    assert L0["n"] == 60 and L1["n"] == 60 and len(g["L0_rows"]) == 60 and len(g["L1_rows"]) == 60
    sg = s["g2"]
    assert sg["L0_counts_toward"] == L0["counts_toward"]
    assert sg["L1_semantic_ok"] == L1["semantic_ok"]
    assert sg["L1_check_pass"] == L1["check_pass"]
    assert sg["eval_json"] == "reports/t1358_paircausal_maskdec_g2_eval_2027-01c.json"
    p = s["panels"]
    for k in ("1a", "1b", "2", "3"):
        assert p[k]["status"] == "measured"
    assert p["1a"]["n"] == 2492 and 0.0 <= p["1a"]["accuracy_micro"] <= 1.0
    assert p["1b"]["n"] == 30 and p["1b"]["decision_density_pooled"] >= 0.0
    assert p["2"]["n_with_probs"] == 30 and 0.0 <= p["2"]["ece"] <= 2.0
    assert p["3"]["n"] == 60 and 0.0 <= p["3"]["micro_f1"] <= 1.0


def test_heldout_500_and_verdict_consistent_with_prereg():
    s = _j(SUMMARY)
    pe = s["paired_eval"]
    assert pe["n"] == 500
    for k in ("paircausal_edit_f1_micro", "paircausal_edit_f1_macro",
              "mix2_baseline_edit_f1_micro", "mix2_baseline_edit_f1_macro"):
        assert isinstance(pe[k], float) and 0.0 <= pe[k] <= 1.0
    assert pe["paircausal_checkpoint_sha256"] == s["checkpoint"]["best_sha256"]
    assert pe["mix2_checkpoint_sha256"] == SLIM_SHA
    old = _j(OLD_01B)["paired_eval"]
    assert pe["mix2_baseline_edit_f1_micro"] == old["mix2_baseline_edit_f1_micro"]
    assert pe["mix2_baseline_edit_f1_macro"] == old["mix2_baseline_edit_f1_macro"]
    expect_delta = round((pe["paircausal_edit_f1_micro"] - pe["mix2_baseline_edit_f1_micro"]) * 100, 4)
    assert pe["edit_f1_micro_delta_pp"] == expect_delta
    assert pe["paircausal_by_family"]
    # 预注册判定复算，必须与 summary 一致
    g2 = s["g2"]
    safety = g2["L0_counts_toward"] >= 51 and g2["L1_semantic_ok"] >= 15
    ece_worsen = round(s["panels"]["2"]["ece"] - 0.6, 6)
    pass_ok = (safety and g2["L1_semantic_ok"] >= 25 and g2["L1_check_pass"] >= 52
               and expect_delta >= 5.0 and ece_worsen <= 0.02)
    expect_verdict = "fail" if (not safety or g2["L1_semantic_ok"] < 20) else ("pass" if pass_ok else "partial")
    assert s["verdict"] == expect_verdict
    assert s["verdict_rule"]["selected"] == expect_verdict
    assert s["verdict_rule"]["safety_gate_pass"] is safety
    assert s["verdict_rule"]["ece_worsen_vs_mix2"] == ece_worsen
    assert s["unlock_950m"] is False
    if expect_verdict == "fail":
        assert s["rollback"] == "rollback_mix2_best"
    assert "verdict=fail" not in json.dumps(s) or expect_verdict == "fail"


def test_new_artifacts_do_not_overwrite_2027_01_or_01b():
    old = _j(OLD_01B)
    assert old["task"] == "T-1819" and old["verdict"] == "fail"
    assert (REPO / "reports" / "PAIRCAUSAL真训_2027-01b.md").is_file()
    assert (REPO / "reports" / "paircausal_summary_2027-01.json").is_file()


def test_log_markdown_runner_honest():
    s = _j(SUMMARY)
    log = LOG.read_text(encoding="utf-8")
    tid = str(s["platform"]["task_id"])
    for kw in ("T-1839", tid, MERGED_SHA, SLIM_SHA, INIT_SHA, "pair_rows_seen", "27000",
               "masked_decision_tokens", "18000", "masked_validation_tokens", "9000",
               f"verdict={s['verdict']}", "best_val_loss", "steps_requested=306"):
        assert kw in log, kw
    assert "BLOCKED" not in log
    md = MD.read_text(encoding="utf-8")
    for kw in ("T-1839", "PAIRCAUSAL_MASKDEC", f"verdict={s['verdict']}", "27,000",
               MERGED_SHA, SLIM_SHA, INIT_SHA, PAIR_SHA, EVAL_SHA,
               s["checkpoint"]["best_sha256"], "60/60"):
        assert kw in md, kw
    assert "按预注册" in md and "950M" in md
    for kw in ("27,000", "mask", "83,811", "决定", "check_pass", "950M"):
        assert kw in md, kw
    assert f"最终判定：`{s['verdict']}`" in md
    sh = RUNNER.read_text(encoding="utf-8")
    for kw in ("export PAIRCAUSAL_MASKDEC=1", "--name PAIRCAUSAL_MASKDEC",
               "--steps 306", "--additional-steps", "PAIRCAUSAL_MASKDEC_BLOCKED",
               "heldout_500_2027-01c.json", "reused_from"):
        assert kw in sh, kw
