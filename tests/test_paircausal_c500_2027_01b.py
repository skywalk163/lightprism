#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1819 判据：PAIRCAUSAL 2027-01b 真训/评测产物（provenance、真实性、预注册判定一致）。"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "reports" / "paircausal_summary_2027-01b.json"
G2 = REPO / "reports" / "t1358_paircausal_g2_eval_2027-01b.json"
LOG = REPO / "reports" / "t1358_paircausal_train_2027-01b.log"
MD = REPO / "reports" / "PAIRCAUSAL真训_2027-01b.md"
SH = REPO / "scripts" / "run_paircausal_c500.sh"
MIXED = REPO / "scripts" / "mixed_train.py"
OLD_SUMMARY = REPO / "reports" / "paircausal_summary_2027-01.json"

INIT_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
MIX2_SHA = "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"
SLIM_SHA = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
PAIR_SHA = "ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2"
EVAL_SHA = "15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b"
MERGED_SHA = "ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839"
DEC_SHA = "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668"
BEST_SHA = "ed9cbdf067c2e75b82fa4d77775f4f1c2c3dacd79cd5cf0a37513195bf905535"
LAST_SHA = "d7a9b7e1dd7cb54edeced22e6dae4750ade2422a0da6c88d4300a6980e4e7c18"


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_task_and_preregistration_unchanged():
    s = _j(SUMMARY)
    assert s["task"] == "T-1819"
    assert s["name"] == "PAIRCAUSAL"
    assert s["status"] == "completed"
    assert s["training_executed"] is True
    assert s["steps_requested"] == 306 and s["base_step"] == 4900
    assert s["total_steps_target"] == 5206 and s["steps_completed"] == 306
    pre = s["preregistration"]
    assert pre["init_sha256"] == INIT_SHA and pre["init_file_sha256"] == SLIM_SHA
    assert pre["data_sha256"] == MIX2_SHA and pre["steps"] == 306
    assert pre["seed"] == 20261112 and pre["device"] == "cuda"
    assert pre["init_step"] == 4900 and pre["reset_best_val_best_step"] is True
    th = s["thresholds"]
    assert th["safety_gate"]["L0_counts_toward_min"] == 51
    assert th["safety_gate"]["L1_semantic_min"] == 15
    assert th["pass"] == {"L1_semantic_min": 25, "L1_check_pass_min": 52,
                          "edit_f1_improvement_pp_min": 5.0, "ece_worsen_max": 0.02}
    assert th["partial"]["L1_semantic_range"] == [20, 24]
    assert th["fail"]["L1_semantic_lt"] == 20
    assert s["eval_unchanged"] and s["checker_unchanged"] and s["g2_thresholds_unchanged"]


def test_data_and_init_provenance():
    s = _j(SUMMARY)
    d = s["data"]
    assert d["mix2_available"] is True and d["mix2_sha256"] == MIX2_SHA and d["mix2_rows"] == 79311
    assert d["pair_train_sha256"] == PAIR_SHA and d["pair_train_rows"] == 4500
    assert d["pair_eval_sha256"] == EVAL_SHA and d["pair_eval_rows"] == 500
    assert d["decisions_sha256"] == DEC_SHA and d["decisions_rows"] == 241
    assert d["merged_rows_expected"] == 83811 and d["merged_rows_actual"] == 83811
    assert d["merged_sha256"] == MERGED_SHA and d["merged_status"] == "frozen_verified"
    ck = s["init_checkpoint"]
    assert ck["file_sha256"] == SLIM_SHA and ck["source_sha256"] == INIT_SHA
    assert ck["step"] == 4900 and ck["slim"] is True and ck["verified"] is True


def test_training_and_checkpoint_real():
    s = _j(SUMMARY)
    tr = s["training"]
    assert tr["history_steps"] == 306
    assert tr["loss_first"] is not None and tr["loss_last"] is not None
    assert tr["loss_min"] <= tr["loss_last"] <= 1.0
    assert tr["loss_mean"] > 0 and tr["trainer_elapsed_s"] > 600
    ck = s["checkpoint"]
    assert ck["best_exists"] is True and ck["last_exists"] is True
    assert ck["best_sha256"] == BEST_SHA and ck["last_sha256"] == LAST_SHA
    assert re.fullmatch(r"[0-9a-f]{64}", ck["best_sha256"])
    assert re.fullmatch(r"[0-9a-f]{64}", ck["last_sha256"])
    assert ck["best_sha256"] != ck["last_sha256"]
    assert ck["best_step"] == 5150 and ck["best_val_loss"] == 0.17637
    assert 4800 < tr["best_step"] <= 5206


def test_g2_real_measured_and_consistent_with_eval_json():
    s = _j(SUMMARY)
    g = _j(G2)
    assert g["task"] == "T-1819" and g["name"] == "PAIRCAUSAL"
    assert g["model"]["sha256"] == BEST_SHA
    L0 = g["summary"]["L0"]; L1 = g["summary"]["L1"]
    assert L0["n"] == 60 and L1["n"] == 60
    assert L0["counts_toward"] == 60 and L1["semantic_ok"] == 17 and L1["check_pass"] == 53
    assert g["g2"]["pass"] is True and g["g2"]["L0_pass"] is True and g["g2"]["L1_pass"] is True
    assert len(g["L0_rows"]) == 60 and len(g["L1_rows"]) == 60
    sg = s["g2"]
    assert sg["L0_counts_toward"] == 60 and sg["L1_semantic_ok"] == 17 and sg["L1_check_pass"] == 53
    assert sg["g2_safety_pass"] is True and sg["eval_json"] == "reports/t1358_paircausal_g2_eval_2027-01b.json"


def test_three_panels_measured_and_fail_attribution_honest():
    s = _j(SUMMARY)
    p = s["panels"]
    for k in ("1a", "1b", "2", "3"):
        assert p[k]["status"] == "measured"
    assert p["1a"]["n"] == 2492 and p["1a"]["verdict"] == "fail_zero_signal"
    assert 0.6 < p["1a"]["accuracy_micro"] < 0.80
    assert p["1a"]["accuracy_micro"] < p["1a"]["majority_baseline_micro"]
    assert p["1b"]["decision_token_count"] == 0 and p["1b"]["decision_density_pooled"] == 0.0
    assert p["2"]["n_with_probs"] == 30 and p["2"]["ece"] > 0.6
    assert p["2"]["failure_recall"] == 0.0 and p["2"]["blind_pass_count"] == p["2"]["failure_total"]
    assert p["3"]["n"] == 60 and 0.0 < p["3"]["micro_f1"] < 0.30
    assert p["3"]["normalized_exact_match_rate"] == 0.0


def test_heldout_500_and_pre_registered_verdict_fail():
    s = _j(SUMMARY)
    pe = s["paired_eval"]
    assert pe["n"] == 500
    for key in ("paircausal_edit_f1_micro", "paircausal_edit_f1_macro",
                "mix2_baseline_edit_f1_micro", "mix2_baseline_edit_f1_macro"):
        assert isinstance(pe[key], float) and 0.0 <= pe[key] <= 1.0
    assert pe["paircausal_checkpoint_sha256"] == BEST_SHA
    assert pe["mix2_checkpoint_sha256"] == SLIM_SHA
    expect_delta = round((pe["paircausal_edit_f1_micro"] - pe["mix2_baseline_edit_f1_micro"]) * 100, 4)
    assert pe["edit_f1_micro_delta_pp"] == expect_delta
    assert pe["paircausal_by_family"] and pe["mix2_by_family"]
    # 预注册判定：安全门过但 L1 semantic 17<20 → fail（不得写成 pass/partial）
    assert s["verdict"] == "fail"
    assert s["verdict_rule"]["safety_gate_pass"] is True
    assert s["verdict_rule"]["pass_conditions"]["L1_semantic_ge_25"] is False
    assert s["verdict_rule"]["pass_conditions"]["ece_worsen_le_0_02"] is False
    assert any("L1 semantic" in t for t in s["verdict_rule"]["fail_triggers"])
    assert s["rollback"] == "rollback_mix2_best"
    assert s["unlock_950m"] is False
    assert s["g2"]["verdict_overall"] == "fail"
    cmp = s["comparison_mix2_baseline"]
    assert cmp["L1_semantic_ok"] == 22 and cmp["L1_check_pass"] == 59


def test_new_artifacts_preserve_2027_01_blocked_record():
    old = _j(OLD_SUMMARY)
    assert old["task"] == "T-1805" and old["status"] == "blocked"
    assert (REPO / "reports" / "PAIRCAUSAL真训_2027-01.md").is_file()
    assert (REPO / "reports" / "t1358_paircausal_g2_eval_2027-01.json").is_file()


def test_log_and_markdown_real_and_honest():
    log = LOG.read_text(encoding="utf-8")
    for kw in ("T-1819", "986609", MERGED_SHA, SLIM_SHA, INIT_SHA, BEST_SHA, "verdict=fail",
               '"step": 5200', "best_val_loss", "steps_requested=306"):
        assert kw in log, kw
    assert "BLOCKED" not in log
    md = MD.read_text(encoding="utf-8")
    for kw in ("T-1819", "PAIRCAUSAL", "verdict=fail", "回滚 MIX2", "950M",
               MERGED_SHA, SLIM_SHA, INIT_SHA, PAIR_SHA, EVAL_SHA, BEST_SHA,
               "83,811", "60/60", "17/60", "53/60", "0.7195", "0.7328"):
        assert kw in md, kw
    assert "最终判定：`fail`" in md


def test_runner_and_mixed_train_keep_prereg_and_runtime_shims():
    sh = SH.read_text(encoding="utf-8")
    for kw in ("MIX2_SHA", "PAIR_SHA", "MIX2_ROWS=79311", "PAIR_ROWS=4500",
               "--steps 306", "--additional-steps", "--base-step", "--eval-every 25",
               "max_same_token_run=0", "constrain_structure=True", "PAIRCAUSAL_BLOCKED",
               "train_data", "t1358_paircausal_g2_eval_2027-01b.json"):
        assert kw in sh, kw
    assert "steps 612" not in sh and "--steps 612" not in sh
    mt = MIXED.read_text(encoding="utf-8")
    for kw in ("--additional-steps", "TRAIN_STEPS", "render_translation_samples",
               "sequence_marked", "non_pair[:-32] + pairs + non_pair[-32:]",
               "_ac_compat", "block_selector"):
        assert kw in mt, kw
