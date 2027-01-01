#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1805 判据：PAIRCAUSAL 2027-01 产物（provenance、blocked 一致性、无虚假 PASS）。"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "reports" / "paircausal_summary_2027-01.json"
G2 = REPO / "reports" / "t1358_paircausal_g2_eval_2027-01.json"
LOG = REPO / "reports" / "t1358_paircausal_train_2027-01.log"
MD = REPO / "reports" / "PAIRCAUSAL真训_2027-01.md"
SH = REPO / "scripts" / "run_paircausal_c500.sh"
OLD_SUMMARY = REPO / "reports" / "paircausal_summary_2026-12.json"

INIT_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
MIX2_SHA = "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"
SLIM_SHA = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
PAIR_SHA = "ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2"
EVAL_SHA = "15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b"


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_summary_task_and_prereg_unchanged():
    s = _j(SUMMARY)
    assert s["task"] == "T-1805"
    assert s["name"] == "PAIRCAUSAL"
    pre = s["preregistration"]
    assert pre["init_sha256"] == INIT_SHA
    assert pre["data_sha256"] == MIX2_SHA
    assert pre["steps"] == 306
    assert pre["seed"] == 20261112
    assert pre["device"] == "cuda"
    assert pre["init_step"] == 4900
    assert pre["reset_best_val_best_step"] is True
    assert s["thresholds"]["safety_gate"]["L0_counts_toward_min"] == 51
    assert s["thresholds"]["safety_gate"]["L1_semantic_min"] == 15
    assert s["thresholds"]["pass"]["L1_semantic_min"] == 25
    assert s["thresholds"]["pass"]["L1_check_pass_min"] == 52
    assert s["thresholds"]["pass"]["edit_f1_improvement_pp_min"] == 5.0
    assert s["thresholds"]["pass"]["ece_worsen_max"] == 0.02
    assert s["thresholds"]["partial"]["L1_semantic_range"] == [20, 24]
    assert s["thresholds"]["fail"]["L1_semantic_lt"] == 20
    assert s["eval_unchanged"] and s["checker_unchanged"] and s["g2_thresholds_unchanged"]


def test_data_provenance_and_rebuilt_pairs():
    s = _j(SUMMARY)
    d = s["data"]
    assert d["mix2_sha256"] == MIX2_SHA and d["mix2_rows"] == 79311
    assert d["mix2_available"] is False
    assert d["pair_train_sha256"] == PAIR_SHA and d["pair_train_rows"] == 4500
    assert d["pair_eval_sha256"] == EVAL_SHA and d["pair_eval_rows"] == 500
    ps = d["pair_source"]
    assert ps["rebuilt"] is True and ps["train_sha_match"] is True and ps["eval_sha_match"] is True
    assert d["merged_rows_expected"] == 83811
    assert d["merged_rows_actual"] is None and d["merged_sha256"] is None
    assert d["merged_status"].startswith("not_created")
    ck = s["init_checkpoint"]
    assert ck["file_sha256"] == SLIM_SHA
    assert ck["source_sha256"] == INIT_SHA
    assert ck["step"] == 4900
    assert ck["slim"] is True
    assert ck["verified"] is True
    assert re.fullmatch(r"[0-9a-f]{64}", ck["file_sha256"])


def test_blocked_consistency_and_no_fake_pass():
    s = _j(SUMMARY)
    g = _j(G2)
    assert s["status"] == "blocked"
    assert s["verdict"] == "blocked"
    assert s["training_executed"] is False
    assert s["steps_completed"] == 0
    assert s["checkpoint"]["best_sha256"] is None and s["checkpoint"]["last_sha256"] is None
    assert s["checkpoint"]["best_exists"] is False and s["checkpoint"]["last_exists"] is False
    assert s["g2"]["status"] == "blocked"
    for k in ("L0_counts_toward", "L1_semantic_ok", "L1_check_pass", "g2_pass"):
        assert s["g2"][k] is None
    assert s["training"]["loss_last"] is None and s["training"]["best_step"] is None
    assert s["paired_eval"]["edit_f1_micro"] is None
    assert s["unlock_950m"] is False
    assert s["rollback"] == "keep_mix2_best"
    # 新一期 G2 JSON 不伪造 PASS
    assert g["task"] == "T-1805"
    assert g["status"] == "blocked"
    assert g["model_sha256"] is None
    assert g["counts"] == {"L0_counts_toward": None, "L1_semantic_ok": None,
                           "L1_check_pass": None, "L0_truncated": None, "L1_timeout": None}
    assert g["g2"]["L0_min"] == 51 and g["g2"]["L1_min"] == 15
    assert g["g2"]["L0_pass"] is None and g["g2"]["L1_pass"] is None and g["g2"]["pass"] is None
    assert g["verdict"] == "blocked"


def test_new_artifacts_do_not_overwrite_2026_12_blocked_record():
    old = _j(OLD_SUMMARY)
    assert old["task"] == "T-1774" and old["status"] == "blocked"
    assert (REPO / "reports" / "PAIRCAUSAL真训_2026-12.md").is_file()
    assert (REPO / "reports" / "t1358_paircausal_g2_eval_2026-12.json").is_file()


def test_log_and_markdown_honest():
    log = LOG.read_text(encoding="utf-8")
    assert "T-1805" in log
    assert "BLOCKED" in log
    assert "training_executed=false" in log
    assert "steps_completed=0" in log
    assert INIT_SHA in log and MIX2_SHA in log and SLIM_SHA in log
    assert "loss=" not in log
    md = MD.read_text(encoding="utf-8")
    for kw in ("T-1805", "PAIRCAUSAL", "blocked", "306", INIT_SHA, MIX2_SHA,
               SLIM_SHA, PAIR_SHA, EVAL_SHA, "83,811", "950M"):
        assert kw in md, kw
    assert "verdict=blocked" in md or "**blocked**" in md


def test_entry_script_flags_and_safety():
    sh = SH.read_text(encoding="utf-8")
    for kw in ("MIX2_SHA", "PAIR_SHA", "MIX2_ROWS=79311", "PAIR_ROWS=4500",
               "--steps 306", "--base-step", "--eval-every 25", "max_same_token_run=0",
               "constrain_structure=True", "PAIRCAUSAL_BLOCKED"):
        assert kw in sh, kw
    # 预注册超参不在脚本里被改写
    assert "steps 612" not in sh and "--steps 612" not in sh
