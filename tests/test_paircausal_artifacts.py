#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1774 判据：PAIRCAUSAL 产物字段、判定一致性与反证。"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "reports" / "paircausal_summary_2026-12.json"
G2 = REPO / "reports" / "t1358_paircausal_g2_eval_2026-12.json"
LOG = REPO / "reports" / "t1358_paircausal_train.log"
MD = REPO / "reports" / "PAIRCAUSAL真训_2026-12.md"

INIT_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
MIX2_SHA = "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_summary_required_fields_and_prereg():
    s = _j(SUMMARY)
    assert s["task"] == "T-1774"
    assert s["name"] == "PAIRCAUSAL"
    pre = s["preregistration"]
    assert pre["init_sha256"] == INIT_SHA
    assert pre["data_sha256"] == MIX2_SHA
    assert pre["steps"] == 306
    for k in ("seq_len", "batch_size", "grad_accum", "lr", "seed", "warmup",
              "no_loss_mask", "literal_loss_weight", "copy_loss_weight",
              "structure_weight", "prompt_style", "device", "amp",
              "activation_checkpointing", "eval_every", "keep_best", "keep_last"):
        assert k in pre, k
    assert pre["seed"] == 20261112
    assert pre["device"] == "cuda"
    assert s["data"]["mix2_sha256"] == MIX2_SHA
    assert s["data"]["mix2_rows"] == 79311
    assert re.fullmatch(r"[0-9a-f]{64}", s["data"]["pair_train_sha256"])
    assert s["data"]["pair_train_rows"] == 4500
    assert s["status"] in ("blocked", "measured")
    assert s["verdict"] in ("blocked", "pass", "partial", "fail")
    assert s["training_executed"] is False or s["status"] == "measured"


def test_blocked_consistency_and_no_fake_pass():
    s = _j(SUMMARY)
    g = _j(G2)
    assert s["status"] == "blocked"
    assert s["training_executed"] is False
    assert s["verdict"] == "blocked"
    assert s["verdict"] != "pass"
    assert s["steps_completed"] == 0
    # 未训练不能声称有 best/last checkpoint 或 G2 数字
    assert s["checkpoint"]["best_sha256"] is None
    assert s["checkpoint"]["last_sha256"] is None
    assert s["checkpoint"]["best_exists"] is False
    assert s["g2"]["status"] == "blocked"
    assert s["g2"]["L0_counts_toward"] is None
    assert s["g2"]["L1_semantic_ok"] is None
    assert s["g2"]["L1_check_pass"] is None
    assert s["g2"]["g2_pass"] is None
    # eval JSON 同样不得伪造 PASS
    assert g["task"] == "T-1774"
    assert g["status"] == "blocked"
    assert g["model_sha256"] is None
    assert g["counts"] == {"L0_counts_toward": None, "L1_semantic_ok": None,
                           "L1_check_pass": None, "L0_truncated": None, "L1_timeout": None}
    assert g["g2"]["L0_min"] == 51 and g["g2"]["L1_min"] == 15
    assert g["g2"]["L0_pass"] is None and g["g2"]["L1_pass"] is None and g["g2"]["pass"] is None
    assert g["verdict"] == "blocked"
    # 不自动解锁 950M
    assert s["unlock_950m"] is False
    assert s["rollback"] == "keep_mix2_best"


def test_train_log_honest_and_markdown_fields():
    log = LOG.read_text(encoding="utf-8")
    assert "BLOCKED" in log
    assert INIT_SHA in log
    assert "training_executed=false" in log
    assert "loss=" not in log  # 不伪造训练 loss 行
    md = MD.read_text(encoding="utf-8")
    for kw in ("T-1774", "PAIRCAUSAL", "blocked", "306", INIT_SHA, MIX2_SHA,
               "f0acb520", "pass", "partial", "fail", "950M"):
        assert kw in md, kw
    assert "verdict=blocked" in md or "**blocked**" in md


def test_prereg_thresholds_present_in_summary():
    s = _j(SUMMARY)
    th = s["thresholds"]
    assert th["safety_gate"]["L0_counts_toward_min"] == 51
    assert th["safety_gate"]["L1_semantic_min"] == 15
    assert th["pass"]["L1_semantic_min"] == 25
    assert th["pass"]["L1_check_pass_min"] == 52
    assert th["pass"]["edit_f1_improvement_pp_min"] == 5.0
    assert th["pass"]["ece_worsen_max"] == 0.02
    assert th["partial"]["L1_semantic_range"] == [20, 24]
    assert th["fail"]["L1_semantic_lt"] == 20


def test_eval_files_untouched_guard():
    # 不改 eval 题面/checker/G2 阈值：校验 L1.json 仍为 60 题且 G2 门槛常量未变
    l1 = json.loads((REPO / "data" / "eval" / "ladder" / "L1.json").read_text(encoding="utf-8"))
    items = l1["items"] if isinstance(l1, dict) else l1
    assert len(items) == 60
    s = _j(SUMMARY)
    assert s["eval_unchanged"] is True
    assert s["checker_unchanged"] is True
    assert s["g2_thresholds_unchanged"] is True
