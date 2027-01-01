#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1837 判据：PAIRCAUSAL 2027-01b 失败归因 JSON/MD 与 T-1819 产物一致性，预注册写死唯一变量与阈值。"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ATTR = REPO / "reports" / "pairfix_attribution_2027-01.json"
MD = REPO / "reports" / "PAIRCAUSAL失败归因_2027-01.md"
PREREG = REPO / "reports" / "下一单变量训练预注册_PAIRCAUSAL_MASKDEC_2027-01.md"
SUMMARY = REPO / "reports" / "paircausal_summary_2027-01b.json"
G2 = REPO / "reports" / "t1358_paircausal_g2_eval_2027-01b.json"
TRAIN_LOG = REPO / "reports" / "t1358_paircausal_train_2027-01b.log"
DIAG = REPO / "reports" / "diag_l1_breakdown_2027-01.json"
SFT = REPO / "data" / "sft" / "train_sequences.jsonl"

MIX2_SHA = "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"
PAIR_SHA = "ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2"
EVAL_SHA = "15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b"
MERGED_SHA = "ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839"
DEC_SHA = "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668"
INIT_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
SLIM_SHA = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"

POINTS = ["EDIT", "RETRY", "SAFE", "FIX", "NEXT", "CTX", "PLAN"]


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_attribution_json_header_and_no_training_claims():
    a = _j(ATTR)
    assert a["task"] == "T-1837" and a["series"] == "lightprism-pairfix"
    assert a["status"] == "attribution_completed"
    assert a["training_executed"] is False
    assert "verdict" not in a
    sub = a["subject"]
    assert sub["task"] == "T-1819" and sub["name"] == "PAIRCAUSAL" and sub["tag"] == "2027-01b"
    assert sub["verdict"] == "fail"
    assert sub["rollback"] == "rollback_mix2_best" and sub["unlock_950m"] is False
    assert sub["g2"] == {"L0_counts_toward": 60, "L0_total": 60, "L1_semantic_ok": 17,
                         "L1_total": 60, "L1_check_pass": 53,
                         "safety_gate_pass": True, "verdict_overall": "fail"}
    pre = a["preregistration"]
    assert pre["variable"] == "PAIRCAUSAL_MASKDEC"
    assert pre["status"] == "preregistered_not_run" and pre["training_executed"] is False
    assert pre["rollback_on_fail"] == "rollback_mix2_best" and pre["unlock_950m"] is False
    assert pre["report"] == "reports/下一单变量训练预注册_PAIRCAUSAL_MASKDEC_2027-01.md"
    assert a["attribution"]["next_single_variable"] == "PAIRCAUSAL_MASKDEC"


def test_token_bias_numbers_match_t1819_summary_log_and_sft():
    a = _j(ATTR)
    s = _j(SUMMARY)
    tb = a["token_bias"]
    pair = tb["pair_rows"]
    assert pair["rows"] == 4500 and pair["sha256"] == PAIR_SHA
    assert pair["bytes"] == 14594848
    assert pair["decision_tokens"] == 18000 and pair["validation_tokens"] == 9000
    assert pair["marked_total"] == 27000
    assert pair["decision_breakdown"] == {"<D:EDIT=PATCH>": 9000, "<D:RETRY=YES>": 4500, "<D:NEXT=EDIT>": 4500}
    assert pair["validation_breakdown"] == {"<V:ERR=CHECKER_FAIL>": 3600, "<V:ERR=RUNTIME>": 900, "<V:PASS>": 4500}
    assert sum(pair["decision_breakdown"].values()) == pair["decision_tokens"]
    assert sum(pair["validation_breakdown"].values()) == pair["validation_tokens"]

    mix2 = tb["mix2_rows"]
    assert mix2["rows"] == 79311 and mix2["sha256"] == MIX2_SHA
    assert mix2["decision_tokens"] == 0 and mix2["validation_tokens"] == 79311
    assert mix2["validation_breakdown"] == {"<V:PASS>": 79311}

    sft = tb["sft_rows"]
    assert sft["rows"] == 363 and sft["decision_tokens"] == 0 and sft["validation_tokens"] == 363
    assert sft["validation_breakdown"] == {"<V:PASS>": 363}

    merged = tb["merged_training_view"]
    assert merged["rows"] == 83811 and merged["sha256"] == MERGED_SHA
    assert merged["decision_tokens"] == 18000 and merged["validation_tokens"] == 88674
    assert merged["sample_counts"] == {"sft": 363, "light_only": 79311, "pair": 4500}
    assert pair["decision_tokens"] + mix2["decision_tokens"] + sft["decision_tokens"] == merged["decision_tokens"]
    assert pair["validation_tokens"] + mix2["validation_tokens"] + sft["validation_tokens"] == merged["validation_tokens"]

    # 与 T-1819 summary / 训练日志 / 仓库 SFT 文件交叉核对
    d = s["data"]
    assert d["mix2_sha256"] == MIX2_SHA and d["mix2_rows"] == 79311
    assert d["pair_train_sha256"] == PAIR_SHA and d["pair_train_rows"] == 4500
    assert d["pair_eval_sha256"] == EVAL_SHA and d["pair_eval_rows"] == 500
    assert d["merged_sha256"] == MERGED_SHA and d["merged_rows_actual"] == 83811
    assert d["decisions_sha256"] == DEC_SHA and d["decisions_rows"] == 241
    log = TRAIN_LOG.read_text(encoding="utf-8")
    for kw in ('"raw_decision_tokens": 18000', '"raw_validation_tokens": 88674',
               '"decision_tokens": 18000', '"validation_tokens": 88674',
               '"sft": 363', '"light_only": 79311', '"pair": 4500',
               'steps_requested=306', 'verdict=fail'):
        assert kw in log, kw
    # 仓库内 SFT 363 行可重算：每行仅 1 个 <V:PASS>，无 <D:>
    sft_rows = [json.loads(x) for x in SFT.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(sft_rows) == 363
    sft_v = Counter(); sft_d = Counter()
    for r in sft_rows:
        sft_v.update(re.findall(r"<V:[^>]+>", r.get("sequence", "")))
        sft_d.update(re.findall(r"<D:[^>]+>", r.get("sequence", "")))
    assert dict(sft_v) == {"<V:PASS>": 363} and not sft_d


def _local_pairs_path():
    cands = []
    env = os.environ.get("PAIRFIX_PAIRS_TRAIN")
    if env:
        cands.append(Path(env))
    cands += [REPO.parent / "repair_pairs_causal" / "translation_pairs_train.jsonl",
              Path("/home/workbuddy/dswork/repair_pairs_causal/translation_pairs_train.jsonl")]
    for c in cands:
        if c.is_file():
            return c
    return None


def test_recompute_pair_tokens_from_local_file_when_available():
    p = _local_pairs_path()
    if p is None:
        pytest.skip("本地无 4,500 行配对训练文件；audit JSON 数已与训练日志总量/SFT 交叉校验")
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PAIR_SHA
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    assert len(rows) == 4500
    dec = Counter(); val = Counter()
    for r in rows:
        seq = r["sequence_marked"]
        dec.update(re.findall(r"<D:[^>]+>", seq))
        val.update(re.findall(r"<V:[^>]+>", seq))
    a = _j(ATTR)["token_bias"]["pair_rows"]
    assert dict(dec) == a["decision_breakdown"]
    assert dict(val) == a["validation_breakdown"]
    assert sum(dec.values()) == a["decision_tokens"] == 18000
    assert sum(val.values()) == a["validation_tokens"] == 9000
    assert sum(dec.values()) + sum(val.values()) == a["marked_total"] == 27000


def test_panel_1a_per_point_matches_summary_and_mix2_diag():
    a = _j(ATTR)["panels"]["1a"]
    sp = _j(SUMMARY)["panels"]["1a"]
    dp = _j(DIAG)["panels"]["1a_decision_teacher_forced"]
    pc = a["paircausal"]
    mx = a["mix2"]
    assert a["n"] == 2492 and a["n_points"] == 7 and a["points_order"] == POINTS
    assert a["panel"] == "1a_decision_teacher_forced"
    # 聚合指标与 T-1819 summary 一致
    for k_s, k_a in (("n", "n"), ("accuracy_micro", "accuracy_micro"), ("accuracy_macro", "accuracy_macro"),
                     ("majority_baseline_micro", "majority_baseline_micro"),
                     ("minority_class_recall_micro", "minority_class_recall_micro"),
                     ("verdict", "verdict")):
        assert pc[k_a] == sp[k_s], (k_a, pc[k_a], sp[k_s])
    assert pc["wilson95_micro"] == sp["wilson95_micro"]
    assert pc["correct"] == sp["wilson95_micro"]["k"] == 1793
    # MIX2 列与 diag_l1_breakdown_2027-01 完全一致
    assert mx["accuracy_micro"] == dp["accuracy_micro"] and mx["accuracy_macro"] == dp["accuracy_macro"]
    assert mx["correct"] == dp["correct"] == 2160
    for point in POINTS:
        assert mx["per_point"][point] == {"n": dp["per_point"][point]["n"],
                                          "correct": dp["per_point"][point]["correct"],
                                          "accuracy": dp["per_point"][point]["accuracy"]}
    # 分点与 summary 聚合自洽：correct/n 复算、合计与 macro 均值
    assert sum(pc["per_point"][p]["correct"] for p in POINTS) == pc["correct"] == 1793
    assert sum(pc["per_point"][p]["n"] for p in POINTS) == a["n"] == 2492
    for point in POINTS:
        rec = pc["per_point"][point]
        assert rec["n"] == mx["per_point"][point]["n"]
        assert abs(rec["accuracy"] - rec["correct"] / rec["n"]) < 1e-12
        expect_delta = round((rec["accuracy"] - mx["per_point"][point]["accuracy"]) * 100, 4)
        assert rec["delta_pp"] == expect_delta
    assert abs(pc["accuracy_micro"] - pc["correct"] / a["n"]) < 1e-12
    accs = [pc["per_point"][p]["accuracy"] for p in POINTS]
    assert abs(sum(accs) / len(accs) - pc["accuracy_macro"]) < 1e-12
    assert pc["accuracy_macro"] == sp["accuracy_macro"]
    # 卡面记录的分点值与不变点
    assert round(pc["per_point"]["EDIT"]["accuracy"], 6) == 0.649254
    assert pc["per_point"]["EDIT"]["correct"] == 261
    assert round(pc["per_point"]["RETRY"]["accuracy"], 6) == 0.119403
    assert pc["per_point"]["RETRY"]["correct"] == 48
    assert pc["per_point"]["SAFE"]["accuracy"] == 1.0 and pc["per_point"]["FIX"]["accuracy"] == 1.0
    for point in ("NEXT", "CTX", "PLAN"):
        assert pc["per_point"][point]["correct"] == mx["per_point"][point]["correct"]
        assert pc["per_point"][point]["accuracy"] == mx["per_point"][point]["accuracy"]
    # RETRY 精确等于全量预测 YES 的少数类命中（固定 RETRY=YES 偏置）
    rc = a["retry_fixed_yes_check"]
    assert rc["yes_support"] == dp["per_point"]["RETRY"]["per_option"]["YES"]["support"] == 48
    assert rc["no_support"] == dp["per_point"]["RETRY"]["per_option"]["NO"]["support"] == 354
    assert rc["paircausal_retry_correct"] == pc["per_point"]["RETRY"]["correct"] == 48
    assert rc["paircausal_retry_accuracy"] == pc["per_point"]["RETRY"]["accuracy"]
    assert rc["paircausal_predicted_option"] == "YES"
    # Δ
    assert a["delta"]["correct"] == 1793 - 2160 == -367
    assert a["delta"]["accuracy_micro_pp"] == round((sp["accuracy_micro"] - dp["accuracy_micro"]) * 100, 4) == -14.7271
    assert a["delta"]["accuracy_macro_pp"] == round((sp["accuracy_macro"] - dp["accuracy_macro"]) * 100, 4) == -13.0419
    assert a["consistency"] == {"sum_per_point_correct": 1793, "sum_per_point_n": 2492,
                                "matches_summary_accuracy_micro": True, "matches_summary_accuracy_macro": True}


def test_panel_1b_2_3_match_summary_and_mix2_diag():
    a = _j(ATTR)["panels"]
    sp = _j(SUMMARY)["panels"]
    dp = _j(DIAG)["panels"]
    # 1b
    b1 = a["1b"]; sb = sp["1b"]; db = dp["1b_decision_free_generation"]
    for k in ("n", "total_tokens", "decision_token_count", "legal_decision_token_count",
              "decision_density_pooled", "legal_decision_exact_match_rate"):
        assert b1["paircausal"][k] == sb[k], k
    for k in ("n", "total_tokens", "decision_token_count", "decision_density_pooled",
              "legal_decision_exact_match_rate"):
        assert b1["mix2"][k] == db[k], k
    assert b1["paircausal"]["total_tokens"] == 5710 and b1["mix2"]["total_tokens"] == 4784
    assert b1["delta"]["total_tokens"] == 926 and b1["delta"]["decision_density_pooled"] == 0.0
    assert b1["paircausal"]["decision_token_count"] == 0 and b1["mix2"]["decision_token_count"] == 0
    # 2
    p2 = a["2"]; s2 = sp["2"]; d2 = dp["2_validation_calibration"]
    for k in ("n", "n_with_probs", "ece", "brier_multiclass", "failure_recall", "failure_total",
              "blind_pass_count", "blind_pass_rate_over_failures", "pass_precision", "pass_recall"):
        assert p2["paircausal"][k] == s2[k], k
    for k in ("n", "n_with_probs", "ece", "brier_multiclass", "failure_recall", "failure_total",
              "blind_pass_count", "blind_pass_rate_over_failures", "pass_precision", "pass_recall"):
        assert p2["mix2"][k] == d2[k], k
    assert p2["paircausal"]["blind_pass_count"] == p2["paircausal"]["failure_total"] == 22
    assert p2["mix2"]["blind_pass_count"] == p2["mix2"]["failure_total"] == 18
    assert p2["paircausal"]["failure_recall"] == 0.0
    assert p2["delta"]["ece"] == round(s2["ece"] - d2["ece"], 6) == 0.132776
    assert p2["delta"]["ece_worsen_vs_mix2"] == _j(SUMMARY)["verdict_rule"]["ece_worsen_vs_mix2"] == 0.132776
    assert p2["delta"]["brier_multiclass"] == round(s2["brier_multiclass"] - d2["brier_multiclass"], 6) == 0.265626
    # 3
    p3 = a["3"]; s3 = sp["3"]; d3 = dp["3_repair_edit_f1"]
    for k in ("n", "micro_precision", "micro_recall", "micro_f1", "macro_f1",
              "normalized_exact_match_rate", "pred_ops_total", "gold_ops_total", "matched_ops_total"):
        assert p3["paircausal"][k] == s3[k], k
    for k in ("n", "micro_precision", "micro_recall", "micro_f1", "macro_f1",
              "normalized_exact_match_rate", "pred_ops_total", "gold_ops_total", "matched_ops_total"):
        assert p3["mix2"][k] == d3[k], k
    assert p3["paircausal"]["pred_ops_total"] == 930 and p3["paircausal"]["gold_ops_total"] == 68
    assert p3["paircausal"]["matched_ops_total"] == 17
    assert p3["mix2"]["pred_ops_total"] == 354 and p3["mix2"]["gold_ops_total"] == 68
    assert p3["mix2"]["matched_ops_total"] == 0
    assert p3["paircausal"]["pred_ops_total"] > p3["paircausal"]["gold_ops_total"] * 10
    assert p3["delta"]["micro_f1"] == p3["paircausal"]["micro_f1"]
    assert p3["delta"]["micro_f1_pp"] == round((p3["paircausal"]["micro_f1"] - p3["mix2"]["micro_f1"]) * 100, 4) == 3.4068
    assert p3["delta"]["pred_ops_total"] == 576 and p3["delta"]["matched_ops_total"] == 17


def test_heldout_500_and_attribution_links():
    a = _j(ATTR)
    s = _j(SUMMARY)
    pe = s["paired_eval"]
    h = a["heldout_500"]
    assert h["n"] == pe["n"] == 500
    for k in ("paircausal_edit_f1_micro", "paircausal_edit_f1_macro",
              "paircausal_micro_precision", "paircausal_micro_recall",
              "mix2_baseline_edit_f1_micro", "mix2_baseline_edit_f1_macro",
              "mix2_baseline_micro_precision", "mix2_baseline_micro_recall",
              "edit_f1_micro_delta_pp", "edit_f1_macro_delta_pp",
              "paircausal_checkpoint_sha256", "mix2_checkpoint_sha256"):
        assert h[k] == pe[k], k
    assert h["edit_f1_micro_delta_pp"] == round((h["paircausal_edit_f1_micro"] - h["mix2_baseline_edit_f1_micro"]) * 100, 4) == 2.5773
    assert h["edit_f1_macro_delta_pp"] == round((h["paircausal_edit_f1_macro"] - h["mix2_baseline_edit_f1_macro"]) * 100, 4) == 1.4435
    assert 0.0 < h["edit_f1_micro_delta_pp"] < 5.0  # 有微弱信号但未达 pass 的 +5pp
    assert h["pred_ops_total"] == 5272 and h["gold_ops_total"] == 600
    assert h["pred_ops_total"] > h["gold_ops_total"] * 8
    assert "card_recorded" in h["pred_ops_source"]
    sub = a["subject"]
    assert sub["summary_json"] == "reports/paircausal_summary_2027-01b.json"
    assert sub["mix2_diag_json"] == "reports/diag_l1_breakdown_2027-01.json"
    assert a["attribution"]["primary"] == "pair_row_decision_validation_token_bias"
    assert "PAIRCAUSAL_MASKDEC" in a["attribution"]["next_prereg"]


def test_provenance_exclusion_and_fail_not_rewritten():
    a = _j(ATTR)
    s = _j(SUMMARY)
    g2 = _j(G2)
    pv = a["provenance_exclusion"]
    assert pv["merged"]["rows"] == 83811 and pv["merged"]["sha256"] == MERGED_SHA
    assert pv["mix2_head"]["rows"] == 79311 and pv["mix2_head"]["sha256"] == MIX2_SHA
    assert pv["pair_tail"]["rows"] == 4500 and pv["pair_tail"]["sha256"] == PAIR_SHA
    assert pv["pair_tail"]["local_sha256_recomputed"] is True
    assert pv["pair_eval"]["sha256"] == EVAL_SHA and pv["decisions"]["sha256"] == DEC_SHA
    assert pv["init_checkpoint"] == {"file_sha256": SLIM_SHA, "source_sha256": INIT_SHA,
                                     "step": 4900, "slim": True, "matches_t1819": True}
    tr = pv["training"]
    assert tr["steps_requested"] == tr["steps_completed"] == tr["history_steps"] == 306
    assert tr["base_step"] == 4900 and tr["total_steps_target"] == 5206
    assert tr["history_range"] == [4901, 5206] and tr["best_step"] == 5150
    assert tr["best_val_loss"] == s["training"]["val_loss_best"] == 0.17637
    for tr_k, s_k in (("loss_first", "loss_first"), ("loss_last", "loss_last"),
                      ("loss_min", "loss_min"), ("loss_mean", "loss_mean"),
                      ("trainer_elapsed_s", "trainer_elapsed_s")):
        assert tr[tr_k] == s["training"][s_k], tr_k
    assert tr["matches_t1819"] is True
    # summary / G2 / verdict 不得改写为 pass/partial
    assert s["verdict"] == "fail" and s["rollback"] == "rollback_mix2_best" and s["unlock_950m"] is False
    assert g2["g2"]["pass"] is True and g2["summary"]["L0"]["counts_toward"] == 60
    assert g2["summary"]["L1"]["semantic_ok"] == 17 and g2["summary"]["L1"]["check_pass"] == 53
    ex = a["excluded_causes"]
    for k in ("data_or_provenance_error", "step_count_or_incomplete_training",
              "eval_or_checker_or_threshold_change"):
        assert ex[k]["excluded"] is True
    assert "排除" in ex["conclusion"]
    # 预注册阈值必须与 T-1819 summary 完全一致
    assert a["preregistration"]["thresholds"] == s["thresholds"]


def test_attribution_markdown_numbers_and_honesty():
    t = MD.read_text(encoding="utf-8")
    for kw in ("T-1837", "T-1819", "PAIRCAUSAL 2027-01b", "verdict=fail", "回滚 MIX2",
               "不自动解锁 950M", "PAIRCAUSAL_MASKDEC", "诚实边界", "未训练", "只读复算",
               "18,000", "9,000", "27,000", "79,311", "0.649254", "0.119403",
               "0.7328", "0.1328", "930", "68", "5,272", "600",
               MERGED_SHA, MIX2_SHA, PAIR_SHA, EVAL_SHA, DEC_SHA, INIT_SHA, SLIM_SHA):
        assert kw in t, kw
    assert "83,811" in t and "4,500" in t and "4900" in t and "5206" in t
    # 归因报告不得宣称训练已完成或编造新结果
    for bad in ("训练已完成", "已完成训练", "实测结果：", "pass（通过）"):
        assert bad not in t, bad
    assert "48/402" in t and "261/402" in t


def test_prereg_written_before_run_single_variable_and_thresholds():
    assert PREREG.is_file()
    t = PREREG.read_text(encoding="utf-8")
    for kw in ("唯一变量", "PAIRCAUSAL_MASKDEC", "先定后跑", "不训练", "零训练",
               "MIX2", "83,811", "4,500", "79,311", "ebeca4d0", MIX2_SHA, PAIR_SHA,
               "fcacc0cb", "f0acb520", "4900", "reset", "306", "5206",
               "seq-len 1024", "batch-size 4", "grad-accum 16", "lr 3e-4", "warmup 0",
               "seed 20261112", "--no-loss-mask", "literal-loss-weight 1.0",
               "copy-loss-weight 1.0", "structure-weight 0.3", "prompt-style task",
               "device cuda", "amp auto", "activation-checkpointing", "eval-every 25",
               "keep-best 1", "keep-last 1",
               "L0 60", "L1 60", "贪心", "max_new_tokens=480", "constrain_structure=true",
               "max_same_token_run=0", "500", "edit-level F1", "Wilson 95%", "ECE",
               "51/60", "15/60", "25/60", "52/60", "+5pp", "0.02", "20–24", "20/60",
               "partial", "fail", "pass", "安全门", "单 seed", "第二 seed", "val_loss",
               "18,000", "9,000", "27,000", "<V:PASS>", "pair_rows_seen=4500",
               "masked_decision_tokens=18000", "masked_validation_tokens=9000",
               "masked_total=27000", "T-1838", "2027-01c", "is_pair_repair_sequence",
               "apply_maskdec_weights", "PAIRCAUSAL_MASKDEC=1", "默认关闭"):
        assert kw in t, kw
    # 唯一变量：不得写入第二个变量 / 不得宣称已有结果
    for bad in ("训练已完成", "已完成训练", "实测结果：", "已完成 PAIRCAUSAL 真训"):
        assert bad not in t, bad
    assert "不自动解锁 950M" in t and "回滚 MIX2" in t
    assert t.count("唯一变量") >= 1 and "不叠加任何第二变量" in t
    # 预注册不得列出训练后的数值结果（如 G2 实测 17/60 是背景事实，允许出现；但不得有“本次结果”）
    assert "本次结果" not in t and "本卡结果" not in t


def test_all_referenced_artifacts_exist():
    refs = [
        "reports/paircausal_summary_2027-01b.json",
        "reports/PAIRCAUSAL真训_2027-01b.md",
        "reports/t1358_paircausal_g2_eval_2027-01b.json",
        "reports/t1358_paircausal_train_2027-01b.log",
        "reports/diag_l1_breakdown_2027-01.json",
        "reports/pairfix_attribution_2027-01.json",
        "reports/PAIRCAUSAL失败归因_2027-01.md",
        "reports/下一单变量训练预注册_PAIRCAUSAL_MASKDEC_2027-01.md",
        "data/sft/train_sequences.jsonl",
    ]
    for r in refs:
        assert (REPO / r).is_file(), r
    # 预注册与归因相互引用
    t = PREREG.read_text(encoding="utf-8")
    assert "reports/PAIRCAUSAL失败归因_2027-01.md" in t
    assert "reports/pairfix_attribution_2027-01.json" in t
    md = MD.read_text(encoding="utf-8")
    assert "reports/下一单变量训练预注册_PAIRCAUSAL_MASKDEC_2027-01.md" in md
    assert "reports/pairfix_attribution_2027-01.json" in md
