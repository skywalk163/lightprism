#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1886 判据：PAIRCAUSAL_DECW025 预注册冻结字段、sha、唯一变量、阈值、不覆盖旧产物、未启动训练。"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "reports" / "下一单变量训练预注册_PAIRCAUSAL_DECW025_2027-01e.md"
PREREG = REPO / "reports" / "paircausal_decw025_prereg_2027-01e.json"


def _load():
    return json.loads(PREREG.read_text(encoding="utf-8"))


def test_files_exist_and_unstarted_statements():
    assert DOC.is_file() and PREREG.is_file()
    doc = DOC.read_text(encoding="utf-8")
    assert "2027-01e" in doc
    assert "未启动训练" in doc
    assert "未启动 C500" in doc
    # 不得声称已经执行/完成真训或已有 2027-01e 结果
    assert "已完成真训" not in doc
    assert "真训已完成" not in doc
    reg = _load()
    assert reg["training_started"] is False
    assert reg["c500_started"] is False
    assert reg["frozen"] is True


def test_data_and_init_shas_frozen():
    reg = _load()
    data = reg["data"]
    assert data["merged"]["rows"] == 83811
    assert data["merged"]["sha256"] == "ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839"
    assert data["mix2"]["rows"] == 79311
    assert data["mix2"]["sha256"] == "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"
    assert data["pair_train"]["rows"] == 4500
    assert data["pair_train"]["sha256"] == "ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2"
    assert data["eval_pairs"]["rows"] == 500
    assert data["eval_pairs"]["sha256"] == "15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b"
    assert data["decisions"]["rows"] == 241
    assert data["decisions"]["sha256"] == "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668"
    init = reg["init"]
    assert init["file_sha256"] == "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
    assert init["source_sha256"] == "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
    assert init["step"] == 4900
    assert init["format"].startswith("weights-only fp16")
    doc = DOC.read_text(encoding="utf-8")
    for short in ("ebeca4d0", "b73d6167", "ea8cef1a", "15f8f877", "c0ef890d", "fcacc0cb", "f0acb520"):
        assert short in doc


def test_hyperparams_frozen():
    hp = _load()["hyperparams"]
    assert hp == {
        "steps": 306, "base_step": 4900, "target_step": 5206,
        "seq_len": 1024, "batch_size": 4, "grad_accum": 16,
        "lr": "3e-4", "warmup": 0, "seed": 20261112,
        "loss_mask": False, "literal_loss_weight": 1.0, "copy_loss_weight": 1.0,
        "structure_weight": 0.3, "prompt_style": "task", "amp": "auto",
        "activation_checkpointing": True, "eval_every": 25,
        "keep_best": 1, "keep_last": 1,
    }
    doc = DOC.read_text(encoding="utf-8")
    for token in ("306 步", "seq_len 1024", "batch_size 4", "grad_accum 16", "lr 3e-4",
                  "warmup 0", "seed 20261112", "literal_loss_weight 1.0", "copy_loss_weight 1.0",
                  "structure_weight 0.3", "prompt_style=task", "amp auto",
                  "activation-checkpointing", "eval_every 25", "keep-best 1", "keep-last 1"):
        assert token in doc


def test_single_variable_decw025_is_sole_change():
    sv = _load()["single_variable"]
    assert sv["name"] == "PAIRCAUSAL_DECW025"
    assert sv["env"] == "PAIRCAUSAL_DECW"
    assert sv["env_value"] == "0.25"
    assert sv["weight"] == 0.25
    assert sv["pair_rows"] == 4500
    assert sv["weighted_positions_total"] == 27000
    assert sv["masked_decision_tokens"] + sv["masked_validation_tokens"] == 27000
    assert sv["masked_decision_tokens"] == 18000 and sv["masked_validation_tokens"] == 9000
    assert "从 0" in sv["rule"] and "0.25" in sv["rule"]
    assert "其余 token 保持 1.0" in sv["rule"] and "MIX2 79,311 行保持 1.0" in sv["rule"]
    for inv in ("输入序列", "数据行顺序", "阈值", "checker", "题面", "TokenSpace", "不叠加第二变量"):
        assert any(inv in x for x in sv["frozen_invariants"])
    doc = DOC.read_text(encoding="utf-8")
    assert "PAIRCAUSAL_DECW=0.25" in doc
    assert "18,000" in doc and "9,000" in doc and "27,000" in doc
    assert "从 0 改为" in doc


def test_acceptance_thresholds_and_verdict_order():
    acc = _load()["acceptance"]
    sg = acc["safety_gate"]
    assert sg["L0_min"] == 51 and sg["L0_n"] == 60
    assert sg["L1_semantic_min"] == 15 and sg["L1_n"] == 60
    assert sg["also_check_pass_min"] == 52
    p = acc["pass"]
    assert p["L1_semantic_min"] == 25
    assert p["L1_check_pass_min"] == 52
    assert p["heldout_edit_f1_gain_vs_mix2_pp_min"] == 5.0
    assert p["ece_worsening_max"] == 0.02
    assert "L1 sem<20/60" in " ".join(acc["fail"]["conditions"])
    assert "安全门失守" in " ".join(acc["fail"]["conditions"])
    assert acc["auto_unlock_950m"] is False
    assert "回滚 MIX2" in acc["fail_action"]
    doc = DOC.read_text(encoding="utf-8")
    for token in ("L0 ≥ 51/60", "L1 sem ≥ 15/60", "L1 sem ≥ 25/60", "check_pass ≥ 52/60",
                  "提升 ≥ 5pp", "ECE 恶化 ≤ 0.02", "L1 sem<20/60", "回滚 MIX2",
                  "不自动解锁 950M"):
        assert token in doc


def test_suffix_2027_01e_and_old_outputs_not_overwritten():
    reg = _load()
    art = reg["artifacts"]
    assert reg["suffix"] == "2027-01e"
    assert art["suffix"] == "2027-01e"
    for old in ("2027-01", "2027-01b", "2027-01c"):
        assert old in art["does_not_overwrite"]
    for p in art["planned"]:
        assert ("2027-01e" in p) or ("2027_01e" in p)
        assert "2027-01c" not in p and "2027-01b" not in p
    assert "best_slim.pt" in art["weight_archive"]
    assert "≤100MB" in art["weight_archive"]
    assert "OpenI" in art["weight_archive"]
    assert "stop/delete C500" in art["weight_archive"]
    doc = DOC.read_text(encoding="utf-8")
    assert "不覆盖 `2027-01` / `2027-01b` / `2027-01c`" in doc
    assert "best_slim.pt" in doc and "≤100MB" in doc
