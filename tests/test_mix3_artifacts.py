# -*- coding: utf-8 -*-
"""T-1745 MIX3 边界复制实验与 best_val 修复产物测试（纯 CPU）。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_mix3fix_eval_and_summary():
    fix = json.loads((ROOT / "reports" / "t1358_mix3fix_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    assert fix["task"] == "T-1745"
    assert fix["data"]["sha256"] == "848b6c0a1f7502c21bdb4b9213655c5ec37c1febe29d55f9b7f874d3dfc3961a"
    assert fix["data"]["rows"] == 99311
    assert fix["model"]["sha256"] == "19fb6a35ccba874f14881c690cb18d0e0403b7da3d96161517c8b2e952544300"
    assert fix["summary"]["L0"]["counts_toward"] == 60
    assert fix["summary"]["L1"]["semantic_ok"] == 15 and fix["summary"]["L1"]["check_pass"] == 56
    assert fix["g2"]["pass"] is True
    first = json.loads((ROOT / "reports" / "t1358_mix3_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    assert first["model"]["sha256"] == "5561087e3f1b044bc4b5a9b138ef160d7c5b03ff0aff2f43fa211479111cf4d3"
    assert first["summary"]["L1"]["semantic_ok"] == 14 and first["g2"]["pass"] is False
    s = json.loads((ROOT / "reports" / "mix3_summary_2026-12.json").read_text(encoding="utf-8"))
    assert s["task"] == "T-1745"
    assert s["MIX3FIX"]["val"]["best_step"] == 5025
    assert s["MIX3FIX"]["eval_best"]["L1_semantic"] == 15
    assert "MIX2" in s["best_remaining"] and "22/60" in s["best_remaining"]
    report = (ROOT / "reports" / "MIX3边界复制实验_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1745", "MIX3", "MIX3FIX", "19fb6a35", "5561087e", "best_val", "22/60", "15/60"):
        assert token in report, token
    mt = (ROOT / "scripts" / "mixed_train.py").read_text(encoding="utf-8")
    assert "best_val" in mt and "TRAIN_INIT" in mt and "init_reset" in mt