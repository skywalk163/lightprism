# -*- coding: utf-8 -*-
"""T-1743 MIX1 混合配比+早停产物契约测试（纯 CPU）。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_mix1_best_eval():
    d = json.loads((ROOT / "reports" / "t1358_mix1_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    assert d["task"] == "T-1743"
    assert d["data"]["sha256"] == "dfe91978b90d17ee32f1a58eb6d2f707e51ac8e80818307589693aa953977e17"
    assert d["data"]["rows"] == 67311
    assert d["model"]["sha256"] == "3c0c48bd697a569c98f9d34de3eda882cfc92a9aebead4e81d77e3ddbc0b8c70"
    l0, l1, g2 = d["summary"]["L0"], d["summary"]["L1"], d["g2"]
    assert l0["counts_toward"] == 60 and l0["truncated"] == 0
    assert l1["semantic_ok"] == 19 and l1["check_pass"] == 53 and l1["check_timeout"] == 0
    assert g2 == {"L0_min": 51, "L1_min": 15, "L0_pass": True, "L1_pass": True, "pass": True}
    groups = {}
    for r in d["L1_rows"]:
        g = r["id"][:5]
        groups[g] = groups.get(g, [0, 0])
        groups[g][0] += int(bool(r["semantic_ok"]))
        groups[g][1] += int(bool(r["check_pass"]))
    assert groups["L1-01"] == [4, 4] and groups["L1-04"] == [5, 5]
    assert groups["L1-05"] == [3, 5] and groups["L1-09"] == [1, 5] and groups["L1-10"] == [5, 5]
    assert sum(v[0] for v in groups.values()) == 19


def test_mix1_last_control_and_early_stop_summary():
    d = json.loads((ROOT / "reports" / "t1358_mix1_last_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    assert d["model"]["sha256"] == "30577075626f1cd40a5a8cb22a2b3d94aa6b72064f6c9e752260eb10eabef6d6"
    assert d["summary"]["L1"]["semantic_ok"] == 18 and d["summary"]["L1"]["check_pass"] == 49
    assert d["g2"]["pass"] is True
    s = json.loads((ROOT / "reports" / "mix1_summary_2026-12.json").read_text(encoding="utf-8"))
    assert s["task"] == "T-1743"
    assert s["val_history"]["best_step"] == 4850
    assert abs(s["val_history"]["best_val_loss"] - 0.17645) < 1e-6
    assert s["loss"]["steps"] == 306
    report = (ROOT / "reports" / "MIX1混合配比早停_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1743", "MIX1", "19/60", "53/60", "60/60", "4850", "0.17645",
                  "3c0c48bd697a569c98f9d34de3eda882cfc92a9aebead4e81d77e3ddbc0b8c70"):
        assert token in report, token
    assert (ROOT / "scripts" / "build_mix1.py").is_file()
    assert (ROOT / "scripts" / "mixed_train.py").is_file()