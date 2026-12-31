# -*- coding: utf-8 -*-
"""T-1744 MIX2 混合配比+早停产物契约测试（纯 CPU）。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_mix2_eval_g2():
    d = json.loads((ROOT / "reports" / "t1358_mix2_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    assert d["task"] == "T-1744"
    assert d["data"]["sha256"] == "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"
    assert d["data"]["rows"] == 79311
    assert d["model"]["sha256"] == "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
    l0, l1, g2 = d["summary"]["L0"], d["summary"]["L1"], d["g2"]
    assert l0["counts_toward"] == 60 and l0["truncated"] == 0
    assert l1["semantic_ok"] == 22 and l1["check_pass"] == 59 and l1["check_timeout"] == 0
    assert g2 == {"L0_min": 51, "L1_min": 15, "L0_pass": True, "L1_pass": True, "pass": True}
    groups = {}
    for r in d["L1_rows"]:
        g = r["id"][:5]
        groups[g] = groups.get(g, [0, 0])
        groups[g][0] += int(bool(r["semantic_ok"]))
        groups[g][1] += int(bool(r["check_pass"]))
    assert groups["L1-01"] == [4, 5] and groups["L1-04"] == [5, 5]
    assert groups["L1-05"] == [3, 5] and groups["L1-09"] == [4, 5] and groups["L1-10"] == [5, 5]
    assert sum(v[0] for v in groups.values()) == 22


def test_mix2_summary_and_report():
    s = json.loads((ROOT / "reports" / "mix2_summary_2026-12.json").read_text(encoding="utf-8"))
    assert s["task"] == "T-1744"
    assert s["val_history"]["best_step"] == 4900
    assert abs(s["val_history"]["best_val_loss"] - 0.17617) < 1e-6
    assert s["loss"]["steps"] == 306
    assert s["eval_best"]["g2"]["pass"] is True
    report = (ROOT / "reports" / "MIX2混合配比_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1744", "MIX2", "22/60", "59/60", "60/60", "4900", "0.17617",
                  "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"):
        assert token in report, token
    assert (ROOT / "scripts" / "build_mix2.py").is_file()
    assert (ROOT / "scripts" / "build_repair_copy2.py").is_file()