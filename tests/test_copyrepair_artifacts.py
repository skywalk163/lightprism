# -*- coding: utf-8 -*-
"""T-1727 COPYREPAIR / COPYFT2 产物契约测试（纯 CPU）。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_copyrepair_eval_g2_pass():
    d = json.loads((ROOT / "reports" / "t1358_copyrepair_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    assert d["task"] == "T-1727"
    assert d["data"]["sha256"] == "c9efaa8c34fbdffe6329c766e18229361ddbf4986b4234c6d92867f7013aadf6"
    assert d["data"]["rows"] == 55325
    assert d["model"]["sha256"] == "7b0aefea83c199026d6318150d795b969c233d172feaebfae2b140b346a27b91"
    l0, l1, g2 = d["summary"]["L0"], d["summary"]["L1"], d["g2"]
    assert l0["counts_toward"] == 59 and l0["truncated"] == 1
    assert [r["id"] for r in d["L0_rows"] if r["truncated"]] == ["L0-08-04"]
    assert l1["semantic_ok"] == 16 and l1["check_pass"] == 43 and l1["check_timeout"] == 0
    assert g2 == {"L0_min": 51, "L1_min": 15, "L0_pass": True, "L1_pass": True, "pass": True}
    groups = {}
    for r in d["L1_rows"]:
        g = r["id"][:5]
        groups[g] = groups.get(g, [0, 0])
        groups[g][0] += int(bool(r["semantic_ok"]))
        groups[g][1] += int(bool(r["check_pass"]))
    assert groups["L1-10"] == [5, 5] and groups["L1-11"] == [4, 5]
    assert groups["L1-05"] == [3, 5] and groups["L1-09"] == [1, 2]
    assert sum(v[0] for v in groups.values()) == 16


def test_copyft2_control_and_summary():
    d = json.loads((ROOT / "reports" / "t1358_copyft2_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    assert d["model"]["sha256"] == "6a14f4936d30e3f67f17c62ae00e712c29f2862fda3b2404ecf97247b6034300"
    assert d["summary"]["L0"]["counts_toward"] == 60
    assert d["summary"]["L1"]["semantic_ok"] == 13 and d["summary"]["L1"]["check_pass"] == 54
    assert d["g2"]["pass"] is False
    s = json.loads((ROOT / "reports" / "copyrepair_summary_2026-12.json").read_text(encoding="utf-8"))
    assert s["task"] == "T-1727"
    assert s["COPYREPAIR"]["eval"]["g2"]["pass"] is True
    assert s["COPYREPAIR"]["loss"]["steps"] == 306 and s["COPYFT2"]["loss"]["steps"] == 306
    report = (ROOT / "reports" / "COPYREPAIR复验_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1727", "COPYREPAIR", "COPYFT2", "COPYFT", "16/60", "59/60", "43/60",
                  "7b0aefea83c199026d6318150d795b969c233d172feaebfae2b140b346a27b91"):
        assert token in report, token
    assert (ROOT / "scripts" / "build_repair_copy.py").is_file()