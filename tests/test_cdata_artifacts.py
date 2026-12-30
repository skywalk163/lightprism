# -*- coding: utf-8 -*-
"""T-1605 CDATA 训练/评测/归因产物契约测试（纯 CPU）。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import attr_cdata  # noqa: E402
import verify_cdata  # noqa: E402


def test_eval_tool_verifier_and_g2():
    doc = json.loads((ROOT / "reports" / "t1358_cdata_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    res = verify_cdata.validate_doc(doc)
    assert doc["task"] == "T-1605"
    assert doc["data"]["sha256"] == verify_cdata.DATA_SHA
    assert doc["model"]["sha256"] == "f013699554b39305e49e0e889fc4673b10fc518d926f9b1956bf70410ee770f8"
    assert res["L0"]["counts_toward"] == 60 and res["L0"]["truncated"] == 0
    assert res["L1"]["semantic_ok"] == 0 and res["L1"]["check_pass"] == 46
    assert res["L1"]["check_timeout"] == 0 and res["L1"]["truncated"] == 0
    assert res["g2"] == {
        "L0_min": 51, "L1_min": 15,
        "L0_pass": True, "L1_pass": False, "pass": False,
    }
    cp = {}
    for r in doc["L1_rows"]:
        g = r["id"][:5]
        cp.setdefault(g, [0, 0])
        cp[g][0] += int(bool(r["check_pass"]))
        cp[g][1] += int(bool(r["semantic_ok"]))
    assert cp["L1-05"] == [5, 0] and cp["L1-09"] == [5, 0]
    assert all(sem == 0 for _, sem in cp.values())


def test_attribution_json_and_report():
    doc = json.loads((ROOT / "reports" / "t1358_cdata_attribution_2026-12.json").read_text(encoding="utf-8"))
    fresh = attr_cdata.build_attribution(ROOT)
    assert doc == fresh
    assert doc["task"] == "T-1605"
    assert doc["attribution_totals"] == {
        "semantic_ok": 0, "check_pass_template_constant": 46, "name_error": 9,
        "type_error": 5, "parse_error": 0, "checker_timeout": 0, "other": 0,
    }
    assert doc["cdata_cross_check"]["verdict"] == "pass"
    assert doc["cdata_cross_check"]["sha256"] == verify_cdata.DATA_SHA
    assert set(doc["target_groups"]) == {"L1-01", "L1-05", "L1-09", "L1-10", "L1-11"}
    report = (ROOT / "reports" / "CDATA失败归因_2026-12.md").read_text(encoding="utf-8")
    assert "T-1605" in report and "FAIL" in report
    train_report = (ROOT / "reports" / "CDATA短解真训_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1605", "CDATA", "--literal-loss-weight", "1.0", "--no-loss-mask",
                  "15/60", "51/60", "60/60", "46/60", "f013699554b39305e49e0e889fc4673b10fc518d926f9b1956bf70410ee770f8"):
        assert token in train_report, token


def test_cli_selftests():
    for script in ("verify_cdata.py", "attr_cdata.py"):
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), "--selftest"],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        )
        assert r.returncode == 0, r.stderr + r.stdout
        assert "SELFTEST OK T-1605 CDATA" in r.stdout