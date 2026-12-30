# -*- coding: utf-8 -*-
"""T-1723 C3DATA 训练/评测/归因产物契约测试（纯 CPU）。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import attr_c3data  # noqa: E402
import verify_c3data  # noqa: E402


def test_eval_tool_verifier_and_g2():
    doc = json.loads((ROOT / "reports" / "t1358_c3data_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    res = verify_c3data.validate_doc(doc)
    assert doc["task"] == "T-1723"
    assert doc["data"]["sha256"] == verify_c3data.DATA_SHA
    assert doc["model"]["sha256"] == "4c7b19d93e88d1a9c8cb0b1dca1dfea4e762123d8e33b24a0a7806a68f5d2931"
    assert res["L0"]["counts_toward"] == 60 and res["L0"]["truncated"] == 0
    assert res["L1"]["semantic_ok"] == 0 and res["L1"]["check_pass"] == 50
    assert res["L1"]["check_timeout"] == 0 and res["L1"]["truncated"] == 0
    assert res["g2"] == {"L0_min": 51, "L1_min": 15, "L0_pass": True, "L1_pass": False, "pass": False}
    for g in ("L1-01", "L1-05", "L1-09", "L1-10"):
        rr = [r for r in doc["L1_rows"] if r["id"][:5] == g]
        assert len(rr) == 5 and all(r["check_pass"] for r in rr) and not any(r["semantic_ok"] for r in rr)


def test_attribution_json_and_report():
    doc = json.loads((ROOT / "reports" / "t1358_c3data_attribution_2026-12.json").read_text(encoding="utf-8"))
    fresh = attr_c3data.build_attribution(ROOT)
    assert doc == fresh
    assert doc["task"] == "T-1723"
    assert doc["attribution_totals"] == {
        "semantic_ok": 0, "check_pass_template_constant": 50, "name_error": 10,
        "type_error": 0, "parse_error": 0, "checker_timeout": 0, "other": 0,
    }
    assert doc["c3data_cross_check"]["verdict"] == "pass"
    report = (ROOT / "reports" / "C3DATA失败归因_2026-12.md").read_text(encoding="utf-8")
    assert "T-1723" in report and "FAIL" in report
    train_report = (ROOT / "reports" / "C3DATA短解真训_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1723", "C3DATA", "--literal-loss-weight", "1.0",
                  "--copy-loss-weight", "1.0", "--no-loss-mask", "15/60", "51/60",
                  "60/60", "50/60", "4c7b19d93e88d1a9c8cb0b1dca1dfea4e762123d8e33b24a0a7806a68f5d2931"):
        assert token in train_report, token


def test_cli_selftests():
    for script in ("verify_c3data.py", "attr_c3data.py"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--selftest"],
                           cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stderr + r.stdout
        assert "SELFTEST OK T-1723 C3DATA" in r.stdout