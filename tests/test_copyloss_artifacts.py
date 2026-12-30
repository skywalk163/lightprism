# -*- coding: utf-8 -*-
"""T-1701 COPYLOSS 训练/评测/归因产物契约测试（纯 CPU）。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import attr_copyloss  # noqa: E402
import verify_copyloss  # noqa: E402


def test_eval_tool_verifier_and_g2():
    doc = json.loads((ROOT / "reports" / "t1358_copyloss_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    res = verify_copyloss.validate_doc(doc)
    assert doc["task"] == "T-1701"
    assert doc["data"]["sha256"] == verify_copyloss.DATA_SHA
    assert doc["model"]["sha256"] == "621dd35909e822d9a30fe575a205753368a0d1d6d7d8a3b5884ae8dcf1fd766e"
    assert res["L0"]["counts_toward"] == 58 and res["L0"]["truncated"] == 2
    assert res["L1"]["semantic_ok"] == 0 and res["L1"]["check_pass"] == 42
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
    assert cp["L1-05"] == [5, 0] and cp["L1-09"] == [4, 0]
    assert all(sem == 0 for _, sem in cp.values())


def test_attribution_json_and_report():
    doc = json.loads((ROOT / "reports" / "t1358_copyloss_attribution_2026-12.json").read_text(encoding="utf-8"))
    fresh = attr_copyloss.build_attribution(ROOT)
    assert doc == fresh
    assert doc["task"] == "T-1701"
    assert doc["attribution_totals"] == {
        "semantic_ok": 0, "check_pass_template_constant": 42, "name_error": 12,
        "type_error": 4, "parse_error": 1, "checker_timeout": 0, "other": 1,
    }
    report = (ROOT / "reports" / "COPYLOSS失败归因_2026-12.md").read_text(encoding="utf-8")
    assert "T-1701" in report and "FAIL" in report
    train_report = (ROOT / "reports" / "COPYLOSS短解真训_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1701", "COPYLOSS", "--literal-loss-weight", "1.0",
                  "--copy-loss-weight", "5.0", "--no-loss-mask", "15/60", "51/60",
                  "58/60", "42/60", "621dd35909e822d9a30fe575a205753368a0d1d6d7d8a3b5884ae8dcf1fd766e"):
        assert token in train_report, token


def test_cli_selftests():
    for script in ("verify_copyloss.py", "attr_copyloss.py"):
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), "--selftest"],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        )
        assert r.returncode == 0, r.stderr + r.stdout
        assert "SELFTEST OK T-1701 COPYLOSS" in r.stdout