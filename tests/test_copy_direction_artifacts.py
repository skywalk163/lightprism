# -*- coding: utf-8 -*-
"""T-1726 CopyCurriculum 方向产物契约测试（纯 CPU）。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_copyft  # noqa: E402


def test_copyft_eval_g2_pass():
    doc = json.loads((ROOT / "reports" / "t1358_copyft_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    res = verify_copyft.validate_doc(doc)
    assert doc["task"] == "T-1726"
    assert doc["data"]["sha256"] == "eb4fcf4bc82d19d6c0ec3a774b70989cc4a79533ce99c22706b53fde68de94d4"
    assert doc["model"]["sha256"] == "86b4ce3f6e823d698132e77d0d53419300918fcf9b178f909c9178fb428c2170"
    assert res["L0"]["counts_toward"] == 60 and res["L0"]["truncated"] == 0
    assert res["L1"]["semantic_ok"] == 15 and res["L1"]["check_pass"] == 52
    assert res["L1"]["check_timeout"] == 0 and res["L1"]["truncated"] == 0
    assert res["g2"] == {"L0_min": 51, "L1_min": 15, "L0_pass": True, "L1_pass": True, "pass": True}
    sem = {}
    for r in doc["L1_rows"]:
        g = r["id"][:5]
        sem[g] = sem.get(g, 0) + int(bool(r["semantic_ok"]))
    assert sem["L1-01"] == 3 and sem["L1-04"] == 4 and sem["L1-05"] == 3
    assert sem["L1-09"] == 0 and sem["L1-10"] == 5
    assert sum(sem.values()) == 15


def test_direction_summary_and_reports():
    s = json.loads((ROOT / "reports" / "copy_direction_summary_2026-12.json").read_text(encoding="utf-8"))
    assert s["task"] == "T-1726"
    runs = s["runs"]
    assert runs["C3TONLY"]["eval"]["L1_semantic_ok"] == 0
    assert runs["C3TLARGE"]["eval"]["L1_semantic_ok"] == 1
    assert runs["COPYFT"]["eval"]["g2_pass"] is True
    assert runs["COPYFT"]["eval"]["L1_semantic_ok"] == 15
    assert runs["COPYFT"]["loss"]["steps"] == 306
    assert runs["COPYCUR2"]["loss"]["steps"] == 306
    report = (ROOT / "reports" / "CopyCurriculum方向探索_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1726", "COPYFT", "--literal-loss-weight", "1.0",
                  "--copy-loss-weight", "1.0", "--no-loss-mask", "15/60", "51/60",
                  "60/60", "52/60", "86b4ce3f6e823d698132e77d0d53419300918fcf9b178f909c9178fb428c2170"):
        assert token in report, token


def test_scripts_selftest():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_copyft.py"), "--selftest"],
                       cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "SELFTEST OK T-1726 COPYFT" in r.stdout
    for name in ("build_copy_curriculum.py", "probe_copy.py"):
        assert (ROOT / "scripts" / name).is_file()