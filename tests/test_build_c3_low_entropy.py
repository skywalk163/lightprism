# -*- coding: utf-8 -*-
"""T-1721 C3 低命名熵多骨架数据审计契约测试（纯 CPU）。"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_c3_low_entropy as b  # noqa: E402


def test_generators_low_entropy_and_operand_alignment():
    for key in ("F01", "F07", "F04", "F11"):
        names = set()
        skeletons = set()
        for variant in range(8):
            task, code, expected, meta = b.GENERATORS[key](random.Random(900 + variant), variant)
            assert b.operand_alignment_ok(key, task, code, meta), (key, variant)
            names.add(tuple(meta["names"]))
            skeletons.add(meta["skeleton"])
        assert len(names) == 1, f"{key} names should be fixed"
        assert len(skeletons) >= 4, (key, skeletons)
    # F11 8 skeletons all print five lines with same expected for same N
    exps = set()
    for v in range(8):
        t, c, e, m = b.GENERATORS["F11"](random.Random(123 + v), v)
        exps.add((m["operands"]["range"][1], e))
        assert "乘 2" in c or "加 累加和" in c or "加 次数" in c
    # fixed names across different samples of same family
    t1, c1, e1, m1 = b.gen_f07(random.Random(1), 0)
    t2, c2, e2, m2 = b.gen_f07(random.Random(2), 2)
    assert m1["names"] == m2["names"]
    assert "定级" not in c1 and "评级" in c1


def test_audit_json_and_selftest():
    audit = json.loads((ROOT / "reports" / "c3_low_entropy_audit_2026-12.json").read_text(encoding="utf-8"))
    out = b.validate_audit(audit)
    assert audit["task"] == "T-1721" and audit["verdict"] == "pass"
    assert out["sha256"] == "eb4fcf4bc82d19d6c0ec3a774b70989cc4a79533ce99c22706b53fde68de94d4"
    assert out["rows"] == 35325 and out["changed_rows"] == 5887 and out["unchanged_rows"] == 29438
    rf = audit["repaired_families"]
    assert {k: v["name_profiles"] for k, v in rf.items()} == {k: 1 for k in rf}
    assert rf["F11"]["skeleton_variants"] == 8
    for k in ("F01", "F07", "F04"):
        assert rf[k]["skeleton_variants"] == 4
    assert all(v["verify_pass"] == 330 and v["operand_alignment_ok"] == 330 for v in rf.values())
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_c3_low_entropy.py"), "--selftest"],
                       cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "SELFTEST OK T-1721 C3DATA" in r.stdout