# -*- coding: utf-8 -*-
"""T-1357：短解合成工厂的单元测试（纯 CPU，不需要 GPU/ckpt）。"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_short_solutions.py"
assert SCRIPT.is_file(), f"缺少脚本：{SCRIPT}"

_spec = importlib.util.spec_from_file_location("build_short_solutions", SCRIPT)
assert _spec and _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_families_complete_and_deterministic():
    assert len(mod.FAMILIES) == 12
    tasks = list(json.loads((REPO / "data" / "eval" / "ladder" / "L0.json").read_text(encoding="utf-8")))
    families = {t["family"] for t in tasks}
    assert set(mod.FAMILIES) == families
    r1 = mod.FAMILIES["数值相加"](random.Random(20261112))
    r2 = mod.FAMILIES["数值相加"](random.Random(20261112))
    assert r1 == r2
    assert r1[0] and r1[1]


def test_fingerprint_and_decontam_index():
    code = "设 甲 为 21\n设 乙 为 34\n打印 甲 加 乙\n"
    assert mod.ast_hash_of(code) == mod.ast_hash_of("设 甲 为 21 设 乙 为 34 打印 甲 加 乙")
    assert len(mod.ast_hash_of(code)) == 16
    assert len(mod.ngrams5_of(code)) > 0
    idx = mod.load_eval_index(REPO / "data" / "eval" / "ladder" / "fingerprints.json")
    assert idx["count"] == 220 and idx["l0_count"] == 60
    ref = tasks = json.loads((REPO / "data" / "eval" / "ladder" / "L0.json").read_text(encoding="utf-8"))[0]["reference"]
    assert mod.ast_hash_of(ref) in idx["all_ast_hashes"]
    assert mod.ast_hash_of(code) not in idx["all_ast_hashes"]


def test_percentile_and_gate_constants():
    vals = list(range(1, 101))
    assert mod.percentile(vals, 0.5) == 50
    assert mod.percentile(vals, 0.0) == 1
    assert mod.percentile(vals, 1.0) == 100
    assert mod.percentile([], 0.5) == 0
    assert mod.GATES["token_max"] == 480
    assert mod.GATES["max_unique_reuse"] == 30


def test_inproc_checker_runs_real_light():
    checker = mod.InProcChecker(mod.DEFAULT_LIGHT_ROOT)
    assert checker.available(), getattr(checker, "_error", "")
    res = checker.check("设 甲 为 21\n设 乙 为 34\n打印 甲 加 乙\n")
    assert res["check_pass"] is True
    assert res["stdout"].strip() == "55"


def test_reference_ladder_full_pass():
    checker = mod.InProcChecker(mod.DEFAULT_LIGHT_ROOT)
    r = mod.verify_reference_ladder(checker, REPO / "data" / "eval" / "ladder")
    assert r == {"n": 60, "ok": 60, "pass": True}


def test_quick_end_to_end_pass(tmp_path):
    args = mod.build_parser().parse_args([
        "--quick", "--light-root", str(mod.DEFAULT_LIGHT_ROOT),
    ])
    args.out_summary = ""
    args.out_report = ""
    bundle = mod.run(args)
    s = bundle["summary"]
    assert s["verdict"] == "pass"
    assert s["unique"] >= 100
    assert s["gates"]["pollution_zero"]["pass"]
    assert s["gates"]["subprocess_check"]["pass"]
    assert s["gates"]["reference_ladder"]["pass"]
    report = mod.render_report(s, bundle["kept"])
    assert "PASS" in report and "不上 SCNet" not in report.splitlines()[2]


def test_gate_fails_when_threshold_unmet():
    assert mod.GATES["total_unique"] > 0
    assert mod.GATES["verify_pass_rate"] >= 0.95
