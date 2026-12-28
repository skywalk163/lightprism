# -*- coding: utf-8 -*-
"""T-1358：短解混入 Stage B 数据工厂的单元测试（纯 CPU）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_synth_short_stageb.py"
assert SCRIPT.is_file()
_spec = importlib.util.spec_from_file_location("build_synth_short_stageb", SCRIPT)
assert _spec and _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_t1357_samples_have_real_evidence():
    doc = json.loads((REPO / "reports" / "short_solutions_summary_2026-12.json").read_text(encoding="utf-8"))
    assert doc["unique"] >= 800
    assert doc["gates"]["pollution_zero"]["pass"]
    assert all(s["evidence"]["ok"] for s in doc["samples"])
    assert all(s["code_tokens"] <= mod.SHORT_MAX_TOKENS for s in doc["samples"])


def test_to_stage_b_row_matches_training_renderer():
    sys_path = str(REPO / "src")
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from lightprism.demo.train_demo import load_demo_vocab, render_translation_sequence
    encode = load_demo_vocab(REPO / mod.DEFAULT_VOCAB).encode
    sample = {"sample_id": "T1357-00001", "family": "数值相加", "task": "把 67 加到 29 上并输出结果",
              "code": "设 计 为 29\n计 为 计 加 67\n打印 计\n", "expected_stdout": "96\n",
              "evidence": {"ok": True, "backend": "InProcChecker"}}
    row = mod.to_stage_b_row(sample, encode)
    assert row["kind"] == "light_only" and row["light_check"]["ok"] is True
    assert row["sequence_marked"] == render_translation_sequence(row, prompt_style="task")
    assert "<FORMAT>" not in row["sequence_marked"]
    assert "<TASK>把 67 加到 29 上并输出结果</TASK>" in row["sequence_marked"]
    assert "<V:PASS>" in row["sequence_marked"]


def test_fingerprint_helpers():
    assert mod.ast_hash_of("设 甲 为 21\n打印 甲\n") == mod.ast_hash_of("设 甲 为 21 打印 甲")
    assert len(mod.ast_hash_of("设 甲 为 21\n打印 甲\n")) == 16
    idx = mod.load_eval_index(REPO / "data" / "eval" / "ladder" / "fingerprints.json")
    assert len(idx["ast_hashes"]) == 220 and len(idx["all_grams"]) > 100


def test_selftest_deterministic_and_within_gates():
    assert mod.selftest() == 0


def test_constants():
    assert mod.SHORT_MAX_TOKENS == 480
    assert mod.MAX_REPEAT == 30
    assert mod.MAX_FAMILY_SHARE == 0.35
