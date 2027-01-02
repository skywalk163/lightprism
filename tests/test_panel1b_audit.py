#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1882 panel1b 零决策审计：静态证据、受控对比统计与报告字段校验。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MOD_PATH = REPO / "scripts" / "audit_panel1b.py"


def _load():
    spec = importlib.util.spec_from_file_location("audit_panel1b", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load()


def test_static_audit_evidence_and_categories():
    doc = MOD.static_audit(REPO)
    assert doc["task"] == "T-1882"
    assert doc["measurement_status"] == "not_run_static_only"
    sf = doc["static_findings"]
    assert sf["panel1b_entry"]["decoding"]["max_new_tokens"] == 480
    assert sf["panel1b_entry"]["decoding"]["constrain_structure"] is True
    assert sf["panel1b_entry"]["decoding"]["force_structure"] is True
    assert sf["l1_prompt_audit"]["n_tasks"] == 60
    assert sf["l1_prompt_audit"]["prompts_with_decision_instruction"] == 0
    assert sf["l1_prompt_audit"]["prompts_with_literal_decision_token"] == 0
    assert sf["constrain_state_machine_audit"]["after_task_allows_decisions_and_code"] is True
    assert sf["training_template_audit"]["decision_sequence_uses_task_then_newline_then_decision"] is True
    assert sf["training_template_audit"]["pair_sequence_uses_task_then_decisions_then_code"] is True
    cats = {c["category"]: c["status"] for c in doc["root_cause_categories"]}
    assert cats["prompt_not_requesting_decisions"] == "static_confirmed"
    assert cats["generation_constraint_does_not_force_decision_first"] == "static_confirmed"
    assert cats["training_missing_or_distribution_mismatch"] == "hypothesis_requires_measurement"
    assert cats["probability_low_at_first_allowed_token"] == "hypothesis_requires_measurement"
    assert doc["conclusion"]["primary_root_cause"]
    assert doc["conclusion"]["not_claimed"]
    assert len(doc["fix_recommendations"]) >= 3
    assert doc["sources"]["L1.json"]["sha256"] == MOD.EXPECTED_L1_SHA256
    assert doc["sources"]["decisions_probe_balanced.jsonl"]["sha256"] == MOD.EXPECTED_DECISIONS_PROBE_SHA256


def test_baseline_existing_measurement_is_not_recast():
    doc = MOD.static_audit(REPO)
    bm = doc["baseline_existing_measurement"]
    assert bm is not None
    assert bm["n"] == 30
    assert bm["decision_token_count"] == 0
    assert bm["decision_density_pooled"] == 0.0
    assert doc["measurement"] is None
    assert "not_run_static_only" in doc["measurement_status"]


class _Tok:
    def kind_of(self, tid):
        return "decision" if tid == 11 else "text"

    def _text_of(self, tid):
        return "<D:EDIT=PATCH>"

    def decode_tokens(self, ids):
        return ["x" for _ in ids]


class _Core:
    tokenizer = _Tok()


class _FakeGen:
    core = _Core()

    def generate(self, prompt, max_new_tokens=480):
        if "请先输出至少一条决策 token" in prompt:
            return {"ids": [11, 12, 13], "text": "<CODE>\nv2 = 1\n</CODE>\n<V:PASS>",
                    "structure_ok": True, "truncated": False}
        return {"ids": [21, 22, 23, 24], "text": "<CODE>\nv2 = 1\n</CODE>\n<V:ERR=CHECKER_FAIL>",
                "structure_ok": True, "truncated": False}


def test_run_probe_comparison_counts_and_hit_rate():
    tasks = [{"id": f"t{i}", "prompt": "求和并打印"} for i in range(4)]
    m = MOD.run_probe_comparison(_FakeGen(), tasks, n=3)
    assert m["status"] == "measured"
    assert m["protocol"]["n"] == 3
    raw = m["summary"]["raw"]
    exp = m["summary"]["explicit_decision_instruction"]
    assert raw["decision_token_count"] == 0 and raw["tasks_with_decision_tokens"] == 0
    assert raw["decision_token_hit_rate"] == 0.0
    assert "no_decision_token" in raw["failure_reason_counts"]
    assert exp["tasks_with_decision_tokens"] == 0  # fake 文本没有 <D:...>，不伪造命中
    # 首 token 由 tokenizer.kind_of 解析
    assert raw["first_generated_token_counts"] == {"text:x": 3}
    assert len(m["rows"]) == 6


def test_markdown_blocked_and_schema_required_fields(tmp_path):
    doc = MOD.static_audit(REPO)
    md = MOD.render_markdown(doc)
    assert "blocked / 未测量" in md
    assert "prompt_not_requesting_decisions" in md
    assert "不伪造数字" in md
    out = MOD.main(["--write", "--out-json", str(tmp_path / "a.json"),
                    "--out-md", str(tmp_path / "a.md")])
    assert out == 0
    saved = json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    for key in ("conclusion", "static_findings", "root_cause_categories",
                "fix_recommendations", "measurement_status"):
        assert key in saved
    # 审计脚本只写报告文件，不修改 data/eval/* 或 checker/G2 阈值文件
    src = MOD_PATH.read_text(encoding="utf-8")
    assert "data/eval" not in src.split("def main")[1] if "def main" in src else True
    assert "run_diag_c500.py" in src and "InProcChecker" not in src.split("def main")[1]
