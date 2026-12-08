# -*- coding: utf-8 -*-
"""T-0709：收尾长度先验审计脚本的单元测试（不需要 GPU / checkpoint）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "audit_code_len.py"

if not _SCRIPT.exists():  # pragma: no cover
    pytest.skip(f"缺少审计脚本：{_SCRIPT}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("audit_code_len", _SCRIPT)
assert _spec and _spec.loader
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


# ---- 分位数与占比 --------------------------------------------------------
def test_length_stats_percentiles():
    s = audit.length_stats([10, 20, 30, 40, 50])
    assert s["n"] == 5
    assert s["p50"] == 30.0
    assert s["p10"] == pytest.approx(14.0)
    assert s["p90"] == pytest.approx(46.0)
    assert s["max"] == 50


def test_length_stats_empty():
    s = audit.length_stats([])
    assert s["n"] == 0 and s["p50"] is None and s["mean"] is None


def test_share_over():
    assert audit.share_over([1, 100, 101], 100) == pytest.approx(1 / 3, abs=1e-4)
    assert audit.share_over([], 10) is None


# ---- 字段兼容与渲染 ------------------------------------------------------
def test_code_and_instruction_field_fallbacks():
    assert audit.code_of({"light": "a"}) == "a"
    assert audit.code_of({"code": "b"}) == "b"
    assert audit.code_of({"light": "  ", "code": " c "}) == "c"
    assert audit.code_of({}) == ""
    assert audit.instruction_of({"instruction": "i"}) == "i"
    assert audit.instruction_of({"task": "t"}) == "t"
    assert audit.instruction_of({"prompt": "p"}) == "p"
    assert audit.instruction_of({}) == ""


def test_render_seq_matches_training_format():
    seq = audit.render_seq({"instruction": "T", "light": "X"})
    assert seq == ("<FORMAT>code</FORMAT>\n<TASK>T</TASK>\n"
                   "<CODE>\nX\n</CODE>\n<V:PASS>\n")


# ---- 审计主流程（用 char 级 encode 替身，长度可控） --------------------
def _write(tmp_path: Path, rows) -> Path:
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                 encoding="utf-8")
    return p


def test_audit_jsonl_counts_and_thresholds(tmp_path):
    rows = [
        {"instruction": "a", "light": "x" * 10},
        {"instruction": "b", "light": "y" * 600},
        {"instruction": "c", "light": ""},
        {"instruction": "d", "light": "z" * 100},
    ]
    p = _write(tmp_path, rows)
    out = audit.audit_jsonl(p, lambda s: list(s), thresholds=(100, 480))
    assert out["rows_scanned"] == 4
    assert out["rows_with_code"] == 3
    assert out["rows_without_code"] == 1
    assert out["code_row_share"] == 0.75
    assert out["code_tokens"]["max"] == 600
    # 空行不进长度分布：600 > 480，占 1/3
    assert out["code_over"]["480"] == pytest.approx(1 / 3, abs=1e-4)
    # 600 > 100；100 本身不大于 100
    assert out["code_over"]["100"] == pytest.approx(1 / 3, abs=1e-4)
    assert out["seq_tokens"]["p50"] > out["code_tokens"]["p50"]


def test_audit_jsonl_limit(tmp_path):
    rows = [{"instruction": str(i), "light": "x" * i} for i in range(1, 11)]
    p = _write(tmp_path, rows)
    out = audit.audit_jsonl(p, lambda s: list(s), limit=3)
    assert out["rows_scanned"] == 3


def test_audit_jsonl_skips_bad_lines(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"instruction":"a","light":"xx"}\nnot json\n\n'
                 '{"instruction":"b","light":"yyy"}\n', encoding="utf-8")
    out = audit.audit_jsonl(p, lambda s: list(s))
    assert out["rows_scanned"] == 2


# ---- 评测侧 --------------------------------------------------------------
def test_audit_ladder_reads_reference(tmp_path):
    p = tmp_path / "L0.json"
    p.write_text(json.dumps([
        {"id": "x", "reference": "打印 1\n"},
        {"id": "y", "reference": "a" * 500},
        {"id": "z", "reference": ""},
    ], ensure_ascii=False), encoding="utf-8")
    out = audit.audit_ladder(p, lambda s: list(s), thresholds=(480,))
    assert out["n_tasks"] == 3
    assert out["empty_reference"] == 1
    assert out["reference_tokens"]["max"] == 500
    assert out["reference_over"]["480"] == pytest.approx(1 / 3, abs=1e-4)


# ---- 结论提示 ------------------------------------------------------------
def test_summarize_audit_length_prior():
    s = audit.summarize_audit({"code_tokens": {"p50": 700.0},
                               "code_over": {"480": 0.62}},
                              {"reference_tokens": {"p50": 40.0}})
    assert s["ratio_train_over_ladder"] == 17.5
    assert s["train_code_share_over_budget_pct"] == 62.0
    assert s["verdict_hint"] == "长度先验成立"


def test_summarize_audit_not_length_prior():
    s = audit.summarize_audit({"code_tokens": {"p50": 120.0},
                               "code_over": {"480": 0.0}},
                              {"reference_tokens": {"p50": 40.0}})
    assert s["verdict_hint"] == "长度先验不足以解释"


def test_summarize_audit_boundary_and_missing():
    s = audit.summarize_audit({"code_tokens": {"p50": 400.0},
                               "code_over": {"480": 0.3}},
                              {"reference_tokens": {"p50": 40.0}})
    assert s["verdict_hint"] == "边界情形"
    s2 = audit.summarize_audit({"code_tokens": {"p50": None},
                                "code_over": {}},
                               {"reference_tokens": {"p50": None}})
    assert s2["ratio_train_over_ladder"] is None


# ---- 入口 ----------------------------------------------------------------
def test_selftest_entry_runs():
    assert audit.selftest() == 0
