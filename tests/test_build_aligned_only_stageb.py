# -*- coding: utf-8 -*-
"""T-1541 ALIGN100 全对齐短解数据审计测试（纯 CPU，零训练）。"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_aligned_only_stageb.py"
AUDIT = REPO / "reports" / "align100_data_merge_audit_2026-12.json"
REPORT = REPO / "reports" / "ALIGN100数据构建审计_2026-12.md"
SIMPLE = REPO / "reports" / "short_solutions_summary_2026-12.json"
MULTI = REPO / "reports" / "compositional_short_solutions_summary_2026-12.json"


def _mod():
    spec = importlib.util.spec_from_file_location("build_aligned_only_stageb", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m)
    return m


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_artifacts_exist():
    assert SCRIPT.is_file()
    assert AUDIT.is_file()
    assert REPORT.is_file() and REPORT.stat().st_size > 800
    assert SIMPLE.is_file() and MULTI.is_file()


def test_audit_validates_and_counts():
    m = _mod()
    doc = _load(AUDIT)
    o = m.validate_audit(doc, REPO)
    assert o["rows"] == 35325 and o["short_rows"] == 35325 and o["long_rows"] == 0
    assert o["short_share"] == 1.0
    assert o["simple_rows"] == 17662 and o["multi_rows"] == 17663
    assert o["unique_short_used"] == 7920 and o["max_reuse"] == 5 and o["min_reuse"] == 4
    assert o["reuse_distribution"] == {"4": 4275, "5": 3645}
    assert o["max_family_count"] == 1472 and o["min_family_count"] == 1471
    assert sum(o["family_counts_short"].values()) == 35325
    assert len(o["family_counts_short"]) == 24
    assert all(v in (1471, 1472) for v in o["family_counts_short"].values())
    assert o["short_tokens"]["max"] <= 480


def test_sources_and_fingerprint():
    doc = _load(AUDIT)
    src = doc["sources"]
    assert src["simple_summary"]["sha256"] == _mod().old.sha256_file(SIMPLE)
    assert src["multi_summary"]["sha256"] == _mod().old.sha256_file(MULTI)
    assert src["decisions"]["rows"] == 241 and src["decisions"]["sha256"] == "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668"
    assert doc["fingerprint"] == {"eval_items": 220, "ast_hit_samples": 0, "5gram_hit_samples": 0, "max_eval_overlap": 0.0}
    assert doc["pools"] == {"simple_unique": 3960, "multi_unique": 3960, "total_unique": 7920, "simple_multi_code_intersection": 0}


def test_gates_all_pass_and_notes():
    doc = _load(AUDIT)
    assert doc["verdict"] == "pass"
    assert all(g["pass"] is True for g in doc["gates"].values())
    notes = doc["notes"]
    assert "single_variable_align100" in notes
    assert "100%" in notes["single_variable_align100"] and "26,494" in notes["single_variable_align100"]
    assert "reuse_distribution" in notes and "35,325=4*7,920+3,645" in notes["reuse_distribution"]


def test_tamper_rejected():
    m = _mod()
    doc = _load(AUDIT)
    for mutate in (
        lambda d: d["output"].__setitem__("long_rows", 1),
        lambda d: d["output"].__setitem__("short_rows", 35000),
        lambda d: d["output"].__setitem__("max_reuse", 6),
        lambda d: d["output"]["family_counts_short"].__setitem__("数值相加", 1400),
        lambda d: d["fingerprint"].__setitem__("ast_hit_samples", 1),
        lambda d: d["gates"]["long_rows_0"].__setitem__("pass", False),
    ):
        bad = copy.deepcopy(doc)
        mutate(bad)
        try:
            m.validate_audit(bad, REPO)
        except AssertionError:
            pass
        else:
            raise AssertionError("篡改审计 JSON 未被发现")


def test_mini_selection_deterministic():
    m = _mod()
    simple = _load(SIMPLE); multi = _load(MULTI)
    mini_s = []
    for fam in sorted({s["family"] for s in simple["samples"]}):
        mini_s += [{k: v for k, v in s.items() if k != "code_tokens"}
                   for s in [x for x in simple["samples"] if x["family"] == fam][:2]]
    mini_m = []
    for fam in sorted({s["family"] for s in multi["samples"]}):
        mini_m += [{k: v for k, v in s.items() if k != "code_tokens"}
                   for s in [x for x in multi["samples"] if x["family"] == fam][:2]]
    a = m.aligned_lines(mini_s, mini_m, m.DEFAULT_SEED, m._mini_encode, m._mini_render)
    b = m.aligned_lines(mini_s, mini_m, m.DEFAULT_SEED, m._mini_encode, m._mini_render)
    assert a["lines"] == b["lines"] and len(a["lines"]) == 35325
    assert a["selection"]["chosen"] == 35325 and a["selection"]["unique_used"] == 48
    assert set(a["selection"]["family_counts"].values()) == {1471, 1472}
    rows = [json.loads(x) for x in a["lines"][:4]]
    assert all(r["kind"] == "light_only" and r["light_check"]["ok"] is True for r in rows)
    assert all(r["source"] in (m.SIMPLE_SOURCE, m.MULTI_SOURCE) for r in rows)
    assert all(r["sequence_marked"].startswith("<TASK>") and "</CODE>" in r["sequence_marked"] for r in rows)


def test_selftest_entry(capsys):
    m = _mod()
    out = m.selftest(REPO)
    text = capsys.readouterr().out
    assert "SELFTEST OK T-1541 ALIGN100" in text
    assert "long=0" in text
    assert out["rows"] == 35325 and out["short_rows"] == 35325


def test_report_has_required_evidence():
    text = REPORT.read_text(encoding="utf-8")
    for token in ("T-1541", "ALIGN100", "35,325", "7,920", "1,471", "1,472", "26,494", "5.74%", "100%", "0.18%"):
        assert token in text, f"报告缺少 {token}"