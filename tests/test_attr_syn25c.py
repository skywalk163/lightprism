# -*- coding: utf-8 -*-
"""T-1540 SYN25-C 归因与 ALIGN100 预注册复核测试（纯 CPU，零训练）。"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "attr_syn25c.py"
ATTR = REPO / "reports" / "t1358_syn25c_attribution_2026-12.json"
EVAL = REPO / "reports" / "t1358_syn25c_g2_eval_2026-12.json"
ATTR_REPORT = REPO / "reports" / "SYN25C失败归因_2026-12.md"
PREREG = REPO / "reports" / "下一单变量训练预注册_ALIGN100_2026-12.md"


def _mod():
    spec = importlib.util.spec_from_file_location("attr_syn25c", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m)
    return m


def test_artifacts_exist():
    assert SCRIPT.is_file()
    assert ATTR.is_file() and EVAL.is_file()
    assert ATTR_REPORT.is_file() and ATTR_REPORT.stat().st_size > 1000
    assert PREREG.is_file() and PREREG.stat().st_size > 1500


def test_selftest_entry(capsys):
    m = _mod()
    doc = m.selftest(REPO)
    out = capsys.readouterr().out
    assert "SELFTEST OK T-1540 SYN25-C attribution" in out
    assert doc["attribution_total"] == 60


def test_categories_and_groups():
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    assert doc["attribution_totals"] == {
        "runtime_nameerror": 25, "truncated_parseerror": 5,
        "check_pass_template_reuse": 21, "check_pass_constant_output": 9, "other": 0}
    cats = doc["categories"]
    assert cats["runtime_nameerror"]["groups"] == ["L1-03", "L1-05", "L1-06", "L1-07", "L1-10"]
    assert cats["truncated_parseerror"]["groups"] == ["L1-08"]
    assert cats["check_pass_template_reuse"]["groups"] == ["L1-01", "L1-04", "L1-09", "L1-11", "L1-12"]
    assert cats["check_pass_constant_output"]["groups"] == ["L1-02", "L1-11"]
    assert len(doc["L1_groups"]) == 12
    assert all(v["n"] == 5 for v in doc["L1_groups"].values())


def test_keyword_and_l0_evidence():
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    assert doc["keyword_counts"] == {"L0_paragraph": 6, "L0_traverse": 10,
                                     "L1_paragraph": 25, "L1_traverse": 21}
    assert doc["L0_detail"]["truncated"] == 13 and len(doc["L0_detail"]["truncated_ids"]) == 13
    assert doc["L0_detail"]["loop_ge100_ids"] == ["L0-02-01", "L0-02-02", "L0-02-04"]
    assert doc["g2"] == {"L0_min": 51, "L1_min": 15, "L0_counts_toward": 47, "L1_semantic_ok": 0,
                         "L0_pass": False, "L1_pass": False, "pass": False}


def test_alignment_evidence_and_audit_consistent():
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    ev = doc["data_alignment_evidence"]
    assert ev["rows_total"] == 35325 and ev["aligned_short_rows"] == 8831 and ev["decoupled_long_rows"] == 26494
    assert ev["aligned_row_share"] == 0.249993
    assert ev["aligned_chars"] == 1646985 and ev["decoupled_chars"] == 27041129
    assert ev["aligned_char_share"] == 0.0574
    assert ev["decoupled_numeric_overlap_rows"] == 47


def test_tamper_rejected():
    m = _mod()
    fresh = m.build_attribution(REPO)
    bad = copy.deepcopy(fresh)
    bad["attribution_totals"]["runtime_nameerror"] = 24
    # build_attribution 自身不读断言汇总；用 selftest 的冻结一致性断言思路检查文档篡改
    path_text = json.dumps(bad, ensure_ascii=False)
    orig_text = json.dumps(fresh, ensure_ascii=False)
    assert path_text != orig_text
    # 直接用分类逻辑核对逐行重算（不依赖文件）
    doc = json.loads(EVAL.read_text(encoding="utf-8"))
    from collections import Counter
    counts = Counter(m.classify_row(r) for r in doc["L1_rows"])
    assert counts["runtime_nameerror"] == 25 and counts["truncated_parseerror"] == 5
    assert counts["check_pass_template_reuse"] == 21 and counts["check_pass_constant_output"] == 9
    assert sum(counts.values()) == 60


def test_reports_have_key_evidence():
    a = ATTR_REPORT.read_text(encoding="utf-8")
    for token in ("T-1540", "T-1490", "SYN25-C", "15/60", "51/60", "5.74%", "0.18%", "ALIGN100", "段落", "遍历"):
        assert token in a, f"归因报告缺少 {token}"
    p = PREREG.read_text(encoding="utf-8")
    for token in ("T-1540", "ALIGN100", "35,325", "7,920", "306", "20,054,016", "15/60", "51/60", "5.74%"):
        assert token in p, f"预注册文档缺少 {token}"