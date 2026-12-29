# -*- coding: utf-8 -*-
"""T-1487 SYN50 L1 归因脚本与冻结产物测试（纯 CPU）。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "attr_syn50_l1.py"
ATTR_JSON = REPO / "reports" / "t1358_syn50_l1_attribution_2026-12.json"
SYN50_EVAL = REPO / "reports" / "t1358_syn50_g2_eval_2026-12.json"
BASE_ATTR = REPO / "reports" / "t1358_l1_attribution_2026-12.json"


def _load_mod():
    spec = importlib.util.spec_from_file_location("attr_syn50_l1", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_artifacts_exist():
    assert SCRIPT.is_file()
    assert ATTR_JSON.is_file()
    assert SYN50_EVAL.is_file() and BASE_ATTR.is_file()


def test_attribution_validates_and_matches_eval():
    mod = _load_mod()
    doc = _load(ATTR_JSON)
    mod.validate_attribution(doc)
    syn = _load(SYN50_EVAL)
    s = doc["summary"]
    assert s["n"] == 60
    assert s["check_pass"] == syn["summary"]["L1"]["check_pass"] == 45
    assert s["semantic_ok"] == syn["summary"]["L1"]["semantic_ok"] == 0
    assert s["truncated"] == syn["summary"]["L1"]["truncated"] == 15
    assert s["check_timeout"] == syn["summary"]["L1"]["check_timeout"] == 5
    assert s["prompt_missing_operands"] == 15
    assert s["all_classified"] is True


def test_class_counts_exact():
    doc = _load(ATTR_JSON)
    counts = doc["summary"]["class_counts"]
    assert counts["prompt_missing_operands_check_pass"] == 10
    assert counts["prompt_missing_operands_truncated_check_pass"] == 5
    assert counts["answerable_constant_template"] == 30
    assert counts["answerable_truncated_syntax_or_type_error"] == 5
    assert counts["answerable_truncated_timeout"] == 5
    assert counts["answerable_parse_error"] == 2
    assert counts["answerable_type_error"] == 3
    assert sum(v for v in counts.values()) == 60
    assert counts.get("semantic_ok", 0) == 0 and counts.get("empty_code", 0) == 0


def test_family_stats_and_evidence():
    doc = _load(ATTR_JSON)
    fam = doc["summary"]["per_family"]
    assert fam["L1-01"]["check_pass"] == 0 and fam["L1-01"]["truncated"] == 5
    assert fam["L1-02"]["check_pass"] == 5 and fam["L1-02"]["semantic_ok"] == 0
    assert fam["L1-11"]["truncated"] == 5 and fam["L1-11"]["check_timeout"] == 5
    assert fam["L1-12"]["check_pass"] == 5 and fam["L1-12"]["truncated"] == 5
    rows = {r["id"]: r for r in doc["rows"]}
    assert rows["L1-01-01"]["attribution"]["primary_class"] == "answerable_truncated_syntax_or_type_error"
    assert rows["L1-01-01"]["truncated"] is True and rows["L1-01-01"]["tokens"] == 480
    assert rows["L1-11-01"]["attribution"]["primary_class"] == "answerable_truncated_timeout"
    assert "Timeout" in rows["L1-11-01"]["check_error"]
    assert rows["L1-05-04"]["attribution"]["primary_class"] == "answerable_parse_error"
    assert rows["L1-07-01"]["attribution"]["primary_class"] == "answerable_type_error"
    assert "TypeError" in rows["L1-07-01"]["check_error"]
    assert rows["L1-12-01"]["attribution"]["primary_class"] == "prompt_missing_operands_truncated_check_pass"
    assert rows["L1-05-04"]["code"] == '{"files":"RRWATCAL"}'
    assert rows["L1-10-01"]["code"].startswith("设 总 为")


def test_baseline_transitions_and_features():
    doc = _load(ATTR_JSON)
    trans = doc["comparison"]["transitions_base_to_syn50"]
    assert sum(sum(v.values()) for v in trans.values()) == 60
    assert trans["answerable_undefined_identifier"]["answerable_constant_template"] == 8
    assert trans["answerable_constant_template"]["answerable_truncated_timeout"] == 5
    assert trans["prompt_missing_operands_error"]["prompt_missing_operands_truncated_check_pass"] == 5
    d = doc["comparison"]["delta_syn50_minus_base"]
    assert d["L1_semantic_ok"] == 0
    assert d["L1_truncated"] == 13
    assert d["L1_check_pass"] == 1
    f = doc["features"]
    assert f["syn50_l1_code_construct_rows"]["段落"] == 0
    assert f["syn50_l1_code_construct_rows"]["遍历"] == 0
    assert f["short_pool_evidence"]["n_unique"] == 3960
    assert f["short_pool_evidence"]["contains"]["段落"] == 0
    assert f["short_pool_evidence"]["contains"]["遍历"] == 0
    assert f["long_pool_evidence"]["rows"] == 26494
    assert f["long_pool_evidence"]["contains"]["段落"] == 4137
    assert f["long_pool_evidence"]["contains"]["遍历"] == 26235


def test_classifier_synthetic_cases():
    mod = _load_mod()
    base = {"id": "L1-00-01", "prompt": "", "code": "打印 1", "check_pass": True,
            "semantic_ok": False, "truncated": False, "empty_code": False,
            "check_stdout": "1\n", "expect": "2\n", "check_error": ""}
    cases = [
        ({**base, "prompt": "三行数据分别求和"}, "prompt_missing_operands_check_pass"),
        ({**base, "prompt": "三行数据分别求和", "truncated": True},
         "prompt_missing_operands_truncated_check_pass"),
        ({**base, "prompt": "对列表 [1, 2] 求和"}, "answerable_constant_template"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False, "truncated": True,
          "check_error": "TypeError: bad"}, "answerable_truncated_syntax_or_type_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False, "truncated": True,
          "check_error": "_Timeout: checker exceeded 10s"}, "answerable_truncated_timeout"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False,
          "check_error": "ParseError: bad"}, "answerable_parse_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False,
          "check_error": "TypeError: bad"}, "answerable_type_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "code": " ", "empty_code": True,
          "check_pass": False}, "empty_code"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "semantic_ok": True,
          "check_stdout": "2\n", "expect": "2\n"}, "semantic_ok"),
    ]
    for row, want in cases:
        assert mod.classify_row(row)["primary_class"] == want


def test_selftest_entry(capsys):
    mod = _load_mod()
    mod.selftest(REPO)
    out = capsys.readouterr().out
    assert "SELFTEST OK T-1487" in out
    assert "check_pass=45 semantic_ok=0 truncated=15 timeout=5" in out