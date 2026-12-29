# -*- coding: utf-8 -*-
"""T-1485 L1 语义归因脚本与冻结产物测试（纯 CPU）。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "attr_l1_semantic.py"
ATTR_JSON = REPO / "reports" / "t1358_l1_attribution_2026-12.json"
G2_JSON = REPO / "reports" / "t1358_g2_eval_full_2026-12.json"


def _load_mod():
    spec = importlib.util.spec_from_file_location("attr_l1_semantic", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_artifacts_exist():
    assert SCRIPT.is_file()
    assert ATTR_JSON.is_file()
    assert G2_JSON.is_file()


def test_attribution_validates_and_matches_g2():
    mod = _load_mod()
    doc = _load(ATTR_JSON)
    g2 = _load(G2_JSON)
    mod.validate_attribution(doc, g2)
    s = doc["summary"]
    assert s["n"] == 60
    assert s["check_pass"] == 44
    assert s["semantic_ok"] == 0
    assert s["counts_toward"] == 58
    assert s["truncated"] == 2
    assert s["empty_code"] == 0
    assert s["all_classified"] is True
    gc = doc["g2_consistency"]
    assert gc["match_check_pass"] and gc["match_semantic_ok"]
    assert gc["match_counts_toward"] and gc["match_truncated"]


def test_class_counts_sum_and_exact():
    mod = _load_mod()
    doc = _load(ATTR_JSON)
    counts = doc["summary"]["class_counts"]
    assert sum(v for v in counts.values()) == 60
    assert counts["prompt_missing_operands_check_pass"] == 10
    assert counts["prompt_missing_operands_error"] == 5
    assert counts["answerable_constant_template"] == 34
    assert counts["answerable_undefined_identifier"] == 8
    assert counts["answerable_truncated_parse_error"] == 2
    assert counts["answerable_type_error"] == 1
    assert counts.get("answerable_other_error", 0) == 0
    assert counts.get("empty_code", 0) == 0
    assert counts.get("semantic_ok", 0) == 0


def test_every_row_classified_with_evidence_and_raw_fields():
    mod = _load_mod()
    doc = _load(ATTR_JSON)
    rows = doc["rows"]
    assert len(rows) == 60
    assert len({r["id"] for r in rows}) == 60
    required = ("id", "prompt", "code", "check_stdout", "expect", "check_pass",
                "semantic_ok", "truncated", "attribution")
    for r in rows:
        for k in required:
            assert k in r, f"{r.get('id')} 缺字段 {k}"
        a = r["attribution"]
        assert a["primary_class"] in mod.CLASS_ZH
        assert a["primary_class_zh"]
        ev = a["evidence"]
        assert "code_head" in ev and "stdout_head" in ev and "expect_head" in ev
        assert r["semantic_ok"] is False


def test_family_breakdown_and_specific_evidence():
    doc = _load(ATTR_JSON)
    rows = {r["id"]: r for r in doc["rows"]}
    assert rows["L1-01-01"]["check_pass"] is True
    assert rows["L1-01-01"]["check_stdout"] == "23\n132\n"
    assert rows["L1-01-01"]["expect"] == "65\n24\n41\n"
    assert rows["L1-01-01"]["attribution"]["primary_class"] == "answerable_constant_template"
    assert len({rows[f"L1-01-0{i}"]["code"] for i in range(1, 6)}) == 1

    # 题面缺操作数的 15 题（L1-02/06/12）无任何数字
    for fam in ("L1-02", "L1-06", "L1-12"):
        ids = [f"{fam}-0{i}" for i in range(1, 6)]
        assert all(rows[i]["attribution"]["prompt_has_operands"] is False for i in ids)
        assert len({rows[i]["expect"] for i in ids}) == 5, "同题面 5 题 expect 应各不相同"
    assert rows["L1-02-01"]["check_pass"] is True
    assert rows["L1-02-01"]["check_stdout"] == ""
    assert rows["L1-12-01"]["check_pass"] is False
    assert "NameError" in rows["L1-12-01"]["check_error"]

    assert all(rows[f"L1-04-0{i}"]["check_pass"] is False for i in range(1, 6))
    assert all("NameError" in rows[f"L1-04-0{i}"]["check_error"] for i in range(1, 6))
    assert rows["L1-09-01"]["truncated"] is True and rows["L1-09-02"]["truncated"] is True
    assert "ParseError" in rows["L1-09-01"]["check_error"]
    assert rows["L1-05-05"]["attribution"]["primary_class"] == "answerable_type_error"
    assert "TypeError" in rows["L1-05-05"]["check_error"]
    assert rows["L1-09-03"]["attribution"]["primary_class"] == "answerable_undefined_identifier"


def test_classifier_synthetic_cases():
    mod = _load_mod()
    base = {"id": "L1-00-01", "prompt": "", "code": "打印 1", "check_pass": True,
            "semantic_ok": False, "truncated": False, "empty_code": False,
            "check_stdout": "1\n", "expect": "2\n", "check_error": ""}
    cases = [
        ({**base, "prompt": "三行数据分别求和"}, "prompt_missing_operands_check_pass"),
        ({**base, "prompt": "三行数据分别求和", "check_pass": False,
          "check_error": "NameError: name '计' is not defined"}, "prompt_missing_operands_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和"}, "answerable_constant_template"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False,
          "check_error": "NameError: name '步' is not defined"}, "answerable_undefined_identifier"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False, "truncated": True,
          "check_error": "ParseError: bad"}, "answerable_truncated_parse_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False,
          "check_error": "TypeError: bad"}, "answerable_type_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "code": " ", "empty_code": True,
          "check_pass": False}, "empty_code"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "semantic_ok": True,
          "check_stdout": "2\n", "expect": "2\n"}, "semantic_ok"),
    ]
    for row, want in cases:
        assert mod.classify_row(row)["primary_class"] == want
    assert mod.has_prompt_operands("从 6 倒数到 1") is True
    assert mod.has_prompt_operands("三行数据分别求和") is False


def test_selftest_entry(capsys):
    mod = _load_mod()
    mod.selftest(REPO)
    out = capsys.readouterr().out
    assert "SELFTEST OK" in out
    assert "check_pass=44" in out and "semantic_ok=0" in out