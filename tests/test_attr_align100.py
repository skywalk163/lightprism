# -*- coding: utf-8 -*-
"""T-1543 ALIGN100 归因与 PROMPTLOSS 预注册复核测试（纯 CPU，零训练）。"""
from __future__ import annotations

import collections
import copy
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "attr_align100.py"
ATTR = REPO / "reports" / "t1358_align100_attribution_2026-12.json"
EVAL = REPO / "reports" / "t1358_align100_g2_eval_2026-12.json"
ATTR_REPORT = REPO / "reports" / "ALIGN100失败归因_2026-12.md"
PREREG = REPO / "reports" / "下一单变量训练预注册_PROMPTLOSS_2026-12.md"


def _mod():
    spec = importlib.util.spec_from_file_location("attr_align100", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m)
    return m


def test_artifacts_exist():
    assert SCRIPT.is_file() and ATTR.is_file() and EVAL.is_file()
    assert ATTR_REPORT.is_file() and ATTR_REPORT.stat().st_size > 1000
    assert PREREG.is_file() and PREREG.stat().st_size > 1500


def test_selftest_entry(capsys):
    m = _mod()
    doc = m.selftest(REPO)
    out = capsys.readouterr().out
    assert "SELFTEST OK T-1543 ALIGN100 attribution" in out
    assert doc["attribution_total"] == 60


def test_categories_and_groups():
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    assert doc["attribution_totals"] == {
        "check_pass_template_constant": 39, "runtime_parseerror": 5,
        "lexer_error": 5, "type_error": 7, "name_error": 4, "other": 0}
    cats = doc["categories"]
    assert cats["lexer_error"]["groups"] == ["L1-06"]
    assert cats["name_error"]["groups"] == ["L1-07"]
    assert cats["runtime_parseerror"]["groups"] == ["L1-01", "L1-07", "L1-10"]
    assert cats["type_error"]["groups"] == ["L1-05", "L1-10", "L1-11"]
    assert len(doc["L1_groups"]) == 12 and all(v["n"] == 5 for v in doc["L1_groups"].values())


def test_l0_l1_and_keyword_evidence():
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    assert doc["L0_detail"]["counts_toward"] == 60 and doc["L0_detail"]["truncated"] == 0
    assert doc["L0_detail"]["loop_ge100_ids"] == [] and doc["L0_detail"]["empty_code"] == 0
    assert doc["L1_detail"]["semantic_ok"] == 0 and doc["L1_detail"]["check_pass"] == 39
    assert doc["L1_detail"]["truncated"] == 0 and doc["L1_detail"]["check_timeout"] == 0
    assert doc["keyword_counts"] == {"L0_paragraph": 2, "L0_traverse": 0,
                                     "L1_paragraph": 10, "L1_traverse": 18}
    assert doc["g2"] == {"L0_min": 51, "L1_min": 15, "L0_counts_toward": 60, "L1_semantic_ok": 0,
                         "L0_pass": True, "L1_pass": False, "pass": False}


def test_training_evidence():
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    tr = doc["training_evidence"]
    assert tr["steps"] == 306 and tr["tokens"] == 20054016
    assert tr["loss_step_3664"] == 2.56589 and tr["loss_step_3969"] == 0.11985
    assert tr["loss_last50_mean"] == 0.15132
    assert tr["sample_tokens"] == 5394328 and tr["train_blocks"] == 5267
    assert tr["approx_epochs"] == 3.72 and tr["block_draws"] == 19584
    assert tr["sample_counts"] == {"sft": 363, "light_only": 35325, "decision": 241}


def test_recompute_matches_eval():
    m = _mod()
    doc = json.loads(EVAL.read_text(encoding="utf-8"))
    counts = collections.Counter(m.classify_row(r) for r in doc["L1_rows"])
    assert counts == {"check_pass_template_constant": 39, "runtime_parseerror": 5,
                      "lexer_error": 5, "type_error": 7, "name_error": 4}
    fresh = m.build_attribution(REPO)
    bad = copy.deepcopy(fresh)
    bad["attribution_totals"]["type_error"] = 6
    assert json.dumps(bad, ensure_ascii=False) != json.dumps(fresh, ensure_ascii=False)


def test_reports_have_key_evidence():
    a = ATTR_REPORT.read_text(encoding="utf-8")
    for token in ("T-1543", "T-1542", "ALIGN100", "60/60", "0/60", "15/60", "51/60", "PROMPTLOSS", "段落", "遍历", "3.72"):
        assert token in a, f"归因报告缺少 {token}"
    p = PREREG.read_text(encoding="utf-8")
    for token in ("T-1543", "PROMPTLOSS", "--no-loss-mask", "loss_mask", "306", "20,054,016",
                  "cbfb853a", "15/60", "51/60", "段落", "遍历"):
        assert token in p, f"预注册缺少 {token}"