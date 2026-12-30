# -*- coding: utf-8 -*-
"""T-1545 PROMPTLOSS 归因与 STEPS612 预注册复核测试（纯 CPU，零训练）。"""
from __future__ import annotations

import collections
import copy
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "attr_promptloss.py"
ATTR = REPO / "reports" / "t1358_promptloss_attribution_2026-12.json"
EVAL = REPO / "reports" / "t1358_promptloss_g2_eval_2026-12.json"
ATTR_REPORT = REPO / "reports" / "PROMPTLOSS失败归因_2026-12.md"
PREREG = REPO / "reports" / "下一单变量训练预注册_STEPS612_2026-12.md"


def _mod():
    spec = importlib.util.spec_from_file_location("attr_promptloss", SCRIPT)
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
    assert "SELFTEST OK T-1545 PROMPTLOSS attribution" in out
    assert doc["attribution_total"] == 60


def test_categories_and_groups():
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    assert doc["attribution_totals"] == {
        "check_pass_template_constant": 45, "name_error": 9, "type_error": 4,
        "parse_error": 1, "checker_timeout": 1, "other": 0}
    cats = doc["categories"]
    assert cats["checker_timeout"]["groups"] == ["L1-05"]
    assert cats["parse_error"]["groups"] == ["L1-04"]
    assert cats["type_error"]["groups"] == ["L1-11"]
    assert cats["name_error"]["groups"] == ["L1-05", "L1-07"]
    assert len(doc["L1_groups"]) == 12 and all(v["n"] == 5 for v in doc["L1_groups"].values())
    assert doc["L1_groups"]["L1-08"]["check_pass"] == 5
    assert any("92" in v and "后者大" in v and "184" in v and "368" in v
               for v in doc["L1_groups"]["L1-08"]["stdout_variants"])


def test_l0_l1_and_keyword_evidence():
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    assert doc["L0_detail"]["counts_toward"] == 57 and doc["L0_detail"]["truncated"] == 3
    assert doc["L0_detail"]["truncated_ids"] == ["L0-08-03", "L0-08-04", "L0-08-05"]
    assert doc["L0_detail"]["loop_ge100_ids"] == []
    assert doc["L1_detail"]["semantic_ok"] == 0 and doc["L1_detail"]["check_pass"] == 45
    assert doc["L1_detail"]["check_timeout"] == 1 and doc["L1_detail"]["truncated"] == 0
    assert doc["keyword_counts"] == {"L0_paragraph": 5, "L0_traverse": 0,
                                     "L1_paragraph": 13, "L1_traverse": 18}
    assert doc["g2"] == {"L0_min": 51, "L1_min": 15, "L0_counts_toward": 57, "L1_semantic_ok": 0,
                         "L0_pass": True, "L1_pass": False, "pass": False}


def test_training_evidence():
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    tr = doc["training_evidence"]
    assert tr["steps"] == 306 and tr["tokens"] == 20054016 and tr["loss_mask"] is False
    assert tr["flag"] == "--no-loss-mask"
    assert tr["loss_step_3664"] == 3.34971 and tr["loss_step_3969"] == 0.21925
    assert tr["loss_last50_mean"] == 0.25037 and tr["loss_last_code"] == 0.19057
    assert tr["sample_tokens"] == 5394328 and tr["train_blocks"] == 5267 and tr["approx_epochs"] == 3.72


def test_recompute_matches_eval():
    m = _mod()
    doc = json.loads(EVAL.read_text(encoding="utf-8"))
    counts = collections.Counter(m.classify_row(r) for r in doc["L1_rows"])
    assert counts == {"check_pass_template_constant": 45, "name_error": 9,
                      "type_error": 4, "parse_error": 1, "checker_timeout": 1}
    fresh = m.build_attribution(REPO)
    bad = copy.deepcopy(fresh); bad["attribution_totals"]["name_error"] = 8
    assert json.dumps(bad, ensure_ascii=False) != json.dumps(fresh, ensure_ascii=False)


def test_reports_have_key_evidence():
    a = ATTR_REPORT.read_text(encoding="utf-8")
    for token in ("T-1545", "T-1544", "PROMPTLOSS", "57/60", "0/60", "15/60", "51/60", "STEPS612",
                  "段落", "遍历", "后者大", "后大", "3.72"):
        assert token in a, f"归因报告缺少 {token}"
    p = PREREG.read_text(encoding="utf-8")
    for token in ("T-1545", "STEPS612", "612", "4275", "40,108,032", "--no-loss-mask",
                  "cbfb853a", "15/60", "51/60", "段落", "遍历"):
        assert token in p, f"预注册缺少 {token}"