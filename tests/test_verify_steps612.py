# -*- coding: utf-8 -*-
"""T-1546 STEPS612 评测/报告产物复核测试（纯 CPU）。"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "verify_steps612.py"
EVAL = REPO / "reports" / "t1358_steps612_g2_eval_2026-12.json"
REPORT = REPO / "reports" / "STEPS612短解真训_2026-12.md"
TRAIN_LOG = REPO / "reports" / "t1358_steps612_train.log"
DATA_AUDIT = REPO / "reports" / "align100_data_merge_audit_2026-12.json"


def _mod():
    spec = importlib.util.spec_from_file_location("verify_steps612", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m)
    return m


def _doc():
    return json.loads(EVAL.read_text(encoding="utf-8"))


def test_artifacts_exist():
    assert SCRIPT.is_file() and EVAL.is_file()
    assert REPORT.is_file() and REPORT.stat().st_size > 500
    assert TRAIN_LOG.is_file() and TRAIN_LOG.stat().st_size > 100
    assert DATA_AUDIT.is_file()


def test_doc_validates_and_gate_consistent():
    m = _mod()
    doc = _doc()
    res = m.validate_doc(doc)
    assert res["L0"]["n"] == 60 and res["L1"]["n"] == 60
    assert res["g2"]["L0_min"] == 51 and res["g2"]["L1_min"] == 15
    assert res["g2"]["L0_pass"] == (res["L0"]["counts_toward"] >= 51)
    assert res["g2"]["L1_pass"] == (res["L1"]["semantic_ok"] >= 15)
    assert res["g2"]["pass"] == (res["g2"]["L0_pass"] and res["g2"]["L1_pass"])
    for r in doc["L1_rows"]:
        if r["semantic_ok"]:
            assert r["check_pass"] is True
    audit = json.loads(DATA_AUDIT.read_text(encoding="utf-8"))
    assert doc["data"]["sha256"] == audit["output"]["sha256"] == "cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620"
    assert audit["output"]["rows"] == doc["data"]["rows"] == 35325


def test_summary_tamper_rejected():
    m = _mod()
    bad = copy.deepcopy(_doc())
    bad["summary"]["L1"]["semantic_ok"] = bad["summary"]["L1"]["semantic_ok"] + 1
    try:
        m.validate_doc(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("篡改 summary 未被发现")


def test_gate_tamper_rejected():
    m = _mod()
    bad = copy.deepcopy(_doc())
    bad["g2"]["L1_pass"] = not bad["g2"]["L1_pass"]
    try:
        m.validate_doc(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("篡改 g2 判定未被发现")


def test_row_count_tamper_rejected():
    m = _mod()
    bad = copy.deepcopy(_doc())
    bad["L1_rows"] = bad["L1_rows"][:59]
    bad["summary"]["L1"]["n"] = 59
    try:
        m.validate_doc(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("L1 缺行未被发现")


def test_data_sha_tamper_rejected():
    m = _mod()
    bad = copy.deepcopy(_doc())
    bad["data"]["sha256"] = "0" * 64
    try:
        m.validate_doc(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("篡改 data sha 未被发现")


def test_report_and_log_evidence():
    text = REPORT.read_text(encoding="utf-8")
    for token in ("T-1546", "STEPS612", "--no-loss-mask", "--steps 4275", "15/60", "51/60", "段落", "遍历"):
        assert token in text
    log = TRAIN_LOG.read_text(encoding="utf-8", errors="ignore")
    for token in ("T-1546", "STEPS612", "--no-loss-mask", "--steps 4275"):
        assert token in log


def test_selftest_entry(capsys):
    m = _mod()
    res = m.selftest(REPO)
    out = capsys.readouterr().out
    assert "SELFTEST OK T-1546 STEPS612" in out
    assert res["L0"]["n"] == 60 and res["L1"]["n"] == 60


def test_check_timeout_count_matches_rows():
    m = _mod()
    doc = _doc()
    timeouts = [r["id"] for r in doc["L1_rows"] if "Timeout" in str(r.get("check_error") or "")]
    assert doc["summary"]["L1"]["check_timeout"] == len(timeouts)