#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1884 验证校准与温度缩放：指标、划分隔离、温度拟合与报告字段校验。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MOD_PATH = REPO / "scripts" / "audit_validation_calibration.py"


def _load():
    spec = importlib.util.spec_from_file_location("audit_validation_calibration", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load()


def _raw_probe_rows():
    rows = []
    for i in range(30):
        pid = f"L1-{i // 5 + 1:02d}-{i % 5 + 1:02d}"
        is_pass = i % 3 == 0
        # 故意过度自信：所有样本 top-1 都接近 0.80
        if is_pass:
            probs = {"PASS": 0.80, "ERR=RUNTIME": 0.10, "ERR=CHECKER_FAIL": 0.10}
        else:
            probs = {"PASS": 0.80, "ERR=RUNTIME": 0.05, "ERR=CHECKER_FAIL": 0.15}
        rows.append({
            "id": pid, "probs": probs,
            "semantic_ok": is_pass, "check_pass": True,
        })
    return rows


def test_softmax_temperature_and_argmax():
    p = {"PASS": 0.7, "ERR=RUNTIME": 0.2, "ERR=CHECKER_FAIL": 0.1}
    q = MOD.softmax_with_temp(p, 1.0)
    assert abs(sum(q.values()) - 1.0) < 1e-9
    for c in MOD.CODES:
        assert abs(q[c] - p[c]) < 1e-9
    q2 = MOD.softmax_with_temp(p, 2.0)
    assert MOD.argmax_code(q2) == MOD.argmax_code(p) == "PASS"
    assert abs(sum(q2.values()) - 1.0) < 1e-9


def test_compute_calibration_metrics_bins_and_blind_pass():
    raw = _raw_probe_rows()
    rows = MOD.probe_rows_from_run_probe_eval(raw)
    m = MOD.compute_calibration_metrics(rows)
    assert m["n"] == 30
    assert len(m["bins"]) == 10
    assert all(b["count"] == 3 for b in m["bins"])
    assert abs(m["ece"] - abs(0.8 - 10.0 / 30.0)) < 1e-6  # 全部 conf=0.8，仅 10/30 正确
    assert m["blind_pass_count"] == 20
    assert m["failure_total"] == 20
    assert m["failure_recall"] == 0.0
    assert m["prediction_counts"] == {"PASS": 30, "ERR=RUNTIME": 0, "ERR=CHECKER_FAIL": 0}
    assert m["gold_counts"] == {"PASS": 10, "ERR=RUNTIME": 0, "ERR=CHECKER_FAIL": 20}
    assert m["brier_multiclass"] > 0 and m["brier_pass_binary"] > 0
    assert m["nll"] > 0


def test_split_fixed_disjoint_and_temperature_fit_dev_only():
    rows = MOD.probe_rows_from_run_probe_eval(_raw_probe_rows())
    dev, cal = MOD.split_dev_cal(rows)
    assert len(dev) == len(cal) == 15
    dev_ids = {r["id"] for r in dev}
    cal_ids = {r["id"] for r in cal}
    assert not (dev_ids & cal_ids)
    assert [r["split"] for r in dev] == ["dev"] * 15
    assert [r["split"] for r in cal] == ["cal"] * 15
    fit = MOD.fit_temperature(dev)
    assert fit["temperature"] > 0
    assert fit["fit_split"] == "dev_only"
    assert fit["n_dev"] == 15
    assert fit["dev_nll_after"] <= fit["dev_nll_before"] + 1e-9


def test_analyze_calibration_schema_and_argmax_unchanged():
    doc = MOD.analyze_calibration(_raw_probe_rows())
    assert doc["status"] == "measured"
    assert doc["split_counts"] == {"dev": 15, "cal": 15}
    assert doc["argmax_unchanged"] is True
    assert doc["temperature"] > 0
    assert doc["cal"]["argmax_unchanged"] is True
    for key in ("ece_gain", "brier_multiclass_gain", "nll_gain"):
        assert key in doc["cal"]
    assert isinstance(doc["worth_next_univariate"], bool)
    assert "不构成 pass/go" in doc["recommendation"]
    check = doc["existing_mix2_ece_check"]
    assert "matches_existing" in check and "abs_diff" in check and "note" in check
    assert abs(check["abs_diff"] - abs(doc["original_all"]["ece"] - 0.600)) < 1e-9
    # 所有样本在温度缩放后 argmax 不变
    assert all(r["argmax_unchanged"] for r in doc["cal_rows"] + doc["dev_rows"])


def test_static_blocked_report_and_invariants(tmp_path):
    doc = MOD.static_doc()
    assert doc["task"] == "T-1884"
    assert doc["status"] == "blocked" and doc["measurement_status"] == "blocked"
    assert doc["expected_slim_sha256"] == MOD.EXPECTED_SLIM_SHA256
    assert doc["expected_l1_sha256"] == MOD.EXPECTED_L1_SHA256
    assert doc["expected_ece_mix2"] == 0.6
    assert doc["existing_mix2_panel2"]["ece"] == 0.6
    inv = doc["invariants"]
    assert inv["no_g2_threshold_or_prompt_checker_modified"] is True
    assert inv["temperature_fit_uses_dev_labels_only"] is True
    assert inv["split_fixed_and_disjoint"] is True
    assert inv["no_v100_or_high_cost_fallback"] is True
    assert inv["no_pass_or_go_verdict"] is True
    md = MOD.render_markdown(doc)
    assert "blocked" in md and "0.6" in md
    rc = MOD.main(["--write", "--out-json", str(tmp_path / "r.json"),
                   "--out-md", str(tmp_path / "r.md")])
    assert rc == 0
    assert (tmp_path / "r.json").is_file()


def test_measurement_merge_measured_report(tmp_path):
    m = MOD.analyze_calibration(_raw_probe_rows())
    mp = tmp_path / "measurement.json"
    mp.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    rc = MOD.main(["--measurement", str(mp), "--write",
                   "--out-json", str(tmp_path / "r.json"), "--out-md", str(tmp_path / "r.md")])
    assert rc == 0
    doc = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert doc["status"] == "measured"
    assert doc["split_counts"] == {"dev": 15, "cal": 15}
    md = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "reliability bins" in md
    assert "是否值得进入下一单变量" in md
    assert "不自动成为训练变量" in md
