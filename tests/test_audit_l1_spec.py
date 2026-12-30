# -*- coding: utf-8 -*-
"""T-1600 tests: L1 prompt -> expect determinism audit (CPU only)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_l1_spec as audit  # noqa: E402


def test_build_audit_counts_and_classification():
    out = audit.build_audit()
    assert out["card"] == "T-1600"
    assert out["n_groups"] == 12
    assert out["n_tasks"] == 60
    assert out["spec_status_counts_tasks"] == {
        "fully_specified": 20,
        "underspecified_output_or_label": 25,
        "missing_operand": 15,
    }
    assert out["fully_specified_groups"] == ["L1-01", "L1-05", "L1-09", "L1-10"]
    assert out["underspecified_output_or_label_groups"] == [
        "L1-03", "L1-04", "L1-07", "L1-08", "L1-11"
    ]
    assert out["missing_operand_groups"] == ["L1-02", "L1-06", "L1-12"]
    assert out["strict_prompt_upper_bound_tasks"] == 20
    assert out["family_matched_groups"] == ["L1-01", "L1-10", "L1-11"]
    assert out["family_matched_upper_bound_tasks"] == 15
    assert out["g2_threshold_tasks"] == 15
    assert len(out["groups"]) == 12
    assert sum(g["n_tasks"] for g in out["groups"]) == 60
    assert all(g["n_tasks"] == 5 and len(g["task_ids"]) == 5 for g in out["groups"])
    assert {g["group"] for g in out["groups"]} == {
        "L1-%02d" % i for i in range(1, 13)
    }


def test_key_underspecified_evidence():
    out = audit.build_audit()
    by = {g["group"]: g for g in out["groups"]}
    assert by["L1-02"]["spec_status"] == "missing_operand"
    assert "三行" in by["L1-02"]["prompt_sample"]
    assert by["L1-03"]["spec_status"] == "underspecified_output_or_label"
    assert "42" in by["L1-03"]["reasons"][0] and "结束" in by["L1-03"]["reasons"][1]
    assert "30" in by["L1-04"]["reasons"][0]
    assert by["L1-07"]["spec_status"] == "underspecified_output_or_label"
    assert "4 项" in by["L1-07"]["reasons"][0]
    assert "后大" in by["L1-08"]["reasons"][0]
    assert "168/336" in by["L1-08"]["reasons"][1]
    assert "min=7" in by["L1-11"]["reasons"][0] and "max=53" in by["L1-11"]["reasons"][0]
    assert by["L1-12"]["spec_status"] == "missing_operand"
    assert "清单" in by["L1-12"]["reasons"][0]
    # fully specified groups carry non-empty prompt/expect samples
    for g in ("L1-01", "L1-05", "L1-09", "L1-10"):
        assert by[g]["spec_status"] == "fully_specified"
        assert by[g]["prompt_sample"]
        assert by[g]["expect_sample"]


def test_train_family_alignment_table():
    out = audit.build_audit()
    by = {g["group"]: g for g in out["groups"]}
    assert by["L1-01"]["train_family"]["family"] == "列表求和与最大差"
    assert by["L1-01"]["train_family"]["alignment"] == "match_stdout"
    assert by["L1-05"]["train_family"]["family"] == "评级分档条件函数"
    assert by["L1-05"]["train_family"]["alignment"] == "label_mismatch"
    assert "甲档" in by["L1-05"]["train_family"]["detail"]
    assert "优秀" in by["L1-05"]["train_family"]["detail"]
    assert by["L1-09"]["train_family"]["family"] == "列表倒序求和加总和"
    assert by["L1-09"]["train_family"]["alignment"] == "order_mismatch"
    assert "先输出总和" in by["L1-09"]["train_family"]["detail"]
    assert by["L1-10"]["train_family"]["family"] == "区间累加与校验函数"
    assert by["L1-10"]["train_family"]["alignment"] == "match_stdout"
    assert by["L1-11"]["train_family"]["family"] == "列表最小与最大"
    assert by["L1-11"]["train_family"]["alignment"] == "match_expect_prompt_underspecified"
    assert len(out["train_alignment_table"]) == 5
    # train family rows must carry a real sample from T-1488 summary
    for g in ("L1-01", "L1-05", "L1-09", "L1-10", "L1-11"):
        assert by[g]["train_family"]["sample_task"]
        assert by[g]["train_family"]["sample_expected_stdout"]


def test_committed_json_and_selftest_cli():
    out = audit.build_audit()
    disk = json.loads(audit.OUT_JSON.read_text(encoding="utf-8"))
    assert disk == out
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "audit_l1_spec.py"), "--selftest"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "SELFTEST OK T-1600" in r.stdout


def test_report_mentions_required_conclusions():
    report = (ROOT / "reports" / "L1题面可确定性审计_2026-12.md").read_text(encoding="utf-8")
    for token in (
        "T-1600",
        "20/60",
        "15/60",
        "L1-01",
        "L1-05",
        "L1-09",
        "L1-10",
        "L1-11",
        "L1-02",
        "L1-06",
        "L1-12",
        "label_mismatch",
        "order_mismatch",
        "missing_operand",
        "underspecified_output_or_label",
    ):
        assert token in report, token
    # Red-line reminder: audit must not change prompts/expects/thresholds.
    assert "不改题面" in report or "不改评测" in report