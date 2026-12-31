# -*- coding: utf-8 -*-
"""T-1777：HDQAtt 分层精度量化离线探测产物与工具函数测试（纯标准库，无 torch）。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "probe_hdqatt.py"
REPORT = REPO / "reports" / "HDQAtt分层量化探测_2026-12.md"
ARTIFACT = REPO / "reports" / "hdqatt_probe_2026-12.json"


def _load():
    spec = importlib.util.spec_from_file_location("probe_hdqatt", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_control_token_set_from_tokenspace():
    hq = _load()
    toks = hq.control_token_strings()
    assert len(toks) == 28
    assert sum(1 for t in toks if t.startswith("<D:")) == 19
    assert sum(1 for t in toks if t.startswith("<V:")) == 9
    assert len(set(toks)) == 28
    assert hq.is_control_token_text("<D:EDIT=FR>") is True
    assert hq.is_control_token_text("<V:PASS>") is True
    assert hq.is_control_token_text("<D:EDIT=NEW_FILE>") is False  # 词表外选项必须拒绝
    assert hq.is_control_token_text("打印 甲") is False
    assert hq.is_control_token_text("<V:NOPE>") is False


def test_fake_quant_deterministic_and_error_bounds():
    hq = _load()
    m = [[1.0, -2.0, 0.5, 0.0], [3.0, 0.25, -0.75, 2.5]]
    q8 = hq.fake_quant_matrix(m, 8, per_channel=True)
    assert q8 == hq.fake_quant_matrix(m, 8, per_channel=True)
    err8 = max(abs(q8[i][j] - m[i][j]) for i in range(2) for j in range(4))
    assert err8 < 0.02
    q4 = hq.fake_quant_matrix(m, 4, per_channel=False)
    assert q4 == hq.fake_quant_matrix(m, 4, per_channel=False)
    err4 = max(abs(q4[i][j] - m[i][j]) for i in range(2) for j in range(4))
    assert err4 < 0.25
    assert hq.fake_quant_matrix([[0.0, 0.0]], 8) == [[0.0, 0.0]]
    assert hq.fake_quant_matrix(m, 16) == m
    for bad in (1, 17, 8.5, True):
        try:
            hq.fake_quant_matrix(m, bad)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"expected rejection for bits={bad!r}")


def test_memory_estimates_and_gates():
    hq = _load()
    b = hq.config_breakdown()
    assert b["total_params"] == 320122368
    assert b["embed_params"] == 67108864
    assert b["non_embed_params"] == 253013504
    assert b["baseline_bytes_fp16"] == 640244736
    e8 = hq.estimate_hdqatt_memory(low_bits=8, quantize_blocks=True, breakdown=b)
    e4 = hq.estimate_hdqatt_memory(low_bits=4, quantize_blocks=True, breakdown=b)
    er = hq.estimate_hdqatt_memory(low_bits=8, quantize_blocks=False, breakdown=b)
    assert e8["control_token_count"] == 28
    assert e8["control_row_params_high_precision"] == 28 * 1024
    assert abs(e8["memory_reduction"] - 0.4998912415892163) < 1e-9
    assert e8["memory_reduction"] >= 0.20
    assert e4["memory_reduction"] >= 0.20
    assert er["memory_reduction"] < 0.20  # 仅 token 行不足 20%
    assert e8 == hq.estimate_hdqatt_memory(low_bits=8, quantize_blocks=True, breakdown=b)
    try:
        hq.estimate_hdqatt_memory(low_bits=6, quantize_blocks=True, breakdown=b)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for low_bits=6")


def test_decide_entry_requires_all_measured_and_thresholds():
    hq = _load()
    assert hq.decide_entry(L0=59, L1=21, decision_acc_drop_pp=1.0,
                           ece_worsen=0.03, memory_reduction=0.20) == "go"
    assert hq.decide_entry(L0=58, L1=21, decision_acc_drop_pp=0.0,
                           ece_worsen=0.0, memory_reduction=0.5) == "no-go"
    assert hq.decide_entry(L0=60, L1=20, decision_acc_drop_pp=0.0,
                           ece_worsen=0.0, memory_reduction=0.5) == "no-go"
    assert hq.decide_entry(L0=60, L1=22, decision_acc_drop_pp=1.01,
                           ece_worsen=0.0, memory_reduction=0.5) == "no-go"
    assert hq.decide_entry(L0=60, L1=22, decision_acc_drop_pp=0.0,
                           ece_worsen=0.031, memory_reduction=0.5) == "no-go"
    assert hq.decide_entry(L0=60, L1=22, decision_acc_drop_pp=0.0,
                           ece_worsen=0.0, memory_reduction=0.199) == "no-go"
    for missing in ("L0", "L1", "decision_acc_drop_pp", "ece_worsen", "memory_reduction"):
        kw = dict(L0=60, L1=22, decision_acc_drop_pp=0.0, ece_worsen=0.0,
                  memory_reduction=0.5)
        kw[missing] = None
        assert hq.decide_entry(**kw) == "no-go", missing


def test_json_artifact_schema_and_decision_consistency():
    assert ARTIFACT.is_file()
    data = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["task"] == "T-1777"
    base = data["base_checkpoint"]
    assert base["expected_sha256"] == "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
    assert base["found"] is False and base["sha_match"] is False
    assert data["control_tokens"]["count"] == 28
    assert data["control_tokens"]["decision_count"] == 19
    assert data["control_tokens"]["validation_count"] == 9
    assert data["gates"] == {
        "L0_counts_toward_min": 59,
        "L1_semantic_ok_min": 21,
        "decision_acc_drop_max_pp": 1.0,
        "ECE_worsen_max": 0.03,
        "memory_reduction_min": 0.20,
    }
    st = data["method_selftest"]
    assert st["status"] == "pass"
    assert st["control_token_count"] == 28
    assert st["fake_quant_deterministic"] is True
    assert st["fake_quant_zero_matrix_ok"] is True
    assert len(data["memory_estimates"]) == 3
    assert [m["low_bits"] for m in data["memory_estimates"]] == [8, 8, 4]
    ev = data["evaluation"]
    assert ev["status"] == "not_run"
    assert ev["reason"]
    assert ev["G2"] == {"L0_counts_toward": None, "L1_semantic_ok": None, "L1_check_pass": None}
    assert ev["decision_token_accuracy"] is None
    assert ev["validation_ECE"] is None
    assert ev["memory_reduction"] is None
    assert data["scan_results"] == []
    assert data["decision"] in ("go", "no-go")
    assert data["decision_reason"]
    if data["decision"] == "go":
        assert data["scan_results"], "go without measured scan results"
        for ent in data["scan_results"]:
            if ent.get("decision") == "go":
                assert ent["G2"]["L0_counts_toward"] >= 59
                assert ent["G2"]["L1_semantic_ok"] >= 21
                assert ent["decision_acc_drop_pp"] <= 1.0
                assert ent["ECE_worsen"] <= 0.03
                assert ent["memory_reduction"] >= 0.20
    else:
        assert data["decision"] == "no-go"
    assert data["platform"]["python"]


def test_report_matches_artifact():
    assert REPORT.is_file()
    text = REPORT.read_text(encoding="utf-8")
    assert "T-1777" in text and "f0acb520" in text
    assert "no-go" in text and "not_run" in text
    assert "28 个" in text and "19" in text and "9" in text
    assert "59/60" in text and "21/60" in text and "1pp" in text
    assert "0.03" in text and "20%" in text
    assert "49.99%" in text and "74.98%" in text and "10.48%" in text
    assert "不做 QAT" in text or "不训练" in text
