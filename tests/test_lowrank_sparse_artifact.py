# -*- coding: utf-8 -*-
"""T-1776：ENLighten 低秩+稀疏压缩离线探测产物与工具函数测试（纯标准库，无 torch）。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "probe_lowrank_sparse.py"
REPORT = REPO / "reports" / "ENLighten压缩探测_2026-12.md"
ARTIFACT = REPO / "reports" / "enlighten_lowrank_sparse_2026-12.json"


def _load():
    spec = importlib.util.spec_from_file_location("probe_lowrank_sparse", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_magnitude_sparsity_deterministic_and_count():
    pls = _load()
    m = [[1.0, -5.0, 2.0, 0.5]]
    out = pls.apply_magnitude_sparsity(m, 0.5)
    assert out == [[0.0, -5.0, 2.0, 0.0]]
    assert out == pls.apply_magnitude_sparsity(m, 0.5)
    assert sum(1 for row in out for v in row if v == 0.0) == 2
    # 并列按原始线性下标升序置零（稳定）
    tie = [[1.0, -1.0]]
    assert pls.apply_magnitude_sparsity(tie, 0.5) == [[0.0, -1.0]]
    for bad in (-0.1, 1.1, "x"):
        try:
            pls.apply_magnitude_sparsity(m, bad)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"expected rejection for {bad!r}")


def test_lowrank_svd_diag_exact_and_deterministic():
    pls = _load()
    diag = [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]
    low = pls.truncate_low_rank(diag, 2)
    expect = [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]
    err = max(abs(low[i][j] - expect[i][j]) for i in range(3) for j in range(3))
    assert err < 1e-9, err
    full = pls.truncate_low_rank(diag, 3)
    assert full == diag
    zero = pls.truncate_low_rank(diag, 0)
    assert zero == [[0.0] * 3 for _ in range(3)]
    rect = [[3.0, 1.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 1.0]]
    assert pls.truncate_low_rank(rect, 2) == pls.truncate_low_rank(rect, 2)


def test_compress_weight_and_storage_estimates():
    pls = _load()
    m = [[3.0, 1.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 1.0]]
    comp, meta = pls.compress_weight(m, rank_ratio=0.5, sparsity=0.25)
    assert meta["rank"] == 2 and meta["shape"] == [3, 3]
    assert len(comp) == 3 and all(len(r) == 3 for r in comp)
    dense = pls.estimate_linear_storage(128, 128, rank_ratio=1.0, sparsity=0.0)
    low = pls.estimate_linear_storage(128, 128, rank_ratio=0.25, sparsity=0.5)
    assert dense["stored_params"] == dense["dense_params"] == 16384
    assert dense["param_reduction"] == 0.0
    assert low["rank"] == 32 and low["stored_params"] == 8192
    assert abs(low["param_reduction"] - 0.5) < 1e-12
    assert low["memory_reduction"] >= 0.30
    assert low["dense_nnz_after_sparsity"] == 8192


def test_decide_entry_requires_all_measured_and_thresholds():
    pls = _load()
    assert pls.decide_entry(L0=59, L1=21, val_rel=0.05, reduction=0.30) == "go"
    assert pls.decide_entry(L0=59, L1=21, val_rel=0.051, reduction=0.30) == "no-go"
    assert pls.decide_entry(L0=58, L1=21, val_rel=0.0, reduction=0.5) == "no-go"
    assert pls.decide_entry(L0=60, L1=20, val_rel=0.0, reduction=0.5) == "no-go"
    assert pls.decide_entry(L0=60, L1=22, val_rel=0.0, reduction=0.29) == "no-go"
    # 任一指标缺失（未测）一律 no-go，不把未测写成 go
    assert pls.decide_entry(L0=None, L1=30, val_rel=0.0, reduction=0.9) == "no-go"
    assert pls.decide_entry(L0=60, L1=None, val_rel=0.0, reduction=0.9) == "no-go"
    assert pls.decide_entry(L0=60, L1=30, val_rel=None, reduction=0.9) == "no-go"
    assert pls.decide_entry(L0=60, L1=30, val_rel=0.0, reduction=None) == "no-go"


def test_json_artifact_schema_and_decision_consistency():
    assert ARTIFACT.is_file()
    data = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["task"] == "T-1776"
    base = data["base_checkpoint"]
    assert base["expected_sha256"] == "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
    assert base["found"] is False and base["sha_match"] is False
    assert isinstance(base["tried"], list) and len(base["tried"]) >= 1
    assert data["gates"] == {
        "L0_counts_toward_min": 59,
        "L1_semantic_ok_min": 21,
        "val_loss_rel_increase_max": 0.05,
        "param_or_memory_reduction_min": 0.30,
    }
    st = data["method_selftest"]
    assert st["status"] == "pass" and st["deterministic"] is True
    assert st["svd_rank2_diag_max_abs_err"] <= 1e-9
    assert st["magnitude_sparsity_zero_count"] == st["magnitude_sparsity_expected_zero_count"] == 2
    ev = data["evaluation"]
    assert ev["status"] == "not_run"
    assert ev["reason"]
    assert ev["val_loss_baseline"] is None and ev["val_loss_compressed"] is None
    assert ev["G2"] == {"L0_counts_toward": None, "L1_semantic_ok": None, "L1_check_pass": None}
    assert data["scan_results"] == []
    assert data["decision"] in ("go", "no-go")
    assert data["decision_reason"]
    if data["decision"] == "go":
        # 当前环境未测，绝不能出现 go；若未来实测通过则必须有非空数字且满足全部门槛
        assert data["scan_results"], "go without measured scan results"
        for ent in data["scan_results"]:
            if ent.get("decision") == "go":
                assert ent["G2"]["L0_counts_toward"] >= 59
                assert ent["G2"]["L1_semantic_ok"] >= 21
                assert ent["val_loss_rel_increase"] <= 0.05
                assert ent["compression"]["param_reduction"] >= 0.30
    else:
        assert data["decision"] == "no-go"
    assert data["platform"]["python"]


def test_report_matches_artifact():
    assert REPORT.is_file()
    text = REPORT.read_text(encoding="utf-8")
    assert "T-1776" in text and "f0acb520" in text
    assert "no-go" in text and "not_run" in text
    assert "59/60" in text and "21/60" in text and "5%" in text and "30%" in text
    assert "不重训" in text or "不做 QAT" in text
    assert "val_loss" in text and "G2" in text
