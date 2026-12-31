# -*- coding: utf-8 -*-
"""T-0580 判据①真训后判定脚本与两份原始评测 JSON 的回归测试。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JUDGE_PATH = ROOT / "reports" / "判定_判据一_真训后.py"
U_JSON = ROOT / "reports" / "eval_judge1_u.json"
X_JSON = ROOT / "reports" / "eval_judge1_x.json"


def _load_judge():
    spec = importlib.util.spec_from_file_location("judge1_posttrain", JUDGE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def judge():
    return _load_judge()


def _row(sem_ok=True, check_pass=True, empty=False, dec=1, ctrl=2, tot=10,
         dec_d=0.1, ctrl_d=0.2):
    return {
        "semantic_ok": sem_ok, "check_pass": check_pass, "empty_code": empty,
        "check_error": "empty_code" if empty else "",
        "decision_tokens": dec, "control_tokens": ctrl, "tokens": tot,
        "decision_density": dec_d, "control_density": ctrl_d,
    }


def _probe(correct, n, acc, low, high, maj_opt=0.4, maj_cls=0.4):
    return {
        "n_tokens": n, "test_correct": correct, "test_accuracy": acc,
        "wilson95": {"low": low, "high": high, "center": acc},
        "majority_option_baseline": maj_opt,
        "majority_class_baseline": maj_cls,
        "macro_accuracy_by_point": acc,
        "macro_majority_option_baseline": maj_opt,
        "per_point": {}, "class_counts": {"a": n // 2, "b": n - n // 2},
    }


def _payload(rows_l1, rows_l3, probe=None, checker_status="ok"):
    return {
        "model": {"ckpt": "x", "sha256": "deadbeef"},
        "summary": {
            "L1": {"checker_status": checker_status},
            "L3": {"checker_status": checker_status},
        },
        "L1_rows": rows_l1,
        "L3_rows": rows_l3,
        "probe": probe,
    }


def test_wilson_bounds(judge):
    ci = judge.wilson(50, 100)
    assert 0.0 <= ci["low"] < ci["center"] < ci["high"] <= 1.0
    assert ci["low"] == pytest.approx(0.4038, abs=0.002)
    assert judge.wilson(0, 0) == {"low": 0.0, "high": 0.0, "center": 0.0}


def test_majority_and_random_baseline(judge):
    maj = judge.majority_baseline(2, 10)
    assert maj["rate"] == pytest.approx(0.8)
    assert maj["label"] == "fail"
    assert maj["counts"] == {"pass": 2, "fail": 8}
    rnd = judge.random_baseline(2, 10)
    assert rnd["prior_matched"] == pytest.approx(0.68)
    assert rnd["uniform"] == 0.5


def test_semantic_verdict_three_tiers(judge):
    # checker 未复核 -> unknown
    v = judge.rate_verdict(35, 60, checker_status="unavailable", checker_reviewed=0)
    assert v["verdict3"] == "unknown"
    # 低于恒预测失败类基线 -> fail_zero_signal
    v = judge.rate_verdict(20, 60, checker_status="ok", checker_reviewed=60)
    assert v["verdict"] == "fail_zero_signal"
    assert v["verdict3"] == "fail"
    # 高于 50% 且 Wilson 下界超过失败类基线 -> pass
    v = judge.rate_verdict(35, 60, checker_status="ok", checker_reviewed=60)
    assert v["verdict3"] == "pass"
    # 略高于 50% 但 Wilson 下界不够 -> unknown
    v = judge.rate_verdict(31, 60, checker_status="ok", checker_reviewed=60)
    assert v["verdict3"] == "unknown"


def test_probe_verdict_three_tiers(judge):
    assert judge.probe_verdict(None)["verdict3"] == "unknown"
    fail = judge.probe_verdict(_probe(50, 100, 0.50, 0.40, 0.60, 0.8, 0.8))
    assert fail["verdict"] == "fail_zero_signal"
    weak = judge.probe_verdict(_probe(62, 100, 0.62, 0.52, 0.71, 0.55, 0.55))
    assert weak["verdict3"] == "unknown"
    ok = judge.probe_verdict(_probe(85, 100, 0.85, 0.77, 0.91, 0.55, 0.55))
    assert ok["verdict3"] == "pass"


def test_newcombe_diff_interval(judge):
    d = judge.newcombe_diff_ci(35, 60, 20, 60)
    assert d["diff"] == pytest.approx(0.25)
    assert d["low"] < d["diff"] < d["high"]
    same = judge.newcombe_diff_ci(10, 20, 10, 20)
    assert same["diff"] == pytest.approx(0.0)
    assert same["low"] < 0.0 < same["high"]


def test_evaluate_pair_comparison_and_overall(judge):
    u = _payload([_row(True) for _ in range(35)] + [_row(False) for _ in range(25)],
                 [_row(True) for _ in range(35)] + [_row(False) for _ in range(25)],
                 _probe(85, 100, 0.85, 0.77, 0.91, 0.55, 0.55))
    x = _payload([_row(True) for _ in range(20)] + [_row(False) for _ in range(40)],
                 [_row(True) for _ in range(20)] + [_row(False) for _ in range(40)],
                 _probe(50, 100, 0.50, 0.40, 0.60, 0.55, 0.55))
    res = judge.evaluate_pair(u, x)
    assert res["arms"]["U"]["levels"]["L1"]["semantic_hit"] == 35
    assert res["arms"]["X"]["levels"]["L1"]["semantic_hit"] == 20
    assert res["comparison"]["L1"]["u_minus_x_semantic"]["diff"] == pytest.approx(0.25)
    assert res["comparison"]["probe"]["u_minus_x_accuracy"]["diff"] == pytest.approx(0.35)
    assert res["overall"]["verdict3"] == "pass"

    # U checker 缺失 -> unknown
    u_bad = dict(u)
    u_bad["summary"] = {"L1": {"checker_status": "unavailable"},
                        "L3": {"checker_status": "unavailable"}}
    res_bad = judge.evaluate_pair(u_bad, x)
    assert res_bad["overall"]["verdict3"] == "unknown"

    # U 探针零信号 -> fail
    u_zero = dict(u)
    u_zero["probe"] = _probe(50, 100, 0.50, 0.40, 0.60, 0.55, 0.55)
    assert judge.evaluate_pair(u_zero, x)["overall"]["verdict3"] == "fail"


def test_raw_eval_artifacts_schema():
    assert JUDGE_PATH.is_file() and JUDGE_PATH.stat().st_size > 0
    for p in (U_JSON, X_JSON):
        assert p.is_file() and p.stat().st_size > 0, f"缺少 {p}"
    u = json.loads(U_JSON.read_text(encoding="utf-8"))
    x = json.loads(X_JSON.read_text(encoding="utf-8"))
    for arm, payload in (("U", u), ("X", x)):
        assert payload.get("arm") == arm
        assert len(payload.get("L1_rows") or []) == 60
        assert len(payload.get("L3_rows") or []) == 60
        assert payload.get("model", {}).get("sha256")
        assert isinstance(payload.get("probe"), dict)
        assert payload["probe"].get("n_tokens", 0) > 0
        assert payload["probe"].get("wilson95")
        assert "majority_option_baseline" in payload["probe"]
        # 红线：语义通过必须有 checker ok；空代码留在分母
        for lv in ("L1", "L3"):
            rows = payload[f"{lv}_rows"]
            for r in rows:
                if r.get("semantic_ok"):
                    assert r.get("check_pass") is True
            assert payload["summary"][lv]["n"] == 60
    assert u["model"]["sha256"] != x["model"]["sha256"]
    # 两份独立评测的 probe 使用同一批决策 token 与同一分组
    assert u["probe"]["n_tokens"] == x["probe"]["n_tokens"]
    assert u["probe"]["class_counts"] == x["probe"]["class_counts"]
