#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1769 判据：探针判别力审计、均衡扩充 schema/证据字段、eval 泄漏拦截。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "audit_probe_power.py"


def _load():
    spec = importlib.util.spec_from_file_location("audit_probe_power", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


audit = _load()


def _read_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_constants_and_wilson():
    assert audit.MIN_SUPPORT == 20
    assert audit.MIN_MINORITY_TARGET == 30
    assert audit.MAX_BALANCED_ROWS == 2000
    assert audit.MAX_BALANCED_BYTES == 2 * 1024 * 1024
    w = audit.wilson_interval(8, 10)
    assert 0.0 <= w["low"] < w["p"] < w["high"] <= 1.0
    assert abs(w["width"] - (w["high"] - w["low"])) < 1e-9
    assert w["half_width"] == round((w["high"] - w["low"]) / 2, 6)
    empty = audit.wilson_interval(0, 0)
    assert empty["p"] is None and empty["width"] is None


def test_existing_decisions_statistics():
    rows = audit.read_jsonl(audit.TASK_DEFAULT_DECISIONS)
    report = audit.audit_decisions(rows, source_path=audit.TASK_DEFAULT_DECISIONS)
    t = report["totals"]
    assert t["records"] == 241
    assert t["decision_tokens"] == 1456
    assert t["decision_points"] == 7
    assert t["observed_classes"] == 15
    assert report["validation_distribution"] == {
        "PASS": 213, "ERR=CHECKER_FAIL": 18, "ERR=RUNTIME": 10,
    }
    assert report["per_point"]["SAFE"]["majority_baseline"] == 1.0
    assert report["per_point"]["SAFE"]["low_power"] is False
    assert report["per_point"]["FIX"]["n"] == 10
    assert report["per_point"]["FIX"]["low_power"] is True
    assert report["per_point"]["EDIT"]["supports"]["FR"] == 1
    assert report["verdict"] == "probe_power_insufficient"
    assert report["low_power_points"] == ["FIX"]
    assert report["leakage_check"]["cross_fold_template_leak_count"] == 0
    assert report["leakage_check"]["ok"] is True
    # 5 折覆盖全部 241 行且每折 test token 数等于该折记录 decisions 数之和
    assert len(report["folds"]) == 5
    assert sum(f["test_rows"] for f in report["folds"]) == 241
    assert sum(f["test_decision_tokens"] for f in report["folds"]) == 1456


def test_low_sample_and_skew_flag_logic():
    rows = audit.read_jsonl(audit.TASK_DEFAULT_DECISIONS)
    report = audit.audit_decisions(rows)
    # 多数类 >=90% 和 Wilson 宽度 >20pp 在现有数据上必然触发
    assert report["flags"]["any_majority_ge_90pct"] is True
    assert report["flags"]["any_wilson_width_gt_20pp"] is True
    assert report["flags"]["any_minority_support_lt_30"] is True
    assert report["per_point"]["EDIT"]["flags"]["majority_ge_90pct"] is True
    assert report["per_point"]["FIX"]["flags"]["wilson_width_gt_20pp"] is True
    # 合成小样本：support<20 必须 low_power，且总体 verdict 不足
    tiny = [
        {"template_id": "t1", "decisions": {"EDIT": "RW"}},
        {"template_id": "t2", "decisions": {"EDIT": "RW"}},
    ]
    r2 = audit.audit_decisions(tiny)
    assert r2["per_point"]["EDIT"]["low_power"] is True
    assert r2["per_point"]["EDIT"]["verdict"] == "low_power"
    assert r2["verdict"] == "probe_power_insufficient"


def test_balanced_file_schema_and_evidence():
    path = audit.TASK_DEFAULT_BALANCED
    assert path.is_file()
    assert path.stat().st_size <= audit.MAX_BALANCED_BYTES
    rows = _read_jsonl(path)
    assert len(rows) <= audit.MAX_BALANCED_ROWS
    assert len(rows) >= 241
    ids = [r["probe_sample_id"] for r in rows]
    assert len(ids) == len(set(ids))
    for r in rows:
        assert audit.validate_balanced_record(r) == []
    originals = [r for r in rows if r["probe_augmentation"] is None]
    appended = [r for r in rows if r["probe_augmentation"] is not None]
    assert len(originals) == 241
    assert len(appended) > 0
    src_ids = {r["run_id"] for r in originals}
    for r in appended:
        aug = r["probe_augmentation"]
        assert aug["source_record_id"] in src_ids
        assert aug["source_record_id"] == r["run_id"]
        assert len(aug["source_decisions_sha256"]) == 64
        assert r["checker_payload"] and r["checker_cmd"] and r["checker_rc"] is not None
        assert r["source_sha256"] and len(r["source_sha256"]) == 64
        assert r["validation_token_text"].startswith("<V:")
    # 补足后观察到的少数类 support 达到 >=30；零支撑选项不硬凑
    report = audit.audit_decisions(rows)
    for point in ("EDIT", "NEXT", "CTX", "PLAN", "RETRY", "FIX"):
        for opt, cnt in report["per_point"][point]["supports"].items():
            if opt != report["per_point"][point]["majority_option"]:
                if cnt > 0:
                    assert cnt >= 30, (point, opt, cnt)
    assert report["per_point"]["SAFE"]["supports"]["L1"] == 0
    assert report["per_point"]["FIX"]["supports"]["ADD_TYPE"] == 0


def test_balanced_manifest_sha_matches_report():
    report = json.loads(audit.TASK_DEFAULT_JSON.read_text(encoding="utf-8"))
    assert report["task"] == "T-1769"
    assert report["verdict"] == "probe_power_insufficient"
    b = report["balanced"]
    sha = audit.file_sha256(audit.TASK_DEFAULT_BALANCED)
    assert b["sha256"] == sha and len(sha) == 64
    assert b["rows"] == len(_read_jsonl(audit.TASK_DEFAULT_BALANCED))
    assert b["within_limits"] is True
    assert b["eval_leakage"]["eval_leakage_zero"] is True
    assert b["unfillable_zero_support"]["SAFE"]
    md = audit.TASK_DEFAULT_MD.read_text(encoding="utf-8")
    assert "probe_power_insufficient" in md
    assert "241" in md and "1,456" in md
    assert sha in md


def test_eval_leakage_checker_blocks_bad_sample():
    eval_dir = audit.TASK_DEFAULT_EVAL_DIR
    good = [{"task_text": "计算 3 加 4 的结果，输出数字。", "source": "打印(3 加 4)。"}]
    res = audit.check_eval_leakage(good, eval_dir)
    assert res["eval_leakage_zero"] is True
    assert res["leak_count"] == 0
    l1 = json.loads((eval_dir / "L1.json").read_text(encoding="utf-8"))
    items = l1["items"] if isinstance(l1, dict) else l1
    bad = [{"task_text": items[0]["prompt"], "source": items[0].get("reference", "")}]
    res2 = audit.check_eval_leakage(bad, eval_dir)
    assert res2["eval_leakage_zero"] is False
    assert res2["leak_count"] == 1
    assert "task_text_exact_match" in res2["hits"][0]["reasons"]


def test_balanced_builder_respects_limits(tmp_path):
    rows = audit.read_jsonl(audit.TASK_DEFAULT_DECISIONS)
    out = tmp_path / "b.jsonl"
    info = audit.build_balanced_probe(rows[:60], out, max_rows=80, max_bytes=10 ** 9)
    assert info["within_limits"] is True
    assert info["rows"] <= 80
    assert len(info["sha256"]) == 64
