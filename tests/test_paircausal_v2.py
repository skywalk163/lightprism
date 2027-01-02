#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1885 配对因果数据 v2：确定性、schema、防泄漏与 manifest 校验。"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MOD_PATH = REPO / "scripts" / "build_paircausal_v2.py"


def _load():
    spec = importlib.util.spec_from_file_location("build_paircausal_v2", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load()


def test_deterministic_3000_rows_and_counts():
    rows1 = MOD.build_dataset(seed=MOD.DEFAULT_SEED)
    rows2 = MOD.build_dataset(seed=MOD.DEFAULT_SEED)
    assert len(rows1) == 3000
    assert len(rows2) == 3000
    assert rows1 == rows2
    counts = {}
    for r in rows1:
        counts[r["error_class"]] = counts.get(r["error_class"], 0) + 1
    assert counts == {"checker_fail": 1000, "runtime": 1000, "semantic": 1000}
    ids = [r["sample_id"] for r in rows1]
    assert len(set(ids)) == 3000


def test_schema_and_sequence_parse():
    rows = MOD.build_dataset(seed=MOD.DEFAULT_SEED)
    stats = MOD.validate_rows(rows)
    assert stats["n"] == 3000
    by_cls = {}
    for r in rows:
        by_cls.setdefault(r["error_class"], r)
    assert by_cls["checker_fail"]["pre_validation"] == "ERR=CHECKER_FAIL"
    assert by_cls["semantic"]["pre_validation"] == "ERR=CHECKER_FAIL"
    assert by_cls["runtime"]["pre_validation"] == "ERR=RUNTIME"
    for r in rows[:20] + list(by_cls.values()):
        seq = r["sequence_marked"]
        assert "<D:EDIT=PATCH>" in seq
        assert "<D:NEXT=EDIT>" in seq
        assert "<D:RETRY=YES>" in seq
        assert seq.count("</CODE>") == 2
        assert "<V:PASS>" in seq
        assert r["post_validation"] == "PASS"
        assert r["pre_code"] != r["post_code"]
        assert r["synthetic"] is True


def test_leakage_audit_zero_hits_and_sources():
    rows = MOD.build_dataset(seed=MOD.DEFAULT_SEED)
    leak = MOD.audit_leakage(rows)
    assert leak["passed"] is True
    assert leak["total_hits"] == 0
    kinds = {s["kind"] for s in leak["sources"]}
    assert "ladder" in kinds and "repair_pairs_smoke" in kinds
    assert len([k for k in kinds if k == "ladder"]) == 1
    if MOD._find_eval_pairs() is not None:
        assert leak["eval_pairs_checked"] is True
        assert any(s["kind"] == "eval_pairs" for s in leak["sources"])
    for s in leak["sources"]:
        assert s["id_hits"] == 0 and s["ngram5_hits"] == 0 and s["skeleton_hits"] == 0


def test_leakage_audit_rejects_eval_copy():
    p = REPO / "data" / "eval" / "ladder" / "L1.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    item = data[0]
    bad = [{
        "sample_id": str(item["id"]),
        "task": str(item.get("prompt") or item.get("task") or ""),
        "pre_code": str(item.get("reference") or item.get("source") or ""),
        "post_code": "",
    }]
    leak = MOD.audit_leakage(bad)
    assert leak["passed"] is False
    assert leak["total_hits"] > 0


def test_manifest_matches_generated_dataset(tmp_path):
    manifest_p = REPO / "reports" / "paircausal_v2_manifest_2027-01d.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    rows = MOD.build_dataset(seed=manifest["seed"])
    assert len(rows) == manifest["rows"] == 3000
    assert manifest["seed"] == 20270102
    assert manifest["category_counts"] == {
        "checker_fail": 1000, "runtime": 1000, "semantic": 1000,
    }
    assert manifest["not_auto_training_variable"] is True
    assert manifest["training_started"] is False
    out = tmp_path / "paircausal_v2.jsonl"
    digest = MOD.write_jsonl(rows, out)
    assert digest == manifest["sha256"] == "4b368ab37b56f9f9ac2802a17e6bd4cb361c858761cd9cd5b8d69a8ff5d46e11"
    assert out.stat().st_size < 4 * 1024 * 1024
    # 外部数据文件不入 git：manifest 指向 G:\t 绝对路径，仓库内不存在数据副本
    assert manifest["output_path"].lower().startswith("g:\\t\\paircausal_v2\\")
    assert not (REPO / "data" / "paircausal_v2.jsonl").exists()
    leak = manifest["leakage_audit"]
    assert leak["passed"] is True and leak["total_hits"] == 0
    assert leak["eval_pairs_checked"] is True
    assert any(s["kind"] == "eval_pairs" and s["ngram5_hits"] == 0 for s in leak["sources"])
    for s in leak["sources"]:
        assert s["id_hits"] == 0 and s["ngram5_hits"] == 0 and s["skeleton_hits"] == 0
