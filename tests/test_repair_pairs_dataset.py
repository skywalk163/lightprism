#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1772 判据：配对修复数据集审计 JSON 硬门、生成器小样本逻辑与反证。"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_repair_pairs.py"
AUDIT = REPO / "reports" / "repair_pairs_audit_2026-12.json"
MD = REPO / "reports" / "配对修复数据_2026-12.md"
SMOKE = REPO / "data" / "eval" / "repair_pairs_smoke.jsonl"
SMOKE_SHA = "28d9b0386bb1ed570acd1ef019f530d04c38d8ba4bd8ec95e3738951182e9277"


def _load():
    spec = importlib.util.spec_from_file_location("build_repair_pairs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


gen = _load()


def _audit():
    return json.loads(AUDIT.read_text(encoding="utf-8"))


def test_audit_schema_and_all_hard_gates_pass():
    a = _audit()
    assert a["task"] == "T-1772"
    assert a["schema_version"] == 1
    assert a["all_gates_passed"] is True
    assert a["error_count"] == 0
    g = a["gates"]
    assert g["pre_failure_and_mapping_100pct"]["passed"] is True
    assert g["pre_failure_and_mapping_100pct"]["pre_fail"] == 5000
    assert g["pre_failure_and_mapping_100pct"]["pre_mapping"] == 5000
    assert g["post_pass_and_stdout_100pct"]["passed"] is True
    assert g["post_pass_and_stdout_100pct"]["post_pass"] == 5000
    assert g["post_pass_and_stdout_100pct"]["post_stdout_match"] == 5000
    assert g["evidence_complete_100pct"]["passed"] is True
    assert g["evidence_complete_100pct"]["complete"] == 5000
    assert g["eval_leakage_zero"]["leakage_zero"] is True
    assert g["eval_leakage_zero"]["total_hits"] == 0
    assert g["eval_leakage_zero"]["prompt_exact_hits"] == 0
    assert g["eval_leakage_zero"]["code_skeleton_hits"] == 0
    assert g["eval_leakage_zero"]["code_5gram_hits"] == 0
    iso = g["template_family_isolation"]
    assert iso["passed"] is True
    assert iso["train_eval_template_intersection"] == []
    assert iso["smoke_train_task_overlap"] == 0
    assert iso["smoke_train_template_overlap"] == 0
    assert iso["sample_id_unique"] is True
    assert iso["triple_unique"] is True
    assert iso["same_template_duplicate_count"] == 0
    assert g["token_ratio_le_15pct"]["within_limit"] is True
    assert g["token_ratio_le_15pct"]["share_of_total_after_append"] <= 0.15
    assert g["token_ratio_le_15pct"]["ratio_to_mix2"] <= 0.20
    assert g["pre_validation_distribution"]["passed"] is True
    counts = g["pre_validation_distribution"]["counts"]
    assert counts.get("ERR=RUNTIME", 0) > 0
    assert sum(counts.values()) == 5000


def test_files_sha_and_family_distribution():
    a = _audit()
    for key, rows in (("train", 4500), ("eval", 500)):
        f = a["files"][key]
        assert f["rows"] == rows
        assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"])
        assert f["sha256"] != "0" * 64
        assert sum(f["family_counts"].values()) == rows
    assert len(a["files"]["train"]["family_counts"]) == 5
    assert len(a["files"]["eval"]["family_counts"]) == 5
    assert a["totals"]["rows"] == 5000
    assert a["totals"]["train_rows"] == 4500
    assert a["totals"]["eval_rows"] == 500
    assert a["totals"]["eval_template_families"] == 5
    assert a["totals"]["train_template_families"] == 20
    # 模板族命名隔离：训练 c0..c3，留出 c4
    assert all("_c4" in t for t in a["files"]["eval"]["family_counts"]) is False  # 这里是 family 计数，不是模板名
    iso = a["gates"]["template_family_isolation"]
    assert len(iso["train_template_families"]) == 20
    assert len(iso["eval_template_families"]) == 5
    assert all(t.endswith("_c4") for t in iso["eval_template_families"])
    assert all(not t.endswith("_c4") for t in iso["train_template_families"])


def test_report_consistent_with_audit():
    a = _audit()
    md = MD.read_text(encoding="utf-8")
    assert "T-1772" in md
    assert a["files"]["train"]["sha256"] in md
    assert a["files"]["eval"]["sha256"] in md
    assert "4,500" in md and "5,000" in md
    assert "全部通过" in md or "0 error" in md
    assert "token 占比" in md
    assert "诚实边界" in md


def test_generator_small_sample_deterministic_and_causal_templates():
    smoke_tasks = {str(r.get("task")) for r in gen.read_jsonl(SMOKE)} if SMOKE.is_file() else set()
    items1 = gen._causal_generate_family("L1-01", "列表求和与最大差", 0, seed=20261231, smoke_tasks=smoke_tasks)
    items2 = gen._causal_generate_family("L1-01", "列表求和与最大差", 0, seed=20261231, smoke_tasks=smoke_tasks)
    assert len(items1) == 1000
    assert [(x["task"], x["pre_code"], x["gold_post_code"]) for x in items1[:20]] == \
           [(x["task"], x["pre_code"], x["gold_post_code"]) for x in items2[:20]]
    # 模板族分布 225*4 + 100
    from collections import Counter
    c = Counter(x["template_family"] for x in items1)
    assert c["L1-01_c4"] == 100
    for v in range(4):
        assert c[f"L1-01_c{v}"] == 225
    assert all(x["task"] not in smoke_tasks for x in items1)
    # 新题面/重命名后的 gold 不再与 L1 reference 骨架/5gram 高相似
    probe = [{"sample_id": "x", "task": items1[0]["task"], "gold_post_code": items1[0]["gold_post_code"]}]
    leak = gen.eval_leakage_audit(probe, gen.DEFAULT_EVAL_DIR)
    assert leak["leakage_zero"] is True


def test_eval_leakage_audit_blocks_bad_sample():
    l1 = json.loads((REPO / "data" / "eval" / "ladder" / "L1.json").read_text(encoding="utf-8"))
    items = l1["items"] if isinstance(l1, dict) else l1
    bad = [{"sample_id": "bad", "task": items[0]["prompt"],
            "gold_post_code": items[0]["reference"]}]
    r = gen.eval_leakage_audit(bad, gen.DEFAULT_EVAL_DIR)
    assert r["leakage_zero"] is False
    assert r["prompt_exact_hits"] >= 1
    assert r["code_skeleton_hits"] >= 1
    assert r["total_hits"] >= 1


def test_smoke_dataset_not_modified():
    if SMOKE.is_file():
        import hashlib
        assert hashlib.sha256(SMOKE.read_bytes()).hexdigest() == SMOKE_SHA
        rows = gen.read_jsonl(SMOKE)
        assert len(rows) == 60
        assert all(r["split"] == "smoke_frozen" for r in rows)
