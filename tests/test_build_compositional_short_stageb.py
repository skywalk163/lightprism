# -*- coding: utf-8 -*-
"""T-1489 SYN25-C 数据合并审计测试（纯 CPU，不依赖 light 编译器/大文件）。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_compositional_short_stageb.py"
AUDIT = REPO / "reports" / "syn25c_data_merge_audit_2026-12.json"
SIMPLE = REPO / "reports" / "short_solutions_summary_2026-12.json"
MULTI = REPO / "reports" / "compositional_short_solutions_summary_2026-12.json"


def _mod():
    spec = importlib.util.spec_from_file_location("build_compositional_short_stageb", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m)
    return m


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_artifacts_exist():
    assert SCRIPT.is_file()
    assert AUDIT.is_file()
    assert SIMPLE.is_file() and MULTI.is_file()


def test_audit_validates():
    m = _mod()
    doc = _load(AUDIT)
    res = m.validate_audit(doc, REPO)
    assert res["rows"] == 35325
    assert res["short_rows"] == 8831
    assert res["simple_rows"] == 4415 and res["multi_rows"] == 4416
    assert res["long_rows"] == 26494
    assert res["max_family_count"] == 368 and res["max_reuse"] == 2
    assert res["out_sha256"] == "ecded0339bb1f5365939a65522bcf6df1e42378d33eed08757bac10018af88ad"


def test_sources_and_pool_hashes_match_repo():
    doc = _load(AUDIT)
    src = doc["sources"]
    assert src["simple_summary"]["sha256"] == _mod().sha256_file(SIMPLE)
    assert src["multi_summary"]["sha256"] == _mod().sha256_file(MULTI)
    assert src["simple_summary"]["n"] == 3960 and src["multi_summary"]["n"] == 3960
    assert src["long_pool"]["sha256"] == "a200f6e94a28712aaa2ea4a074ef2fe30b713fb2e541012790383623c07a5022"
    assert src["long_pool"]["rows"] == 26494
    assert src["decisions"]["rows"] == 241
    assert doc["pools"] == {"simple_unique": 3960, "multi_unique": 3960,
                            "total_unique": 7920, "simple_multi_code_intersection": 0}


def test_gates_all_pass_and_honest_notes():
    doc = _load(AUDIT)
    assert doc["verdict"] == "pass"
    assert all(g["pass"] is True for g in doc["gates"].values())
    notes = doc["notes"]
    assert "family_cap_367_arithmetic" in notes
    assert "368" in notes["family_cap_367_arithmetic"]
    assert "t1488_token_p50" in notes
    fp = doc["fingerprint"]
    assert fp == {"eval_items": 220, "ast_hit_samples": 0, "5gram_hit_samples": 0, "max_eval_overlap": 0.0}


def test_output_counts_hash_and_tokens():
    doc = _load(AUDIT)
    o = doc["output"]
    assert o["rows"] == o["short_rows"] + o["long_rows"] == 35325
    assert o["short_share"] == 0.249993
    assert o["source_counts"] == {"light_source": 165, "t1357_synth_short": 4415,
                                  "t1488_compositional_short": 4416, "task_program": 17212,
                                  "translation": 9117}
    assert sum(o["family_counts_short"].values()) == 8831
    assert o["max_family_count"] == 368 and o["min_family_count"] == 367
    assert o["unique_short_used"] == 7920 and o["max_reuse"] == 2 and o["min_reuse"] == 1
    st = o["short_tokens"]
    assert st["min"] == 7 and st["p50"] == 106 and st["p90"] == 183 and st["max"] == 236
    assert st["p50"] <= 120 and st["max"] <= 240  # 混合后 p50 达到预注册目标
    assert o["long_line_set"]["set_identical"] is True
    assert o["long_line_set"]["rows_out"] == 26494
    assert len(o["sha256"]) == 64 and len(o["decisions_sha256"]) == 64


def test_mini_merge_deterministic_and_fields():
    m = _mod()
    simple = _load(SIMPLE); multi = _load(MULTI)
    mini_s = []
    for fam in sorted({s["family"] for s in simple["samples"]}):
        mini_s += [{k: v for k, v in s.items() if k != "code_tokens"}
                   for s in [x for x in simple["samples"] if x["family"] == fam][:2]]
    mini_m = []
    for fam in sorted({s["family"] for s in multi["samples"]}):
        mini_m += [{k: v for k, v in s.items() if k != "code_tokens"}
                   for s in [x for x in multi["samples"] if x["family"] == fam][:2]]
    long_lines = (REPO / "data" / "unified" / "translation_tasks.jsonl").read_text(encoding="utf-8").splitlines()
    b1 = m.merge_build(mini_s, mini_m, long_lines, m.DEFAULT_SEED, 25, 25, m._mini_encode, m._mini_render)
    b2 = m.merge_build(mini_s, mini_m, long_lines, m.DEFAULT_SEED, 25, 25, m._mini_encode, m._mini_render)
    assert b1["merged_lines"] == b2["merged_lines"]
    assert len(b1["short_lines"]) == 50 and len(b1["long_lines"]) == len([x for x in long_lines if x.strip()])
    rows = [json.loads(x) for x in b1["short_lines"]]
    assert sum(r["source"] == m.SIMPLE_SOURCE for r in rows) == 25
    assert sum(r["source"] == m.MULTI_SOURCE for r in rows) == 25
    assert all(r["kind"] == "light_only" and r["light_check"]["ok"] is True for r in rows)
    assert all(r["sequence_marked"].startswith("<TASK>") and "</CODE>" in r["sequence_marked"] for r in rows)
    assert all("sample_id" in r and "family" in r and r["category"].startswith("合成短解-") for r in rows)
    sel = b1["selection"]
    assert sel["chosen"] == 50 and sel["max_reuse"] <= 2 and len(sel["family_counts"]) == 24


def test_selftest_entry(capsys):
    m = _mod()
    m.selftest(REPO)
    out = capsys.readouterr().out
    assert "SELFTEST OK T-1489" in out
    assert "rows=35325 short=8831 simple=4415 multi=4416 long=26494" in out
    assert "max_family=368 max_reuse=2" in out