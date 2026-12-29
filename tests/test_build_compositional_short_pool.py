# -*- coding: utf-8 -*-
"""T-1488 多步短解池合成与审计测试（纯 CPU，不依赖 light 编译器）。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_compositional_short_pool.py"
SUMMARY = REPO / "reports" / "compositional_short_solutions_summary_2026-12.json"


def _mod():
    spec = importlib.util.spec_from_file_location("build_compositional_short_pool", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m)
    return m


def _doc():
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def test_artifacts_exist():
    assert SCRIPT.is_file()
    assert SUMMARY.is_file() and SUMMARY.stat().st_size > 1_000_000


def test_summary_validates():
    m = _mod()
    doc = _doc()
    res = m.validate_summary(doc, REPO)
    assert res["n"] == 3960
    assert res["para_fams"] >= 6 and res["trav_fams"] >= 6
    assert res["ast_hit"] == 0 and res["gram_hit"] == 0 and res["prompt_overlap"] == 0


def test_family_and_unique_counts():
    doc = _doc()
    assert doc["seed"] == 20261112
    assert doc["verdict"] == "pass"
    assert doc["unique"] == 3960 and doc["unique_ast"] == 3960
    assert doc["verify_attempted"] == 3960 and doc["verify_ok"] == 3960
    assert doc["verify_pass_rate"] == 1.0
    assert len(doc["families"]) == 12
    assert len({s["sample_id"] for s in doc["samples"]}) == 3960
    assert len({s["task"] for s in doc["samples"]}) == 3960
    assert len({s["code"] for s in doc["samples"]}) == 3960
    for f in doc["families"]:
        assert doc["family_details"][f]["n"] == 330


def test_construct_coverage():
    doc = _doc()
    assert doc["constructs"]["paragraph_families"] == 6
    assert doc["constructs"]["traversal_families"] == 6
    assert doc["constructs"]["samples_with"]["段落"] == 1980
    assert doc["constructs"]["samples_with"]["遍历"] == 1980
    # 至少 6 族分别含段落/遍历
    para = [f for f in doc["families"] if doc["family_details"][f]["contains"]["段落"] > 0]
    trav = [f for f in doc["families"] if doc["family_details"][f]["contains"]["遍历"] > 0]
    assert len(para) == 6 and len(trav) == 6


def test_token_stats_and_honest_target():
    doc = _doc()
    toks = sorted(int(s["code_tokens"]) for s in doc["samples"])
    assert toks[0] >= 1 and toks[-1] <= 240 and toks[-1] <= 480
    assert doc["token_len"]["min"] == toks[0]
    assert doc["token_len"]["max"] == toks[-1]
    assert doc["token_len"]["p50"] == 148
    assert doc["token_len"]["p90"] <= 240
    tgt = doc["targets"]["token_p50_le_120"]
    assert tgt["target"] == 120 and tgt["actual"] == 148
    assert tgt["met"] is False  # 如实记录目标偏差，不伪造通过
    assert all(g["pass"] is True for g in doc["gates"].values())


def test_fingerprint_and_prompt_clean():
    doc = _doc()
    fp = doc["fingerprint"]
    assert fp["eval_items"] == 220
    assert fp["ast_hit_samples"] == 0
    assert fp["literal_5gram_hit_samples"] == 0
    assert fp["max_eval_overlap"] == 0.0
    assert fp["l1_prompt_exact_overlap"] == 0
    assert doc["rejected_synth"].get("5gram_hit", 0) >= 0
    assert doc["skeleton_groups"] >= 12
    assert 0 < doc["single_skeleton_share"] <= 0.35


def test_sample_evidence_and_expected_shape():
    doc = _doc()
    for s in doc["samples"][:200]:
        assert s["evidence"]["ok"] is True
        assert s["evidence"]["backend"] == "inproc_checker"
        assert s["evidence"]["stdout_match"] is True
        assert len(s["expected_stdout"].strip().splitlines()) >= 3
        assert s["max_eval_overlap"] == 0.0
        assert any(k in s["code"] for k in ("段落", "遍历", "当 "))
        assert len(s["ngrams5"]) >= 10


def test_generator_deterministic_small():
    m = _mod()
    idx = m._load_fingerprint_index(REPO / m.FINGERPRINTS_REL)
    l1p = m._load_l1_prompts_norm(REPO)
    a, sa = m.generate_samples(m.DEFAULT_SEED, idx, l1p, per_family=2)
    b, sb = m.generate_samples(m.DEFAULT_SEED, idx, l1p, per_family=2)
    assert len(a) == 24 and len(b) == 24
    assert [(x["family"], x["task"], x["code"], x["expected_stdout"]) for x in a] == \
           [(x["family"], x["task"], x["code"], x["expected_stdout"]) for x in b]
    assert sa["attempted"] == sb["attempted"]
    for s in a:
        assert m.ast_hash_of(s["code"]) == s["ast_hash"]
        assert s["ast_hash"] not in idx["all_ast_hashes"]
        assert not (m.ngrams5_of(s["code"]) & idx["all_grams"])


def test_selftest_entry(capsys):
    m = _mod()
    m.selftest(REPO)
    out = capsys.readouterr().out
    assert "SELFTEST OK T-1488" in out
    assert "n=3960" in out and "ast_hit=0 5gram_hit=0" in out
    assert "l1_prompt_exact=0" in out