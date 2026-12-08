# -*- coding: utf-8 -*-
"""T-0721：短解池扩容脚本的单元测试（纯 CPU，不需要 GPU/ckpt）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "build_short_pool.py"

if not _SCRIPT.exists():  # pragma: no cover
    pytest.skip(f"缺少脚本：{_SCRIPT}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("build_short_pool", _SCRIPT)
assert _spec and _spec.loader
pool_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pool_mod)

# 10 字符 = 1 token，便于精确断言
ENC = lambda text: list(range(len(text) // 10))


def _sample(i: int, task: str = "", code: str = "x" * 100, source: str = "task_program",
            category: str = "循环迭代", ok: bool = True) -> dict:
    return {"sample_id": f"s{i}", "task": task or f"任务{i}", "code": code,
            "source": source, "category": category, "evidence": {"ok": ok}}


def _write_samples(path: Path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")


def _write_base(path: Path, n: int = 6, short: int = 1):
    rows = []
    for i in range(n):
        code = "y" * 6000 if i >= short else "z" * 100   # 600 token / 10 token
        rows.append({"kind": "light", "instruction": f"题{i}", "light": code,
                     "verdict": "PASS", "source": "task_program",
                     "category": "循环迭代", "sha256": f"b{i}"})
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")


# ---- 分桶 ---------------------------------------------------------------
@pytest.mark.parametrize("tok,expect", [(0, "le64"), (64, "le64"), (65, "64_128"),
                                        (128, "64_128"), (129, "128_256"),
                                        (256, "128_256"), (257, "256_480"),
                                        (480, "256_480"), (481, "gt480")])
def test_bucket_of(tok, expect):
    assert pool_mod.bucket_of(tok) == expect


def test_summarize_buckets_and_share():
    # 10 token / 300 token / 500 token：后两条 >480 的只有第三条
    rows = [{"light": "a" * 100}, {"light": "b" * 3000}, {"light": "c" * 5000}]
    s = pool_mod.summarize(rows, ENC)
    assert s["rows"] == 3
    assert s["short_rows"] == 2
    assert s["short_share"] == pytest.approx(2 / 3, abs=1e-6)
    assert s["counts"]["gt480"] == 1
    assert s["code_tokens_p50"] == 300


# ---- 收集：证据 / 空 / 超预算 / 去重 -------------------------------------
def test_collect_filters_and_dedup(tmp_path):
    p = tmp_path / "samples.jsonl"
    _write_samples(p, [
        _sample(0, code="x" * 100),                    # 保留
        _sample(1, code="x" * 100),                    # 与 0 同代码 → 去重
        _sample(2, code="y" * 6000),                   # 超 480 → 丢
        _sample(3, code="", task="有题无码"),           # 空代码 → 丢
        _sample(4, code="w" * 100, ok=False),           # 无证据 → 丢
        _sample(5, code="v" * 200, source="syntax_synth", category="条件分支"),
    ])
    rows, stats = pool_mod.collect_short(p, ENC)
    assert stats["scanned"] == 6
    assert stats["skip_no_evidence"] == 1
    assert stats["skip_empty_code"] == 1
    assert stats["skip_over_budget"] == 1
    assert stats["skip_duplicate_code"] == 1
    assert len(rows) == 2
    assert all(r["verdict"] == "PASS" and not r["_tokens"] > 480 for r in rows)
    assert stats["unique_sources"] == 2


# ---- 抽样计划 -----------------------------------------------------------
def _pool(n_src: dict, category: str = "循环迭代"):
    rows, i = [], 0
    for src, n in n_src.items():
        for _ in range(n):
            rows.append({"source": src, "category": category})
            i += 1
    return rows


def test_plan_selection_round_robin_and_caps():
    pool = _pool({"task_program": 10, "translation": 10, "syntax_synth": 10},
                 category="通用")
    chosen, info = pool_mod.plan_selection(pool, 6, 0.35, 1.0, seed=3)
    assert info["selected"] == 6
    assert info["capped"] is False
    # 每来源 ≤ int(6*0.35)=2 → 2/2/2 均摊
    assert set(info["source_counts"].values()) == {2}


def test_plan_selection_capped_when_pool_short():
    pool = _pool({"task_program": 2}, category="通用")
    chosen, info = pool_mod.plan_selection(pool, 10, 0.9, 0.9, seed=1)
    assert info["capped"] is True
    assert info["selected"] == 2


def test_plan_selection_category_cap():
    rows = [{"source": "task_program", "category": "同一类"} for _ in range(10)]
    rows.append({"source": "translation", "category": "另一类"})
    chosen, info = pool_mod.plan_selection(rows, 4, 1.0, 0.5, seed=1)
    # 单类别上限 int(4*0.5)=2
    assert info["capped"] is True
    assert info["selected"] == 3
    assert info["category_counts"] == {"同一类": 2, "另一类": 1}


# ---- build 端到端 -------------------------------------------------------
def test_build_merges_and_keeps_total(tmp_path):
    s = tmp_path / "samples.jsonl"
    # 五个来源各 8 条、类别互不相同：25% 短桶（5 条）刚好每来源 1 条、每类别 1 条
    rows = []
    i = 0
    for src in pool_mod.SOURCE_PRIORITY:
        for k in range(8):
            rows.append(_sample(i, code="x" * (100 + i * 10), source=src,
                                category=f"类{src}-{k}"))
            i += 1
    _write_samples(s, rows)
    base = tmp_path / "base.jsonl"
    _write_base(base, n=20, short=2)
    out = tmp_path / "out"
    man = pool_mod.build(s, base, out, ENC, target_short_share=0.25, total=20, seed=7)

    assert (out / "translation_tasks.jsonl").is_file()
    assert (out / "manifest.json").is_file()
    assert man["rows_written"] == 20
    assert man["output"]["short_rows"] == 5           # 25% of 20
    assert man["base"]["long_rows"] == 18
    # 短行全部来自新池，长行全部来自 base
    rows = [json.loads(l) for l in (out / "translation_tasks.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert all(not r["light"].startswith("y") or len(r["light"]) > 4800 for r in rows)


def test_build_is_deterministic(tmp_path):
    s = tmp_path / "samples.jsonl"
    _write_samples(s, [_sample(i, code="x" * (50 + i * 5), category=f"类{i % 7}")
                       for i in range(60)])
    base = tmp_path / "base.jsonl"
    _write_base(base, n=30, short=3)
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        pool_mod.build(s, base, d, ENC, target_short_share=0.25, total=20, seed=20261112)
    assert ((a / "translation_tasks.jsonl").read_text(encoding="utf-8")
            == (b / "translation_tasks.jsonl").read_text(encoding="utf-8"))


def test_build_reports_capped_when_pool_too_small(tmp_path):
    s = tmp_path / "samples.jsonl"
    _write_samples(s, [_sample(i, code="x" * (100 + i * 30), category=f"类{i}")
                       for i in range(3)])
    base = tmp_path / "base.jsonl"
    _write_base(base, n=30, short=0)
    out = tmp_path / "out"
    man = pool_mod.build(s, base, out, ENC, target_short_share=0.5, total=20, seed=1)
    assert man["plan"]["capped"] is True
    assert man["output"]["short_rows"] == 3
    assert man["output"]["short_share"] == pytest.approx(0.15, abs=1e-6)


def test_build_copies_decisions(tmp_path):
    s = tmp_path / "samples.jsonl"
    _write_samples(s, [_sample(0)])
    base = tmp_path / "base.jsonl"
    _write_base(base, n=5)
    dec = tmp_path / "decisions.jsonl"
    dec.write_text('{"x":1}\n', encoding="utf-8")
    out = tmp_path / "out"
    man = pool_mod.build(s, base, out, ENC, total=5, decisions=dec)
    assert man["decisions_copied"] is True
    assert (out / "decisions.jsonl").read_text(encoding="utf-8") == '{"x":1}\n'


def test_selftest_entry_runs():
    assert pool_mod.selftest() == 0
