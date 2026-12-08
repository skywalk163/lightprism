# -*- coding: utf-8 -*-
"""T-0715：长度分桶重采样脚本的单元测试（不需要 GPU / checkpoint）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "build_len_bucket_data.py"

if not _SCRIPT.exists():  # pragma: no cover
    pytest.skip(f"缺少重采样脚本：{_SCRIPT}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("build_len_bucket_data", _SCRIPT)
assert _spec and _spec.loader
rebal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rebal)

_ENC = list  # 字符级 encode：长度 = 字符数，便于精确断言


# ---- 分桶 ----------------------------------------------------------------
@pytest.mark.parametrize("tokens,expect", [
    (0, "le64"), (64, "le64"), (65, "64_128"), (128, "64_128"),
    (129, "128_256"), (256, "128_256"), (257, "256_480"), (480, "256_480"),
    (481, "gt480"), (4636, "gt480"),
])
def test_bucket_of_boundaries(tokens, expect):
    assert rebal.bucket_of(tokens) == expect


def test_summarize_buckets_counts_and_share():
    rows = [{"light": "x" * 10}, {"light": "y" * 200}, {"light": "z" * 900}]
    s = rebal.summarize_buckets(rows, [10, 200, 900])
    assert s["rows"] == 3
    assert s["counts"] == {"le64": 1, "64_128": 0, "128_256": 1,
                           "256_480": 0, "gt480": 1}
    assert s["short_rows"] == 2
    assert s["short_share"] == pytest.approx(2 / 3, abs=1e-6)
    assert s["code_tokens_mean"] == pytest.approx(370.0)


def test_summarize_buckets_empty():
    s = rebal.summarize_buckets([], [])
    assert s["rows"] == 0 and s["short_share"] is None


# ---- 混合计划 ------------------------------------------------------------
def test_plan_mix_normal():
    p = rebal.plan_mix(1000, 5000, total=1000, target_short_share=0.25,
                       max_repeat=10)
    assert p["short_rows"] == 250
    assert p["long_rows"] == 750
    assert p["capped"] is False
    assert p["actual_short_share"] == 0.25


def test_plan_mix_capped_reports_actual_not_target():
    p = rebal.plan_mix(10, 5000, total=1000, target_short_share=0.50,
                       max_repeat=3)
    assert p["capped"] is True
    assert p["short_rows"] == 30
    assert p["actual_short_share"] == 0.03       # 不是 0.5
    assert p["repeat_per_short_row"] == 3.0
    assert "max_repeat" in p["reason"]


def test_plan_mix_without_short_pool():
    p = rebal.plan_mix(0, 100, total=50, target_short_share=0.5, max_repeat=5)
    assert p["short_rows"] == 0
    assert p["capped"] is True
    assert p["actual_short_share"] == 0.0


def test_plan_mix_rejects_bad_total():
    with pytest.raises(ValueError):
        rebal.plan_mix(1, 1, total=0, target_short_share=0.5, max_repeat=1)


# ---- build 端到端（临时文件） -------------------------------------------
def _src(tmp_path: Path, n_short: int = 5, n_long: int = 20) -> Path:
    p = tmp_path / "src.jsonl"
    rows = []
    for i in range(n_short):
        rows.append({"instruction": f"s{i}", "light": "x" * (10 + i)})
    for i in range(n_long):
        rows.append({"instruction": f"l{i}", "light": "y" * (600 + i)})
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                 encoding="utf-8")
    return p


def test_build_writes_rows_and_manifest(tmp_path):
    src = _src(tmp_path)
    out = tmp_path / "out"
    man = rebal.build(src, out, _ENC, target_short_share=0.25,
                      max_repeat=30, seed=7, total=40)
    assert (out / "translation_tasks.jsonl").is_file()
    assert (out / "manifest.json").is_file()
    assert man["plan"]["short_rows"] == 10
    assert man["plan"]["long_rows"] == 30
    assert man["output_stats"]["rows"] == 40
    # 输入里短桶 5 行被重复了 2 次
    assert man["plan"]["repeat_per_short_row"] == 2.0


def test_build_is_deterministic(tmp_path):
    src = _src(tmp_path)
    a = tmp_path / "a"
    b = tmp_path / "b"
    rebal.build(src, a, _ENC, target_short_share=0.3, max_repeat=10,
                seed=20261112, total=30)
    rebal.build(src, b, _ENC, target_short_share=0.3, max_repeat=10,
                seed=20261112, total=30)
    assert ((a / "translation_tasks.jsonl").read_text(encoding="utf-8")
            == (b / "translation_tasks.jsonl").read_text(encoding="utf-8"))


def test_build_respects_repeat_cap(tmp_path):
    src = _src(tmp_path, n_short=2, n_long=10)
    out = tmp_path / "out"
    man = rebal.build(src, out, _ENC, target_short_share=0.5,
                      max_repeat=2, seed=1, total=20)
    assert man["plan"]["capped"] is True
    assert man["plan"]["short_rows"] == 4
    assert man["output_stats"]["short_rows"] == 4


def test_build_copies_decisions(tmp_path):
    src = _src(tmp_path)
    dec = tmp_path / "decisions.jsonl"
    dec.write_text('{"x":1}\n', encoding="utf-8")
    out = tmp_path / "out"
    man = rebal.build(src, out, _ENC, total=10, decisions=dec)
    assert man["decisions_copied"] is True
    assert (out / "decisions.jsonl").read_text(encoding="utf-8") == '{"x":1}\n'


# ---- 入口 ----------------------------------------------------------------
def test_selftest_entry_runs():
    assert rebal.selftest() == 0
