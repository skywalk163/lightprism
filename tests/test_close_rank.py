# -*- coding: utf-8 -*-
"""T-0701：收尾概率诊断探针的单元测试（不需要 GPU / checkpoint）。

探针本身跑在集群上，这里只覆盖可离线验证的部分：
rank / prob / top-1 计算、id 分类、逐步统计口径（mask 与 forced 必须排除）、
跨题汇总与结论判定、以及 T-0671 的「长文吃满」挑题口径。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "probe_close_rank.py"

if not _SCRIPT.exists():  # pragma: no cover
    pytest.skip(f"缺少探针脚本：{_SCRIPT}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("probe_close_rank", _SCRIPT)
assert _spec and _spec.loader
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


# ---- rank / prob / top-1 --------------------------------------------------
def test_rank_counts_strictly_greater():
    v = [0.0, 3.0, 2.0, 1.0]
    assert probe.rank_of(v, 1) == 1
    assert probe.rank_of(v, 2) == 2
    assert probe.rank_of(v, 3) == 3
    assert probe.rank_of(v, 0) == 4


def test_rank_ties_follow_argmax_first_max():
    v = [1.0, 1.0, 0.5]
    assert probe.top1_of(v) == 0
    assert probe.rank_of(v, 0) == 1
    assert probe.rank_of(v, 1) == 2


def test_masked_target_has_no_rank_and_zero_prob():
    v = [float("-inf"), 0.0, float("-inf")]
    assert probe.is_masked(v, 0) is True
    assert probe.rank_of(v, 0) is None
    assert probe.prob_of(v, 0) == 0.0
    assert probe.top1_of(v) == 1


def test_prob_is_softmax_and_sums_to_one():
    v = [1.0, 2.0, 3.0]
    total = sum(probe.prob_of(v, i) for i in range(3))
    assert total == pytest.approx(1.0, abs=1e-6)
    assert probe.prob_of(v, 2) > probe.prob_of(v, 0)


def test_prob_all_masked_is_zero_not_crash():
    v = [float("-inf")] * 3
    assert probe.prob_of(v, 0) == 0.0


def test_top1_ignores_inf_entries():
    v = [float("-inf"), 0.2, float("-inf")]
    assert probe.top1_of(v) == 1


# ---- id 分类 -------------------------------------------------------------
_KW = dict(structure_ids={1}, decision_ids={2}, validation_ids={3},
           unk_id=4, pad_id=5, vocab_size=10)


def test_classify_kind_covers_every_bucket():
    assert probe.classify_kind(1, **_KW) == "structure"
    assert probe.classify_kind(2, **_KW) == "decision"
    assert probe.classify_kind(3, **_KW) == "validation"
    assert probe.classify_kind(4, **_KW) == "unk"
    assert probe.classify_kind(5, **_KW) == "pad"
    assert probe.classify_kind(9, **_KW) == "text"
    assert probe.classify_kind(10, **_KW) == "empty_slot"


def test_classify_kind_validation_wins_over_structure():
    """验证 token 与结构 token 的 id 区间相邻，判定顺序必须先看 validation。"""
    kw = dict(structure_ids={1, 3}, decision_ids={2}, validation_ids={3},
              unk_id=4, pad_id=5, vocab_size=10)
    assert probe.classify_kind(3, **kw) == "validation"


# ---- 逐步统计：mask / forced / 体外都要排除 ------------------------------
def _step(**kw):
    base = {"in_code": True, "forced": False, "masked": False,
            "close_rank": 10, "close_prob": 0.01, "gap": 3.0}
    base.update(kw)
    return base


def test_summarize_steps_excludes_masked_and_forced():
    series = [
        _step(in_code=False, close_rank=300),          # 体外：不计
        _step(close_rank=40, gap=4.0),
        _step(close_rank=8, gap=2.0),
        _step(masked=True, close_rank=None, gap=None), # 被 mask：不计
        _step(forced=True, close_rank=1, gap=None),    # 强制闭合：不计
    ]
    s = probe.summarize_steps(series)
    assert s["steps"] == 5
    assert s["in_code_steps"] == 4
    assert s["usable_steps"] == 2
    assert s["rank_min"] == 8
    assert s["rank_last"] == 8
    assert s["rank_p50"] == pytest.approx(24.0)
    assert s["top5_steps"] == 0
    assert s["gap_min"] == 2.0


def test_summarize_steps_counts_top5_and_rank1():
    series = [_step(close_rank=3), _step(close_rank=1), _step(close_rank=7)]
    s = probe.summarize_steps(series)
    assert s["top5_steps"] == 2
    assert s["rank1_steps"] == 1
    assert s["rank_min"] == 1


def test_summarize_steps_empty_series():
    s = probe.summarize_steps([])
    assert s["usable_steps"] == 0
    assert s["rank_min"] is None
    assert s["gap_min"] is None


def test_summarize_steps_only_outside_code():
    s = probe.summarize_steps([_step(in_code=False)])
    assert s["usable_steps"] == 0
    assert s["in_code_steps"] == 0


# ---- 跨题汇总与结论 ------------------------------------------------------
def test_summarize_arm_supervision_verdict():
    rows = [{"rank_min": 300, "gap_min": 9.0, "gap_last": 9.5, "series": []}
            for _ in range(10)]
    arm = probe.summarize_arm(rows)
    assert arm["n_tasks"] == 10
    assert arm["top5_tasks"] == 0
    assert arm["verdict"] == "监督不足"


def test_summarize_arm_calibration_verdict():
    rows = [{"rank_min": 3, "gap_min": 0.2, "gap_last": 0.3,
             "series": [_step(close_rank=3)]} for _ in range(10)]
    arm = probe.summarize_arm(rows)
    assert arm["top5_tasks"] == 10
    assert arm["verdict"] == "校准问题"
    assert arm["gap_min_p50"] == 0.2


def test_summarize_arm_mixed_verdict():
    rows = ([{"rank_min": 400, "gap_min": 8.0, "gap_last": 8.0, "series": []}
             for _ in range(9)]
            + [{"rank_min": 4, "gap_min": 0.4, "gap_last": 0.5, "series": []}
               for _ in range(3)])
    arm = probe.summarize_arm(rows)
    assert arm["top5_tasks"] == 3
    assert arm["top5_task_ratio"] == 0.25
    assert arm["verdict"] == "两者都有"


def test_summarize_arm_counts_reached_close_and_truncated():
    rows = [{"rank_min": 1, "reached_close": True, "truncated": False, "series": []},
            {"rank_min": None, "reached_close": False, "truncated": True, "series": []}]
    arm = probe.summarize_arm(rows)
    assert arm["reached_close_tasks"] == 1
    assert arm["truncated_tasks"] == 1
    assert arm["tasks_with_usable_steps"] == 1


def test_verdict_thresholds():
    assert probe.verdict(5, 1.0) == "校准问题"
    assert probe.verdict(6, 1.0) == "两者都有"
    assert probe.verdict(400, 0.0) == "监督不足"
    assert probe.verdict(400, 0.2) == "监督不足"
    assert probe.verdict(400, 0.5) == "两者都有"
    assert probe.verdict(None, None) == "无可用步"


# ---- T-0671 挑题口径 -----------------------------------------------------
def test_pick_long_form_excludes_loops_and_untruncated():
    rows = [
        {"id": "a", "truncated": True, "longest_same_id_run": 3},
        {"id": "b", "truncated": True, "longest_same_id_run": 439},
        {"id": "c", "truncated": False, "longest_same_id_run": 1},
        {"id": "d", "truncated": True, "longest_same_id_run": 100},
        {"id": "e", "truncated": True, "longest_same_id_run": 99},
    ]
    assert probe.pick_long_form(rows) == ["a", "e"]


def test_pick_long_form_dedupes_and_keeps_order():
    rows = [{"id": "x", "truncated": True, "longest_same_id_run": 2},
            {"id": "y", "truncated": True, "longest_same_id_run": 2},
            {"id": "x", "truncated": True, "longest_same_id_run": 1}]
    assert probe.pick_long_form(rows) == ["x", "y"]


# ---- 入口 ----------------------------------------------------------------
def test_selftest_entry_runs():
    assert probe.selftest() == 0
