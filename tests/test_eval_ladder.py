# -*- coding: utf-8 -*-
"""T-0578 · 四级评测阶梯的纯逻辑测试（不依赖 torch、不拉模型）。

守住的几条红线：

1. 四级**齐备**且条数合卡面：L0 60 / L1 60 / L2 40 / L3 60，共 220；
2. 每级行数合规：L0 4~8 行、L1 15~30 行、L2 40~80 行；
3. 每题都有非空 ``reference`` 与 ``expect``，且 ``ast_hash`` 不重复（防同题多份混数）；
4. L3 覆盖六类真实任务，每类都有题；
5. ``<V:PASS>`` 不能当语义通过（盲 PASS 单独计数）；
6. 空 ``<CODE>`` 不计入结构通过；
7. Wilson 区间在有/无样本两种情况下都不能抛错，且必须包含点估计。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lightprism.demo import eval_ladder as E

TASKS_DIR = Path(__file__).resolve().parents[1] / "data" / "eval" / "ladder"
LINE_RANGE = {"L0": (4, 8), "L1": (15, 30), "L2": (40, 80)}
EXPECT_COUNT = {"L0": 60, "L1": 60, "L2": 40, "L3": 60}


@pytest.fixture(scope="module")
def tasks():
    return E.load_tasks(TASKS_DIR)


def _lines(src: str) -> int:
    return len([ln for ln in src.strip().split("\n") if ln.strip()])


# ---------------------------------------------------------------------------
# 题集形态
# ---------------------------------------------------------------------------
def test_level_counts(tasks):
    counts = {lv: 0 for lv in E.LEVELS}
    for t in tasks:
        counts[t["level"]] += 1
    assert counts == EXPECT_COUNT
    assert len(tasks) == sum(EXPECT_COUNT.values()) == 220


def test_line_ranges(tasks):
    bad = []
    for t in tasks:
        rng = LINE_RANGE.get(t["level"])
        if not rng:
            continue
        n = _lines(t["reference"])
        if not (rng[0] <= n <= rng[1]):
            bad.append((t["id"], n, rng))
    assert not bad, f"行数越界: {bad[:5]}"


def test_every_task_has_reference_and_expect(tasks):
    for t in tasks:
        assert t["reference"].strip(), t["id"]
        assert str(t["expect"]).strip(), t["id"]
        assert t["prompt"].strip(), t["id"]


def test_ids_and_fingerprints_unique(tasks):
    ids = [t["id"] for t in tasks]
    assert len(set(ids)) == len(ids)
    hashes = [t.get("ast_hash") or "" for t in tasks]
    assert all(len(h) == 16 for h in hashes), "每题的 ast_hash 必须是 16 位摘要"
    assert len(set(hashes)) == len(hashes), "ast_hash 撞车：有两题骨架完全一样"
    assert all(t.get("ngrams5") for t in tasks), "每题都要有 5-gram 指纹"


def test_level3_covers_six_categories(tasks):
    cats = {}
    for t in tasks:
        if t["level"] == "L3":
            cats[t["category"]] = cats.get(t["category"], 0) + 1
    assert len(cats) >= 6, cats
    assert all(v >= 3 for v in cats.values()), f"每类至少 3 题: {cats}"


# ---------------------------------------------------------------------------
# Wilson 区间
# ---------------------------------------------------------------------------
def test_wilson_bounds_contain_point():
    for k, n in ((0, 10), (5, 10), (10, 10), (3, 7)):
        w = E.wilson_interval(k, n)
        assert 0.0 <= w["low"] <= w["p"] <= w["high"] <= 1.0
        assert w["p"] == pytest.approx(k / n)


def test_wilson_handles_empty():
    w = E.wilson_interval(0, 0)
    assert w == {"low": 0.0, "high": 0.0, "p": 0.0}


# ---------------------------------------------------------------------------
# 汇总口径
# ---------------------------------------------------------------------------
def _row(level="L1", sem=True, struct=True, empty=False, blind=False, cat="列表"):
    return {
        "id": "x", "level": level, "category": cat,
        "generated_tokens": 10, "truncated": False, "structure_ok": True,
        "empty_code": empty, "check_pass": struct, "stdout_match": sem,
        "blind_pass": blind, "error": "",
        "density": {"decision_density": 0.1, "control_density": 0.2},
    }


def test_summarize_counts_blind_pass_separately():
    rows = [_row(sem=True), _row(sem=False, blind=True), _row(sem=False, empty=True, struct=False)]
    s = E.summarize_rows(rows)
    lv = s["L1"]
    assert lv["n"] == 3
    assert lv["semantic"] == 1
    assert lv["blind_pass"] == 1, "盲 PASS 要单独计数"
    assert lv["empty_code"] == 1
    assert lv["semantic_rate"] == pytest.approx(1 / 3)
    assert lv["categories"]["列表"]["pass"] == 1


def test_summarize_keeps_levels_apart():
    rows = [_row(level="L0", sem=True), _row(level="L3", sem=False)]
    s = E.summarize_rows(rows)
    assert s["L0"]["semantic"] == 1 and s["L3"]["semantic"] == 0
    assert s["ALL"]["n"] == 2 and s["ALL"]["semantic"] == 1


# ---------------------------------------------------------------------------
# 参考解体检查：假 checker 也能跑通，且不一致必报失败
# ---------------------------------------------------------------------------
class _FakeChecker:
    def __init__(self, ok=True):
        self.ok = ok
        self.calls = 0

    def check(self, source):
        self.calls += 1
        if not self.ok:
            return {"check_pass": False, "stdout": None, "error": "boom"}
        return {"check_pass": True, "stdout": "好\n", "error": ""}


def test_ref_check_all_pass():
    tasks = [
        {"id": "a", "level": "L0", "category": "x", "reference": "打印 1", "expect": "好"},
        {"id": "b", "level": "L0", "category": "x", "reference": "打印 2", "expect": "好"},
    ]
    res = E.ref_check(tasks, _FakeChecker(), workers=1)
    assert res["pass"] == 2 and res["rate"] == 1.0
    assert res["by_level"]["L0"]["n"] == 2


def test_ref_check_detects_stdout_mismatch():
    tasks = [{"id": "a", "level": "L0", "category": "x",
              "reference": "打印 1", "expect": "别的东西"}]
    res = E.ref_check(tasks, _FakeChecker(), workers=1)
    assert res["pass"] == 0 and res["rate"] == 0.0
    assert res["failures"][0]["stdout_match"] is False


def test_ref_check_detects_checker_failure():
    tasks = [{"id": "a", "level": "L2", "category": "x",
              "reference": "打印 1", "expect": "好"}]
    res = E.ref_check(tasks, _FakeChecker(ok=False), workers=1)
    assert res["pass"] == 0 and res["failures"][0]["check_pass"] is False


# ---------------------------------------------------------------------------
# 题集读取的护栏
# ---------------------------------------------------------------------------
def _base_task():
    return json.loads((TASKS_DIR / "L0.json").read_text(encoding="utf-8"))[0]


def _fill_other_levels(root: Path):
    for lv in ("L1", "L2", "L3"):
        item = _base_task()
        item["id"] = f"{lv}-00-00"
        item["level"] = lv
        (root / f"{lv}.json").write_text(json.dumps([item], ensure_ascii=False), encoding="utf-8")


def test_load_tasks_rejects_duplicate_ids(tmp_path):
    dup = _base_task()
    (tmp_path / "L0.json").write_text(json.dumps([dup, dict(dup)], ensure_ascii=False),
                                      encoding="utf-8")
    _fill_other_levels(tmp_path)
    with pytest.raises(ValueError):
        E.load_tasks(tmp_path)


def test_load_tasks_rejects_missing_level(tmp_path):
    (tmp_path / "L0.json").write_text(json.dumps([_base_task()], ensure_ascii=False),
                                      encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        E.load_tasks(tmp_path)


def test_fingerprint_dump_roundtrip(tmp_path, tasks):
    p = E.fingerprint_dump(tasks[:3], tmp_path / "fp.json")
    payload = json.loads(p.read_text(encoding="utf-8"))
    assert payload["count"] == 3
    assert payload["items"][0]["ast_hash"]
    assert payload["items"][0]["ngrams5"]


# ---------------------------------------------------------------------------
# 不吞错的护栏：clone 一份坏题集，确认 CLI 体检会返回非零
# ---------------------------------------------------------------------------
def test_cli_ref_check_returns_nonzero_on_bad_reference(tmp_path):
    bad = _base_task()
    bad["expect"] = "这不可能等于参考解的输出"
    (tmp_path / "L0.json").write_text(json.dumps([bad], ensure_ascii=False), encoding="utf-8")
    _fill_other_levels(tmp_path)
    rc = E.main(["--tasks", str(tmp_path), "--ref-check", "--light-root", "不存在",
                 "--workers", "1"])
    assert rc == 2, "checker 不可用时必须显式失败，不能假装通过"
