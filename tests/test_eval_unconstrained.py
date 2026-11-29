# -*- coding: utf-8 -*-
"""T-0558 · 无约束评测口径的纯逻辑测试（不依赖 torch）。

守住的四条红线：

1. 裸生成必须真的传 ``constrain_structure=False``（默认，且没有反过来打开的开关）；
2. 模型自己生成的 ``<V:PASS>`` **不算**语义通过；
3. 空 ``<CODE>`` 不算通过，也不送进 checker 当合法；
4. 固定 prompt 集 ≥6 条且写进产物，别人能复跑同一批。

另外两条是「反跑变红」的护栏：把 ``semantic_ok`` 改成只看 ``<V:PASS>``，
本文件的守卫必须抛错——证明这套测试真能拦住口径回潮。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lightprism.demo import eval_unconstrained as E


# ---------------------------------------------------------------------------
# 夹具：假生成器 + 假 checker（都不依赖 torch / light 仓）
# ---------------------------------------------------------------------------
class FakeChecker:
    """可编排的 checker 桩：``ok_texts`` 里的源码判 ok，其余判失败。"""

    def __init__(self, ok_texts=(), stdout_map=None, available=True):
        self.ok_texts = set(ok_texts)
        self.stdout_map = dict(stdout_map or {})
        self.unavailable_reason = "" if available else "light 仓不可用"
        self.enabled = available
        self.checks = 0
        self.seen = []

    def available(self) -> bool:
        return self.enabled

    def check(self, source: str) -> dict:
        if not self.available():
            return {"checker": "unavailable", "check_pass": False,
                    "validation": "", "diagnostics": [], "stdout": None,
                    "error": self.unavailable_reason}
        self.checks += 1
        self.seen.append(source)
        ok = source in self.ok_texts
        return {"checker": "ok" if ok else "fail", "check_pass": ok,
                "validation": "", "diagnostics": [], "stdout":
                self.stdout_map.get(source) if ok else None, "error": ""}


class FakeGenerator:
    """按 task 返回固定文本的假生成器，并记录被设了哪些开关。"""

    #: 1=structure 2=decision 3=validation 其余算 text
    KIND = {1: "structure", 2: "decision", 3: "validation"}

    def __init__(self, outputs, *, constrain_structure, mask_empty_slots,
                 max_new_tokens):
        self.outputs = outputs
        self.constrain_structure = constrain_structure
        self.mask_empty_slots = mask_empty_slots
        self.max_new_tokens = max_new_tokens

    def token_kind_of(self, token_id: int) -> str:
        return self.KIND.get(token_id, "text")

    def generate(self, task: str, max_new_tokens: int | None = None) -> dict:
        out = self.outputs.get(task)
        if out is None:
            out = {"ids": [9, 9, 9], "text": "   "}
        return {"ids": list(out["ids"]), "text": out["text"],
                "truncated": False, "structure_ok": False}


def _factory(outputs, calls):
    def factory(**kwargs):
        calls.append(dict(kwargs))
        return FakeGenerator(outputs, **kwargs)
    return factory


def _prompts(n: int = 6):
    return E.load_prompts()


# ---------------------------------------------------------------------------
# 1. 固定 prompt 集
# ---------------------------------------------------------------------------
def test_default_prompt_set_has_at_least_six_items():
    prompts = _prompts()
    assert len(prompts) >= E.PROMPT_COUNT_MIN >= 6
    assert len({p["id"] for p in prompts}) == len(prompts)
    covered = " ".join(p["covers"] for p in prompts)
    for needle in ("排序", "JSON", "add", "偶数", "替换"):
        assert needle in covered or any(needle in p["task"] for p in prompts)


def test_tasks_file_override_and_min_count(tmp_path: Path):
    good = [{"id": f"t{i}", "task": f"任务{i}", "expected_stdout": f"{i}"}
            for i in range(6)]
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(good, ensure_ascii=False), encoding="utf-8")
    loaded = E.load_prompts(path)
    assert [p["id"] for p in loaded] == [f"t{i}" for i in range(6)]

    path.write_text(json.dumps(good[:5], ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        E.load_prompts(path)


def test_prompt_set_is_written_into_artifact(tmp_path: Path):
    prompts = [{"id": f"p{i}", "task": f"任务{i}", "expected_stdout": None,
                "covers": ""} for i in range(6)]
    samples = {"unconstrained": []}
    checker = FakeChecker()
    summary = E.summarize(samples, checker)
    paths = E.write_artifacts(tmp_path, "unit", E.EvalConfig(), meta={"ckpt": "x"},
                              prompts=prompts, samples=samples, summary=summary)
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["prompt_set"] == prompts
    assert payload["config"]["constrain_structure"] is False
    assert payload["summary"]["vpass_counted_as_pass"] == 0
    assert paths["markdown"].is_file()


# ---------------------------------------------------------------------------
# 2. 裸生成：constrain_structure 必须为 False
# ---------------------------------------------------------------------------
def test_run_eval_uses_unconstrained_generation_by_default():
    calls = []
    prompts = [{"id": f"p{i}", "task": f"任务{i}", "expected_stdout": None,
                "covers": ""} for i in range(6)]
    outputs = {p["task"]: {"ids": [9] * 8, "text": " " * 8} for p in prompts}
    E.run_eval(_factory(outputs, calls), prompts, E.EvalConfig(), FakeChecker())

    assert [c["constrain_structure"] for c in calls] == [False, True]
    assert calls[0]["mask_empty_slots"] is True
    assert calls[0]["max_new_tokens"] == E.EvalConfig().max_new_tokens


def test_cli_has_no_switch_to_enable_structure_constraint():
    parser = E.build_arg_parser()
    options = {opt for action in parser._actions for opt in action.option_strings}
    assert "--constrained" not in options
    assert "--constrain-structure" not in options
    args = parser.parse_args(["--ckpt", "m.pt"])
    assert getattr(args, "no_constrained_baseline", False) is False


def test_summary_separates_two_structure_columns():
    calls = []
    prompts = [{"id": "p", "task": "t", "expected_stdout": None, "covers": ""}]
    outputs = {"t": {"ids": [9] * 8, "text": " " * 8}}
    samples = E.run_eval(_factory(outputs, calls), prompts * 1, E.EvalConfig(),
                         FakeChecker())
    summary = E.summarize(samples, FakeChecker())
    assert summary["structure_legal_unconstrained"]["hit"] == 0
    assert summary["structure_legal_constrained"]["hit"] == 0
    assert summary["structure_legal_unconstrained"] is not None


# ---------------------------------------------------------------------------
# 3. V:PASS 不算通过
# ---------------------------------------------------------------------------
def test_vpass_generated_by_model_is_never_semantic_pass():
    verdict = E.semantic_ok(check_pass=False, stdout=None,
                            expected_stdout="3")
    assert verdict["semantic_ok"] is False
    assert verdict["reason"] == "checker_failed"


def test_semantic_pass_requires_checker_ok_and_stdout_match():
    ok = E.semantic_ok(check_pass=True, stdout="3\n", expected_stdout="3")
    assert ok["semantic_ok"] is True
    mismatch = E.semantic_ok(check_pass=True, stdout="4", expected_stdout="3")
    assert mismatch["semantic_ok"] is False
    assert mismatch["reason"] == "stdout_mismatch"
    no_expectation = E.semantic_ok(check_pass=True, stdout="3",
                                   expected_stdout=None)
    assert no_expectation["semantic_ok"] is False
    assert no_expectation["reason"] == "no_expectation"


def test_wrong_code_with_vpass_is_counted_as_failure_end_to_end():
    """模型写 `<CODE>坏代码</CODE><V:PASS>`：结构合法，但语义必须判失败。"""
    calls = []
    prompts = [{"id": "fix-add", "task": "修加法", "expected_stdout": "3",
                "covers": "add"}] * 1
    prompts = [dict(prompts[0], id=f"fix-add-{i}") for i in range(6)]
    outputs = {p["task"]: {"ids": [1, 9, 9, 3], "text": "<CODE>坏代码</CODE><V:PASS>"}
               for p in prompts}
    checker = FakeChecker(ok_texts=[])  # checker 判失败
    samples = E.run_eval(_factory(outputs, calls), prompts, E.EvalConfig(), checker)
    rows = samples["unconstrained"]

    assert all(r["structure_legal"] for r in rows)   # 结构是合法的
    assert all(r["vpass_generated"] for r in rows)   # 模型也生成了 V:PASS
    assert not any(r["semantic_ok"] for r in rows)   # 但一条都不算通过
    assert checker.checks == len(rows)               # 每条都真送去复核了

    summary = E.summarize(samples, checker)
    assert summary["vpass_generated"] == len(rows)
    assert summary["vpass_counted_as_pass"] == 0
    assert summary["semantic_ok"]["hit"] == 0


def test_checker_unavailable_is_reported_not_converted():
    prompts = [{"id": f"p{i}", "task": "t", "expected_stdout": "1",
                "covers": ""} for i in range(6)]
    outputs = {"t": {"ids": [1, 9, 3], "text": "<CODE>x</CODE><V:PASS>"}}
    checker = FakeChecker(available=False)
    samples = E.run_eval(_factory(outputs, []), prompts, E.EvalConfig(), checker)
    summary = E.summarize(samples, checker)

    assert summary["checker_status"] == "unavailable"
    assert summary["checker_checked"] == 0
    assert summary["semantic_reviewed"] is False
    assert "未复核" in summary["semantic_note"]
    assert summary["semantic_ok"]["hit"] == 0
    assert all(r["checker"] == "unavailable" for r in samples["unconstrained"])


# ---------------------------------------------------------------------------
# 4. 空代码段
# ---------------------------------------------------------------------------
def test_empty_code_is_flagged_and_never_sent_to_checker():
    prompts = [{"id": "p", "task": "t", "expected_stdout": "1", "covers": ""}]
    outputs = {"t": {"ids": [1, 9, 3], "text": "<CODE>   </CODE><V:PASS>"}}
    checker = FakeChecker(ok_texts=[""])  # 就算 checker 对空程序判 ok 也不认
    samples = E.run_eval(_factory(outputs, []), prompts, E.EvalConfig(), checker)
    row = samples["unconstrained"][0]

    assert row["code_empty"] is True
    assert row["semantic_ok"] is False
    assert row["checker"] == "skipped"
    assert checker.checks == 0


# ---------------------------------------------------------------------------
# 5. 控制 token 密度
# ---------------------------------------------------------------------------
def test_control_density_counts_decisions_over_total():
    kinds = ["structure", "decision", "text", "text", "decision",
             "text", "text", "validation", "text", "text"]
    density = E.control_density(kinds)
    assert density["total_tokens"] == 10
    assert density["decision_tokens"] == 2
    assert density["control_tokens"] == 4
    assert density["decision_density"] == pytest.approx(0.2)
    assert density["control_density"] == pytest.approx(0.4)
    assert E.control_density([])["decision_density"] == 0.0


def test_density_uses_generator_token_kinds_in_run_eval():
    prompts = [{"id": "p", "task": "t", "expected_stdout": None, "covers": ""}]
    outputs = {"t": {"ids": [2, 9, 9, 9], "text": "abcd"}}
    samples = E.run_eval(_factory(outputs, []), prompts, E.EvalConfig(),
                         FakeChecker())
    row = samples["unconstrained"][0]
    assert row["density"]["decision_tokens"] == 1
    assert row["density"]["decision_density"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 6. 重复退化
# ---------------------------------------------------------------------------
def test_severe_repetition_is_detected():
    same = E.repetition_stats([9] * 20, min_run=6)
    assert same["longest_same_token_run"] == 20
    assert same["degenerate"] is True

    varied = E.repetition_stats(list(range(20)), min_run=6)
    assert varied["degenerate"] is False

    short_run = E.repetition_stats([9] * 4 + [1, 2, 3], min_run=6)
    assert short_run["degenerate"] is False


def test_low_diversity_repetition_is_detected_even_without_long_run():
    loop = [1, 2] * 10  # 没有长跑，但只有 2 个 token
    stats = E.repetition_stats(loop, min_run=6, distinct_floor=0.15)
    assert stats["degenerate"] is True


# ---------------------------------------------------------------------------
# 7. 反跑变红：把语义判据改成「只看 V:PASS」，守卫必须抓到
# ---------------------------------------------------------------------------
def _assert_no_free_pass(samples):
    """守卫：只要出现「V:PASS 但 checker 没放行却记成通过」，立刻炸。"""
    for row in samples["unconstrained"]:
        if row["semantic_ok"] and not row["check_pass"]:
            raise AssertionError(
                f"{row['id']} 把模型自写的 <V:PASS> 记成了语义通过")


def test_guard_passes_on_real_implementation():
    prompts = [{"id": "p", "task": "t", "expected_stdout": "1", "covers": ""}]
    outputs = {"t": {"ids": [1, 9, 3], "text": "<CODE>坏</CODE><V:PASS>"}}
    samples = E.run_eval(_factory(outputs, []), prompts, E.EvalConfig(),
                         FakeChecker())
    _assert_no_free_pass(samples)  # 真实现下必须不炸


def test_naive_vpass_semantics_makes_the_suite_red(monkeypatch):
    """把口径改成只看标签 → 守卫必须报错（这就是「反跑变红」）。"""
    def naive(*, metrics, check, expected_stdout):
        # 口径回潮：模型写了 <V:PASS> 就算通过
        return {"semantic_ok": bool(metrics.get("vpass_generated")),
                "reason": "naive_vpass", "stdout_match": None}

    monkeypatch.setattr(E, "verdict_for", naive)
    prompts = [{"id": "p", "task": "t", "expected_stdout": "1", "covers": ""}]
    outputs = {"t": {"ids": [1, 9, 3], "text": "<CODE>坏</CODE><V:PASS>"}}
    samples = E.run_eval(_factory(outputs, []), prompts, E.EvalConfig(),
                         FakeChecker())
    with pytest.raises(AssertionError):
        _assert_no_free_pass(samples)
