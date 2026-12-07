# -*- coding: utf-8 -*-
"""T-0671：正文塌缩探针的单元测试（不需要 GPU / checkpoint）。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "probe_filler_collapse.py"

if not _SCRIPT.exists():  # pragma: no cover
    pytest.skip(f"缺少探针脚本：{_SCRIPT}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("probe_filler_collapse", _SCRIPT)
assert _spec and _spec.loader
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


# ---- 候选 C：extract_code 只取第一段 -------------------------------------
def test_extract_first_code_takes_only_first_segment():
    text = "<TASK>x</TASK>\n<CODE></CODE><CODE>print(1)\nprint(2)</CODE>\n<V:PASS>"
    assert probe.code_segments(text) == ["", "print(1)\nprint(2)"]
    assert probe.extract_first_code(text) == ""


def test_extract_first_code_single_segment_normal():
    assert probe.extract_first_code("<CODE>print(1)</CODE>") == "print(1)"
    assert probe.extract_first_code("<CODE>  </CODE>") == ""
    assert probe.extract_first_code("没有代码") == ""


def test_extract_first_code_matches_vocab_pipeline():
    """与 demo/eval_unconstrained.extract_code 同口径（同样只取第一段）。"""
    from lightprism.demo.eval_unconstrained import extract_code

    samples = [
        "<CODE>a</CODE>",
        "<CODE></CODE><CODE>b</CODE>",
        "<CODE>a</CODE>\n<CODE>b</CODE>",
        "<TASK>t</TASK><CODE>x=1</CODE><V:PASS>",
        "无标记",
    ]
    for s in samples:
        assert probe.extract_first_code(s) == extract_code(s), s


# ---- token 分类 -----------------------------------------------------------
def _classify(ids, kinds, texts):
    return probe.classify_ids(ids, kind_of=lambda i: kinds[i],
                              decode_one=lambda i: texts[i])


def test_classify_counts_and_whitespace():
    kinds = {1: "structure", 2: "structure", 3: "text", 4: "text", 9: "unk"}
    texts = {1: "<CODE>", 2: "</CODE>", 3: "print(1)\n", 4: "   ", 9: "?"}
    out = _classify([1, 3, 4, 2, 9], kinds, texts)
    assert out["total_tokens"] == 5
    assert out["kinds"] == {"structure": 2, "decision": 0, "validation": 0,
                            "unk": 1, "pad": 0, "text": 2}
    assert out["whitespace_token_ratio"] == pytest.approx(0.2)
    assert out["body_tokens"] == 1
    assert out["body_chars"] == len("print(1)\n")
    assert out["structure_ratio"] == pytest.approx(0.4)


def test_classify_longest_run_and_structure_runs():
    kinds = {1: "structure", 2: "structure", 3: "text"}
    texts = {1: "<CODE>", 2: "</CODE>", 3: "x"}
    out = _classify([2, 2, 2, 1, 1, 3, 2, 2], kinds, texts)
    assert out["longest_same_id_run"] == 3
    assert out["max_structure_run"] == 2  # 结构段1 / 文本 / 结构段2

    all_struct = _classify([2, 2, 2, 1, 1], kinds, texts)
    assert all_struct["max_structure_run"] == 1


def test_classify_digest_marks_controls_and_blank():
    kinds = {1: "structure", 3: "text", 4: "text"}
    texts = {1: "<CODE>", 3: "print(1)", 4: "\n"}
    out = _classify([1, 3, 4], kinds, texts)
    assert out["digest"][0].startswith("stru:")
    assert out["digest"][1].startswith("t:")
    assert out["digest"][2] == "␣"


def test_classify_pad_and_decision_kinds():
    kinds = {5: "pad", 6: "decision", 7: "validation"}
    texts = {5: "", 6: "<D:x>", 7: "<V:PASS>"}
    out = _classify([5, 6, 7], kinds, texts)
    assert out["kinds"]["pad"] == 1
    assert out["kinds"]["decision"] == 1
    assert out["kinds"]["validation"] == 1
    assert out["whitespace_token_ratio"] == 0.0


# ---- 摘要 ----------------------------------------------------------------
def _row(**kw):
    base = {"segments": 1, "n_open": 1, "n_close": 1, "first_len": 40,
            "all_len": 40, "max_seg_len": 40, "structure_ratio": 0.1,
            "whitespace_token_ratio": 0.1, "longest_same_id_run": 2,
            "truncated": False, "structure_ok": True}
    base.update(kw)
    return base


def test_summarize_counts_multi_segment_underestimate():
    rows = [
        _row(segments=2, n_open=2, n_close=2, first_len=0, all_len=120,
             max_seg_len=120, truncated=True),
        _row(),
    ]
    s = probe.summarize(rows)
    assert s["n"] == 2
    assert s["multi_segment_tasks"] == 1
    assert s["code_len_underestimate"] == 1
    assert s["first_seg_len_p50"] == 40  # 中位数取上中位：sorted([0, 40])[1]
    assert s["all_seg_len_p50"] == 120  # sorted([40, 120])[1]
    assert s["truncated_tasks"] == 1


def test_summarize_empty_and_mismatch():
    assert probe.summarize([]) == {"n": 0}
    s = probe.summarize([_row(n_open=2, n_close=1)])
    assert s["open_close_mismatch"] == 1


def test_selftest_entry_runs():
    assert probe.selftest() == 0


# ---- 词表 kind_of ---------------------------------------------------------
class _FakeVocab:
    structure = {"<CODE>": 0, "</CODE>": 1}
    decisions = {"<D:1>": 2}
    validations = {"<V:PASS>": 3}
    unk_id = 4
    pad_id = 5


class _FakeDecodeVocab:
    """与 ``DemoVocab.decode`` 同签名：吃 id 序列。"""
    _texts = {0: "<CODE>", 1: "</CODE>", 2: "print(1)", 3: "  "}

    def decode(self, ids):
        return "".join(self._texts[int(i)] for i in ids)


def test_make_decode_one_accepts_single_id():
    """回归：T-0671 首次真实探针把单 id 直接丢给 vocab.decode 导致 TypeError。"""
    decode_one = probe.make_decode_one(_FakeDecodeVocab())
    assert decode_one(0) == "<CODE>"
    assert decode_one(2) == "print(1)"
    assert decode_one(3) == "  "


def test_vocab_kind_of_classifies_all_slots():
    kind_of = probe.vocab_kind_of(_FakeVocab())
    assert kind_of(0) == "structure"
    assert kind_of(1) == "structure"
    assert kind_of(2) == "decision"
    assert kind_of(3) == "validation"
    assert kind_of(4) == "unk"
    assert kind_of(5) == "pad"
    assert kind_of(999) == "text"
