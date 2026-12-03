# -*- coding: utf-8 -*-
"""T-0612：Stage B 形态消融（提示同构 + 真证据负例）回归。

只覆盖代码契约，不跑训练：

1. ``prompt_style="task"`` 时训练序列从 ``<TASK>`` 开始，与评测 prompt 同构；
   默认 ``format`` 保持旧口径，不悄悄改历史数据。
2. 构建器三臂：S0 带 ``<FORMAT>``、S1 不带；S2 的 FAIL 占比 ≥0.30 且负例带证据。
3. 缺真证据负例时构建器拒绝产出 S2（不生成全 PASS 的假绿数据）。
4. 控制 token 字符占比超限的样本被审计拦下。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from lightprism.demo.train_demo import (
    prompt_spans,
    render_decision_sequence,
    render_translation_sequence,
)

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_stageb_ablation.py"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_stageb_ablation", BUILDER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _row(**kw):
    base = {
        "kind": "light",
        "instruction": "把两个数相加并输出",
        "light": "设 甲 为 1\n设 乙 为 2\n打印 甲 加 乙\n",
        "verdict": "PASS",
        "sha256": "abc123",
        "source": "test",
    }
    base.update(kw)
    return base


def test_task_style_matches_eval_prompt() -> None:
    text = render_translation_sequence(_row(), prompt_style="task")
    assert text.startswith("<TASK>"), text[:60]
    assert "<FORMAT>" not in text
    assert text.count("<CODE>") == 1 and text.count("</CODE>") == 1
    assert text.rstrip().endswith("<V:PASS>")


def test_default_style_keeps_format_prefix() -> None:
    text = render_translation_sequence(_row())
    assert text.startswith("<FORMAT>light</FORMAT>")
    assert "<TASK>" in text


def test_unknown_prompt_style_rejected() -> None:
    with pytest.raises(ValueError):
        render_translation_sequence(_row(), prompt_style="evalset")


def test_prompt_spans_still_mask_task_in_task_style() -> None:
    text = render_translation_sequence(_row(), prompt_style="task")
    spans = prompt_spans(text)
    start = text.index("<TASK>")
    end = text.index("</TASK>") + len("</TASK>")
    assert (start, end) in spans
    # 除 <TASK> 段外，不应还有 span 盖住 <CODE> 里的代码
    code_at = text.index("<CODE>")
    assert all(b <= code_at for a, b in spans if (a, b) != (start, end))


def test_builder_three_arms(tmp_path: Path) -> None:
    mod = _load_builder()
    src = tmp_path / "translation_tasks.jsonl"
    rows = [_row(sha256=f"p{i}", instruction=f"题目 {i}") for i in range(10)]
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")

    neg = tmp_path / "negatives.jsonl"
    negs = [
        _row(sha256="n1", verdict="FAIL", diagnostic_code="L3001",
             instruction="打印越界元素", light="打印(甲[9])"),
        _row(sha256="n2", verdict="FAIL", diagnostic_code="L3002",
             instruction="未定义变量", light="打印 未定义"),
    ]
    neg.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in negs),
                   encoding="utf-8")

    plans = mod.build(src, tmp_path / "out", negatives=neg, token_budget=1000)
    assert plans["S0"]["prompt_style"] == "format"
    assert plans["S1"]["prompt_style"] == "task"
    assert plans["S0"]["audit"]["redline_violations"], "S0 全 PASS 必须如实记为违规"
    assert plans["S2"]["audit"]["fail_ratio"] >= mod.FAIL_MIN_RATIO - 1e-9
    assert plans["S2"]["audit"]["pass_ratio"] <= mod.PASS_MAX_RATIO + 1e-9
    assert not plans["S2"]["audit"]["redline_violations"]

    def rows_of(arm: str):
        path = tmp_path / "out" / arm / "stage_b" / "translation_tasks.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    assert rows_of("S0")[0]["verdict"] in {"PASS", "FAIL"}
    fails = [r for r in rows_of("S2") if r["verdict"] == "FAIL"]
    assert fails, "S2 必须有 FAIL 负例"
    assert all(r["evidence"] for r in fails), "S2 每条 FAIL 负例必须带真证据"


def test_builder_refuses_s2_without_negatives(tmp_path: Path) -> None:
    mod = _load_builder()
    src = tmp_path / "translation_tasks.jsonl"
    src.write_text(json.dumps(_row(), ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(mod.AuditError):
        mod.build(src, tmp_path / "out", negatives=None, token_budget=1000)


def test_builder_rejects_control_heavy_sample(tmp_path: Path) -> None:
    mod = _load_builder()
    src = tmp_path / "translation_tasks.jsonl"
    src.write_text(json.dumps(_row(light="<V:PASS>" * 20), ensure_ascii=False) + "\n",
                   encoding="utf-8")
    with pytest.raises(mod.AuditError):
        mod.build_arm([mod._normalize(_row(light="<V:PASS>" * 20))], tmp_path / "out",
                      arm="S0", prompt_style="format", token_budget=1, source=src)


def test_selftest_entrypoint() -> None:
    mod = _load_builder()
    assert mod._selftest() == 0


# ---------------------------------------------------------------------------
# T-0612 S3：真实决策日志接入（<D:…> 监督）
# ---------------------------------------------------------------------------
def _decision_row(**kw):
    base = {
        "task_text": "把两个数相加",
        "decision_tokens": ["<D:PLAN=DIRECT>", "<D:EDIT=RW>", "<D:SAFE=L0>",
                            "<D:CTX=KEEP>", "<D:RETRY=NO>", "<D:NEXT=TEST>"],
        "validation_token_text": "<V:PASS>",
        "source": "设 甲 为 1\n打印 甲\n",
        "final_ok": True,
    }
    base.update(kw)
    return base


def test_decision_task_style_drops_format_prefix() -> None:
    text = render_decision_sequence(_decision_row(), prompt_style="task")
    assert text.startswith("<TASK>"), text[:60]
    assert "<FORMAT>" not in text
    assert text.count("<D:") == 6
    assert text.rstrip().endswith("<V:PASS>")


def test_builder_s3_carries_real_decisions(tmp_path: Path) -> None:
    mod = _load_builder()
    src = tmp_path / "translation_tasks.jsonl"
    rows = [_row(sha256=f"s{i}", instruction=f"题目 {i}") for i in range(6)]
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")
    dec = tmp_path / "decisions.jsonl"
    dec.write_text("".join(json.dumps(_decision_row(), ensure_ascii=False) + "\n"
                           for _ in range(3)), encoding="utf-8")

    plans = mod.build(src, tmp_path / "out", arms=("S3",), decisions=dec, token_budget=1000)
    assert plans["S3"]["prompt_style"] == "task"
    assert plans["S3"]["decisions_rows"] == 3
    copied = tmp_path / "out" / "S3" / "stage_b" / "decisions.jsonl"
    assert copied.read_bytes() == dec.read_bytes(), "决策日志原样拷贝，不许改写"
    data = tmp_path / "out" / "S3" / "stage_b" / "translation_tasks.jsonl"
    assert len(data.read_text(encoding="utf-8").splitlines()) == len(rows)


def test_builder_refuses_s3_without_decisions(tmp_path: Path) -> None:
    mod = _load_builder()
    src = tmp_path / "translation_tasks.jsonl"
    src.write_text(json.dumps(_row(), ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(mod.AuditError):
        mod.build(src, tmp_path / "out", arms=("S3",), decisions=None, token_budget=1000)