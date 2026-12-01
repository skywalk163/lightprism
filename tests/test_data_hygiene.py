# -*- coding: utf-8 -*-
"""T-0576 数据形态红线回归。

覆盖卡面五条：

1. **PASS 条件化**：渲染器不再写死 ``<V:PASS>``；没证据的样本不产出，
   ``light ai check`` 失败样本按真实诊断码映射成 ``<V:ERR=…>``。
2. **去重复**：token 预算配比，单样本最多 2 次；``decision_repeat=30`` 直接拒收。
3. **控制 token 归位**：``<CODE>…</CODE>`` 体内出现结构 / 决策 / 验证 token 即判违规。
4. **错误样本**：必须带真实诊断码 + 原始报错 + 证据字段；伪造/缺字段判失败。
5. **去污染**：与评测集 5-gram / 骨架重合超阈值的样本被剔除并列清单。

不依赖 torch：全部是纯标准库路径。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from lightprism.demo.train_demo import (
    FAIL_MIN_RATIO,
    MAX_SAMPLE_REPEAT,
    PASS_MAX_RATIO,
    DataHygieneError,
    audit_dataset,
    audit_sequences,
    code_skeleton,
    control_tokens_in_code,
    plan_repeats,
    render_sft_samples,
    render_translation_sequence,
    verdict_from_check,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "train_v2_hygiene"
EVAL = ROOT / "data" / "eval" / "unconstrained_tasks.json"


def _load_build_module():
    path = ROOT / "scripts" / "build_unified.py"
    spec = importlib.util.spec_from_file_location("t0576_build_unified", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


# ---- 1. PASS 条件化 -------------------------------------------------------
def test_verdict_requires_real_check():
    assert verdict_from_check({"ok": True, "diagnostics": []}) == "PASS"
    assert verdict_from_check({"ok": False, "diagnostics": [
        {"severity": "error", "code": "L2001", "message": "类型不匹配"}]}) == "ERR=TYPE_MISMATCH"
    assert verdict_from_check({"ok": False, "diagnostics": []}) == "ERR=CHECKER_FAIL"
    # 没有 ok 字段 = 没跑过 = 没有判决，绝不能兜底成 PASS
    assert verdict_from_check({"diagnostics": [{"severity": "error", "code": "L1001"}]}) is None
    assert verdict_from_check(None) is None


def test_translation_sequence_refuses_verdictless_records():
    rec = {"kind": "pair", "instruction": "翻译", "input": "print(1)", "output": "打印(1)"}
    with pytest.raises(DataHygieneError):
        render_translation_sequence(rec)

    ok = dict(rec, light_check={"ok": True, "diagnostics": []})
    assert render_translation_sequence(ok).rstrip().endswith("<V:PASS>")

    bad = dict(rec, light_check={"ok": False, "diagnostics": [
        {"severity": "error", "code": "L1001", "message": "括号不闭合"}]})
    text = render_translation_sequence(bad)
    assert text.rstrip().endswith("<V:ERR=SYNTAX>")
    assert "<V:PASS>" not in text


def test_sft_samples_use_evidence_not_hardcoded_pass(tmp_path: Path):
    rows_json = [
        # json 任务：答案本身是数据，构建期 json.loads 真跑 → PASS
        {"task": "输出 JSON", "steps": [{"decisions": {}, "code": '{"a": 1}', "validation": "PASS"}],
         "meta": {"category": "file_list", "format": "json"}},
    ]
    rows_code = [
        # light 代码任务：证据在 meta.light_ai_check 里，失败样本必须渲染成 ERR
        {"task": "写程序", "steps": [{"decisions": {}, "code": "设 甲 为 1", "validation": "PASS"}],
         "meta": {"category": "code", "format": "code",
                  "light_ai_check": {"ok": False, "diagnostics": [
                      {"severity": "error", "code": "L1001", "message": "坏语法"}]}}},
        # 没有证据 —— 不许发光，直接跳过
        {"task": "没钱没证据", "steps": [{"decisions": {}, "code": "设 乙 为 2", "validation": "PASS"}],
         "meta": {"category": "code", "format": "code"}},
    ]
    (tmp_path / "json_tasks.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_json), encoding="utf-8")
    (tmp_path / "code_tasks.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_code), encoding="utf-8")

    seqs = [text for _, text in render_sft_samples(tmp_path)]
    assert len(seqs) == 2, "缺证据的样本必须被跳过，而不是补一个 PASS"
    assert any(s.rstrip().endswith("<V:PASS>") for s in seqs)
    assert any(s.rstrip().endswith("<V:ERR=SYNTAX>") for s in seqs)


# ---- 2. 去重复 -----------------------------------------------------------
def test_plan_repeats_stays_within_two_and_drops_old_policy():
    plan = plan_repeats({"corpus": 1_000_000, "err": 100, "pair": 1_000,
                         "decision": 10, "sft": 10, "light_only": 10})
    assert max(plan.values()) <= MAX_SAMPLE_REPEAT
    assert plan["corpus"] == 1
    # 决策类 token 份额极低时也只允许 +1 次，不允许 30 倍
    assert plan["decision"] == 2


def test_audit_flags_repeat_over_limit():
    rows = [{"sample_id": "a", "kind": "err", "verdict": "FAIL", "text": "x", "repeat": 3},
            {"sample_id": "b", "kind": "err", "verdict": "FAIL", "text": "y", "repeat": 1}]
    audit = audit_sequences(rows)
    assert audit["max_repeat"] == 3
    assert any("最大重复" in p for p in audit["problems"])


# ---- 3. 控制 token 归位 ---------------------------------------------------
def test_control_tokens_inside_code_body_are_rejected():
    good = ("<FORMAT>err</FORMAT>\n<TASK>t</TASK>\n<D:EDIT=FR>\n<CODE>\n设 甲 为 1\n</CODE>\n"
            "<V:ERR=SYNTAX>\n")
    assert control_tokens_in_code(good) == []

    bad = ("<FORMAT>err</FORMAT>\n<TASK>t</TASK>\n<D:EDIT=FR>\n"
           "<CODE>\n设 甲 为 1\n<V:PASS>\n</CODE>\n<V:ERR=SYNTAX>\n")
    assert "<V:PASS>" in control_tokens_in_code(bad)

    # markers 形态的 <LIGHT> 段同样在管辖内
    light_bad = "<FORMAT>light</FORMAT>\n<TASK>t</TASK>\n<LIGHT>\n设 甲 为 1\n<D:EDIT=FR>\n<V:PASS>\n"
    assert "<D:EDIT=FR>" in control_tokens_in_code(light_bad)


def test_audit_flags_control_token_in_code():
    rows = [{"sample_id": "a", "kind": "err", "verdict": "FAIL",
             "text": "<CODE>\n设 甲 为 1\n<V:PASS>\n</CODE>\n<V:ERR=SYNTAX>", "repeat": 1}]
    audit = audit_sequences(rows)
    assert audit["control_in_code"] == 1
    assert any("控制 token" in p for p in audit["problems"])


# ---- 4. PASS/FAIL 比例与错误样本 -----------------------------------------
def test_audit_rejects_all_pass_dataset():
    rows = [{"sample_id": f"s{i}", "kind": "pair", "verdict": "PASS",
             "text": f"<CODE>\nx{i}\n</CODE>\n<V:PASS>", "repeat": 1} for i in range(10)]
    audit = audit_sequences(rows)
    assert audit["pass_ratio"] == 1.0
    assert any("PASS 占比 100%" in p for p in audit["problems"])


def test_audit_rejects_insufficient_fail_share():
    rows = [{"sample_id": f"p{i}", "kind": "pair", "verdict": "PASS",
             "text": f"<CODE>\nx{i}\n</CODE>\n<V:PASS>", "repeat": 1} for i in range(9)]
    rows += [{"sample_id": "f1", "kind": "err", "verdict": "ERR=RUNTIME",
              "text": "<CODE>\ny</CODE>\n<V:ERR=RUNTIME>", "repeat": 1}]
    audit = audit_sequences(rows)
    assert audit["fail_ratio"] < FAIL_MIN_RATIO
    assert any("FAIL 占比" in p for p in audit["problems"])


def test_err_records_need_real_code_and_message():
    build = _load_build_module()
    harvest = [
        # 真跑失败的记录：保留，验证码按码表映射
        {"ok": False, "code": "L3001", "message": "索引错误 列表索引越界", "stage": "运行",
         "mode": "run", "path": "examples/a.light", "mutation": "runtime_oob",
         "sha256": "a" * 64, "code_text": "设 甲 为 [1]\n打印(甲[9])"},
        # 只有 code 没有 message：伪造/残缺，剔除
        {"ok": False, "code": "D118", "message": "", "stage": "语法检查",
         "mode": "syntax", "sha256": "b" * 64, "code_text": "导入《tokenizer》"},
        # 通过的不算错误样本
        {"ok": True, "code": "", "message": "", "sha256": "c" * 64, "code_text": "设 甲 为 1"},
    ]
    records, stats = build.build_err_records(harvest)
    assert len(records) == 1
    assert records[0]["meta"]["diagnostic_code"] == "L3001"
    assert records[0]["steps"][0]["validation"] == "ERR=RUNTIME"
    assert records[0]["meta"]["evidence"]
    assert stats["no_message"] >= 1


def test_audit_dataset_requires_2000_real_errors(tmp_path: Path):
    ds = tmp_path / "ds"
    ds.mkdir()
    seq = [{"sample_id": "p", "kind": "pair", "verdict": "PASS",
            "text": "<CODE>\nx\n</CODE>\n<V:PASS>", "repeat": 1},
           {"sample_id": "f", "kind": "err", "verdict": "ERR=SYNTAX",
            "text": "<CODE>\ny</CODE>\n<V:ERR=SYNTAX>", "repeat": 1}]
    (ds / "sequences.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in seq), encoding="utf-8")
    err = [{"task": "修复", "steps": [{"decisions": {"EDIT": "FR"}, "code": "设 甲 为 (",
                                      "validation": "ERR=CHECKER_FAIL"}],
            "meta": {"diagnostic_code": "L0000", "stage": "语法检查",
                     "message": "输入意外结束", "evidence": "light ai check"}}]
    (ds / "err_tasks.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in err), encoding="utf-8")
    (ds / "manifest.json").write_text(json.dumps(
        {"build": {"source": "x"}, "max_sample_repeat": 1}), encoding="utf-8")

    audit = audit_dataset(ds, EVAL)
    assert audit["err"]["err_samples"] == 1
    assert any("错误样本" in p for p in audit["problems"])

    # 把 message 抽掉：即使条数够了也要判「编造/残缺」
    err[0]["meta"]["message"] = ""
    (ds / "err_tasks.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in err), encoding="utf-8")
    audit = audit_dataset(ds, EVAL)
    assert audit["err"]["err_invalid"] == 1


# ---- 5. 去污染 -----------------------------------------------------------
def test_eval_overlap_drops_and_lists():
    eval_text = "文件列表 = [\"delta.txt\", \"alpha.txt\"]，按字典序从小到大排序"
    polluted = f"<TASK>{eval_text}</TASK>\n<CODE>\n打印(1)\n</CODE>\n<V:PASS>"
    clean = "<TASK>打印九九乘法表</TASK>\n<CODE>\n设 甲 为 1\n</CODE>\n<V:PASS>"
    rows = [{"sample_id": "dirty", "kind": "pair", "verdict": "PASS",
             "text": polluted, "repeat": 1},
            {"sample_id": "clean", "kind": "pair", "verdict": "PASS",
             "text": clean, "repeat": 1}]
    audit = audit_sequences(rows, [eval_text])
    assert audit["overlap"]["five_gram_hits"] == 1
    assert any("重合率" in p for p in audit["problems"])
    assert audit["overlap"]["five_gram_examples"][0]["sample_id"] == "dirty"


def test_skeleton_normalizes_literals():
    left = code_skeleton('设 甲 为 [1, 2]\n打印(甲[0])')
    right = code_skeleton('设 乙 为 [7, 9]\n打印(乙[3])')
    assert left == right


# ---- 6. 真实数据集 / 报告（存在才跑）------------------------------------
@pytest.mark.skipif(not DATASET.is_dir(), reason="v2 数据集未构建（先跑 build_unified.py --build）")
def test_shipped_dataset_passes_all_red_lines():
    audit = audit_dataset(DATASET, EVAL)
    assert audit["problems"] == [], "\n".join(audit["problems"])
    m = audit["metrics"]
    assert m["pass_ratio"] <= PASS_MAX_RATIO
    assert m["fail_ratio"] >= FAIL_MIN_RATIO
    assert m["max_repeat"] <= MAX_SAMPLE_REPEAT
    assert m["control_in_code"] == 0
    assert m["overlap"]["hit_ratio"] < 0.05
    assert audit["err"]["err_samples"] >= 2000
    assert audit["err"]["err_invalid"] == 0
    man = audit["manifest"]
    assert man["ratios"]["pass"] <= PASS_MAX_RATIO
    assert man["max_sample_repeat"] <= MAX_SAMPLE_REPEAT


@pytest.mark.skipif(not DATASET.is_dir(), reason="v2 数据集未构建")
def test_report_has_required_numbers(tmp_path: Path):
    build = _load_build_module()
    audit = audit_dataset(DATASET, EVAL)
    report = tmp_path / "report.md"
    build.write_report(report, audit, audit["manifest"], DATASET)
    text = report.read_text(encoding="utf-8")
    for needle in ("PASS 占比", "FAIL 占比", "单样本最大重复", "代码体内控制 token",
                   "重合率", "错误样本"):
        assert needle in text
