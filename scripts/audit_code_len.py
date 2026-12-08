# -*- coding: utf-8 -*-
"""T-0709：收尾长度先验审计 —— 训练语料的代码长度 vs 评测的 480 预算。

## 为什么要这一步

T-0701 量出根因形状：``</CODE>`` 最好名次 2–16、21/23 题进过前 5，但 **0 次 rank-1、
0 次自然收尾**，末步还差 4.2–18.8 个 logit。T-0630 已证伪「提 `</CODE>` 权重」。
所以在动训练之前必须先分清：

* **长度先验**：训练样本的代码普遍远长于 480 token，模型认为「还没到该收尾的位置」；
* **收尾位置先验**：收尾总是紧跟训练里那种语义边界，与评测题的边界不同；
* **预算口径**：训练窗口 ``--seq-len 1024`` 与评测 480 的对应关系。

三者修法完全不同（改长度分布 / 改收尾位置监督 / 改预算或窗口），不能混着改。

## 本脚本只读

统计每条样本的「代码 token 数」「整条序列 token 数」与分位数、超预算占比；
不写数据、不改训练、不碰解码。分词用 ``DemoVocab``（与训练/推理同一套贪心最长匹配）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "render_seq",
    "code_of",
    "length_stats",
    "share_over",
    "audit_jsonl",
    "audit_ladder",
    "summarize_audit",
    "selftest",
]

#: 评测口径的生成预算（与 T-0671 / T-0700 / T-0701 一致）。
EVAL_BUDGET = 480


def iter_jsonl(path: str | Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def code_of(row: Dict[str, Any]) -> str:
    """训练样本里的代码字段：v2 口径叫 ``light``，老口径叫 ``code``。"""
    for key in ("light", "code"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def instruction_of(row: Dict[str, Any]) -> str:
    for key in ("instruction", "task", "prompt"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def render_seq(row: Dict[str, Any]) -> str:
    """与 ``make_v2_train_data.render_stage_a`` 同格式的整条序列。"""
    return (
        "<FORMAT>code</FORMAT>\n"
        f"<TASK>{instruction_of(row)}</TASK>\n"
        f"<CODE>\n{code_of(row)}\n</CODE>\n"
        "<V:PASS>\n"
    )


def _pctl(xs: Sequence[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(float(x) for x in xs)
    if len(s) == 1:
        return round(s[0], 2)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    f = pos - lo
    return round(s[lo] * (1 - f) + s[hi] * f, 2)


def length_stats(values: Sequence[float]) -> Dict[str, Any]:
    xs = list(values)
    if not xs:
        return {"n": 0, "p10": None, "p50": None, "p90": None, "p99": None,
                "max": None, "mean": None}
    return {
        "n": len(xs),
        "p10": _pctl(xs, 0.10),
        "p50": _pctl(xs, 0.50),
        "p90": _pctl(xs, 0.90),
        "p99": _pctl(xs, 0.99),
        "max": round(max(xs), 2),
        "mean": round(sum(xs) / len(xs), 2),
    }


def share_over(values: Sequence[float], threshold: float) -> Optional[float]:
    xs = list(values)
    if not xs:
        return None
    return round(sum(1 for v in xs if v > threshold) / len(xs), 4)


def audit_jsonl(path: str | Path, encode: Callable[[str], List[int]],
                *, limit: int = 0,
                thresholds: Sequence[int] = (100, 200, 300, 480, 960)
                ) -> Dict[str, Any]:
    """统计一个训练 jsonl 的代码长度 / 序列长度分布。

    长度统计只在**真的有代码**的行上算：语料里混着 ``kind=pair`` 的翻译样本
    （只有 instruction/input/output，渲染出来是 ``<FORMAT>translate</FORMAT>``，
    没有 ``<CODE>…</CODE>``）。把这些空行计入分母会把 p50 压成 0，得出「训练代码很短」
    的错误结论；它们真正的意义是「不提供收尾监督的样本占比」，单独报。
    """
    code_tokens: List[int] = []
    seq_tokens: List[int] = []
    empty_code = 0
    total = 0
    for row in iter_jsonl(path):
        total += 1
        if limit and total > int(limit):
            total -= 1
            break
        code = code_of(row)
        if not code:
            empty_code += 1
            continue
        code_tokens.append(len(encode(code)))
        seq_tokens.append(len(encode(render_seq(row))))
    rows_with_code = len(code_tokens)
    return {
        "path": str(path),
        "rows_scanned": total,
        "rows_with_code": rows_with_code,
        "rows_without_code": empty_code,
        "code_row_share": (round(rows_with_code / total, 4) if total else None),
        "code_tokens": length_stats(code_tokens),
        "seq_tokens": length_stats(seq_tokens),
        "code_over": {str(t): share_over(code_tokens, t) for t in thresholds},
        "seq_over": {str(t): share_over(seq_tokens, t) for t in thresholds},
        "code_share_of_seq_p50": _pctl(
            [c / s for c, s in zip(code_tokens, seq_tokens) if s], 0.5),
    }


def audit_ladder(path: str | Path, encode: Callable[[str], List[int]],
                 *, thresholds: Sequence[int] = (100, 200, 300, 480, 960)
                 ) -> Dict[str, Any]:
    """评测题参考实现（``reference``）的长度分布：模型「该写多长」的期望值。"""
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = blob.get("tasks") if isinstance(blob, dict) else blob
    refs = [str(t.get("reference") or "") for t in (tasks or [])]
    toks = [len(encode(r)) for r in refs]
    return {
        "path": str(path),
        "n_tasks": len(refs),
        "empty_reference": sum(1 for r in refs if not r.strip()),
        "reference_tokens": length_stats(toks),
        "reference_over": {str(t): share_over(toks, t) for t in thresholds},
    }


def summarize_audit(train: Dict[str, Any], ladder: Dict[str, Any],
                    *, budget: int = EVAL_BUDGET) -> Dict[str, Any]:
    """把训练分布与评测期望放一起，回答「480 步时是否本就处在正常长度区间」。"""
    code_p50 = (train.get("code_tokens") or {}).get("p50")
    ref_p50 = (ladder.get("reference_tokens") or {}).get("p50")
    over = (train.get("code_over") or {}).get(str(budget))
    return {
        "train_code_p50": code_p50,
        "ladder_reference_p50": ref_p50,
        "ratio_train_over_ladder": (round(code_p50 / ref_p50, 2)
                                    if code_p50 and ref_p50 else None),
        "train_code_share_over_budget": over,
        "train_code_share_over_budget_pct": (round(over * 100, 1)
                                             if over is not None else None),
        "budget": budget,
        "verdict_hint": (
            "长度先验成立" if (code_p50 and code_p50 > budget * 0.9) else
            "长度先验不足以解释" if (code_p50 and code_p50 < budget * 0.5) else
            "边界情形"),
    }


# --------------------------------------------------------------------------
# selftest：合成样本，不需要 checkpoint / GPU
# --------------------------------------------------------------------------
def selftest() -> int:
    rows = [
        {"instruction": "a", "light": "x" * 10},
        {"instruction": "bb", "light": "y" * 300},
        {"instruction": "", "light": ""},
        {"task": "ccc", "code": "z" * 1000},
    ]
    stats = length_stats([10, 300, 0, 1000])
    assert stats["n"] == 4
    assert stats["p50"] == 155.0, stats
    assert stats["max"] == 1000
    assert share_over([10, 300, 0, 1000], 300) == 0.25
    assert share_over([], 100) is None

    assert code_of(rows[0]) == "x" * 10
    assert code_of(rows[3]) == "z" * 1000       # 老口径 code 字段
    assert instruction_of(rows[3]) == "ccc"
    seq = render_seq(rows[0])
    assert "<CODE>\n" + "x" * 10 + "\n</CODE>\n<V:PASS>\n" in seq
    assert seq.startswith("<FORMAT>code</FORMAT>\n<TASK>a</TASK>\n")

    train = {"code_tokens": {"p50": 700.0}, "code_over": {"480": 0.62}}
    ladder = {"reference_tokens": {"p50": 40.0}}
    s = summarize_audit(train, ladder)
    assert s["ratio_train_over_ladder"] == 17.5
    assert s["train_code_share_over_budget_pct"] == 62.0
    assert s["verdict_hint"] == "长度先验成立"

    s2 = summarize_audit({"code_tokens": {"p50": 120.0},
                          "code_over": {"480": 0.0}},
                         {"reference_tokens": {"p50": 40.0}})
    assert s2["verdict_hint"] == "长度先验不足以解释"

    print("selftest ok：区间统计/占比/字段兼容/渲染格式/结论提示 5 组断言通过")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-0709 收尾长度先验审计")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--jsonl", action="append", default=[],
                    help="训练 jsonl，可重复")
    ap.add_argument("--ladder", action="append", default=[],
                    help="评测 ladder json（L0/L1…），可重复")
    ap.add_argument("--vocab", default="data/unified/vocab_4096.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=int, default=EVAL_BUDGET)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    from lightprism.demo.train_demo import load_demo_vocab

    vocab = load_demo_vocab(args.vocab)
    encode = vocab.encode

    bundle: Dict[str, Any] = {"vocab": args.vocab, "budget": int(args.budget),
                              "train": [], "ladder": [], "summary": []}
    for path in args.jsonl:
        train = audit_jsonl(path, encode, limit=int(args.limit))
        bundle["train"].append(train)
        print("TRAIN " + json.dumps(train, ensure_ascii=False), flush=True)
    for path in args.ladder:
        lad = audit_ladder(path, encode)
        bundle["ladder"].append(lad)
        print("LADDER " + json.dumps(lad, ensure_ascii=False), flush=True)

    if bundle["train"] and bundle["ladder"]:
        train0 = bundle["train"][0]
        for lad in bundle["ladder"]:
            summ = summarize_audit(train0, lad, budget=int(args.budget))
            summ["train_path"] = train0["path"]
            summ["ladder_path"] = lad["path"]
            bundle["summary"].append(summ)
            print("SUMMARY " + json.dumps(summ, ensure_ascii=False), flush=True)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(bundle, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        print(f"[写入] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
