# -*- coding: utf-8 -*-
"""T-0671 · 正文塌缩定位探针：480 token 只产出 51 字符，为什么？

本探针**不执行**模型生成的代码（沿用 T-0629 的做法），只做三件事：

1. 把生成结果按 token 类别拆开：``structure`` / ``decision`` / ``validation`` /
   ``unk`` / ``pad`` / ``text-空白`` / ``text-正文``；
2. 统计 ``<CODE>`` / ``</CODE>`` 的出现次数与段数，回答「51 字符是模型只写了 51 字符，
   还是 ``extract_code`` 在多个代码段里只取了第一段」；
3. 落每题的符号化 token 摘要（前 48 / 后 48），用于看有没有「早退 + 填充」的循环形态。

## 三个候选原因（T-0671 卡面）

- **A 早退填充**：吐完 ``</CODE>`` 继续吐结构 token / 空白 / ``<V:…>``，或反复开合代码段。
- **B 词表填充 token**：成片的空白型文本 token 被当成廉价续写单位。
- **C 度量假象**：``extract_code`` 用 ``re.search`` 只取第一个 ``<CODE>…</CODE>``，
  多段输出时长度被低估。

``--selftest`` 不需要 GPU、不需要 checkpoint，跑纯文本与纯 id 的分类逻辑。
真实探针用法：

    python scripts/probe_filler_collapse.py --ckpt out/S3W/model.pt --label S3W \\
        --tasks data/eval/ladder --level L0 --limit 20 --budget 480 \\
        --out out/S3W/filler_L0_480_constrained.json

红线：每次探针必须给**不同**的 ``--out``（T-0630 因三次探针共用一个文件名丢了行级数据）。
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

#: 与 ``demo/eval_unconstrained.py`` 的 ``_CODE_RE`` 完全同构（非贪婪、跨行）。
CODE_RE = re.compile(r"<CODE>(.*?)</CODE>", re.S)

#: 空白型文本 token 判定：整段只由空白字符组成。
_WS_RE = re.compile(r"^\s*$")

_KINDS = ("structure", "decision", "validation", "unk", "pad", "text")


def code_segments(text: str) -> List[str]:
    """按出现顺序返回所有 ``<CODE>…</CODE>`` 段的内容（不去空白）。"""
    return CODE_RE.findall(text or "")


def extract_first_code(text: str) -> str:
    """复刻 ``eval_unconstrained.extract_code``：只取**第一个**代码段。"""
    segs = code_segments(text)
    return segs[0].strip() if segs else ""


def classify_ids(ids: Sequence[int], *,
                 kind_of: Callable[[int], str],
                 decode_one: Callable[[int], str],
                 digest_len: int = 48) -> Dict[str, Any]:
    """按 token 类别统计一段生成序列。

    ``kind_of`` 返回 ``structure`` / ``decision`` / ``validation`` / ``unk`` /
    ``pad`` / ``text`` 之一；``decode_one`` 把单个 id 还原成文本片段。
    """
    counts = {k: 0 for k in _KINDS}
    ws_tokens = 0
    body_tokens = 0
    body_chars = 0
    ws_chars = 0
    longest_run = 0
    run = 1
    prev = None
    structure_runs = 0
    in_structure_run = False
    symbols: List[str] = []

    for idx, tid in enumerate(ids):
        tid = int(tid)
        kind = kind_of(tid)
        if kind not in counts:
            kind = "unk" if kind not in _KINDS else kind
        counts[kind] += 1

        if kind == "text":
            piece = decode_one(tid)
            if _WS_RE.match(piece or ""):
                ws_tokens += 1
                ws_chars += len(piece or "")
            else:
                body_tokens += 1
                body_chars += len(piece or "")

        # 同一 id 的最长连跑（退化复读的信号）
        if prev is not None and tid == prev:
            run += 1
        else:
            run = 1
        prev = tid
        longest_run = max(longest_run, run)

        # 连续结构 token 段数（<CODE></CODE><CODE></CODE> 这种开合循环）
        if kind == "structure":
            if not in_structure_run:
                structure_runs += 1
                in_structure_run = True
        else:
            in_structure_run = False

        if idx < digest_len or idx >= len(ids) - digest_len:
            symbols.append(_symbol(tid, kind, decode_one))

    total = len(ids)
    return {
        "total_tokens": total,
        "kinds": counts,
        "structure_ratio": round(counts["structure"] / total, 4) if total else 0.0,
        "whitespace_token_ratio": round(ws_tokens / total, 4) if total else 0.0,
        "whitespace_chars": ws_chars,
        "body_tokens": body_tokens,
        "body_chars": body_chars,
        "longest_same_id_run": longest_run,
        "max_structure_run": structure_runs,
        "digest": symbols,
    }


def _symbol(tid: int, kind: str, decode_one: Callable[[int], str]) -> str:
    if kind == "text":
        piece = decode_one(tid)
        if _WS_RE.match(piece or ""):
            return "␣" if piece else "∅"
        head = (piece or "")[:12].replace("\n", "⏎")
        return f"t:{head}"
    return f"{kind[:4]}:{tid}"


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """把逐题结果压成一张表要用的数字。"""
    n = len(rows)
    if not n:
        return {"n": 0}

    def p50(vals: Iterable[int]) -> int:
        vals = sorted(int(v) for v in vals)
        return vals[len(vals) // 2] if vals else 0

    return {
        "n": n,
        "multi_segment_tasks": sum(1 for r in rows if r["segments"] > 1),
        "zero_segment_tasks": sum(1 for r in rows if r["segments"] == 0),
        "open_close_mismatch": sum(1 for r in rows if r["n_open"] != r["n_close"]),
        "first_seg_len_p50": p50(r["first_len"] for r in rows),
        "all_seg_len_p50": p50(r["all_len"] for r in rows),
        "max_seg_len_p50": p50(r["max_seg_len"] for r in rows),
        "structure_ratio_mean": round(
            sum(r["structure_ratio"] for r in rows) / n, 4),
        "whitespace_token_ratio_mean": round(
            sum(r["whitespace_token_ratio"] for r in rows) / n, 4),
        "longest_same_id_run_max": max(r["longest_same_id_run"] for r in rows),
        "truncated_tasks": sum(1 for r in rows if r["truncated"]),
        "structure_ok_tasks": sum(1 for r in rows if r["structure_ok"]),
        "code_len_underestimate": sum(
            1 for r in rows if r["all_len"] > r["first_len"]),
    }


def make_decode_one(vocab: Any) -> Callable[[int], str]:
    """``DemoVocab.decode`` 吃的是 id 序列，这里包成单 id → 文本。"""
    def decode_one(tid: int) -> str:
        return vocab.decode([int(tid)])

    return decode_one


# --------------------------------------------------------------------------
# 真实探针
# --------------------------------------------------------------------------
def vocab_kind_of(vocab: Any) -> Callable[[int], str]:
    """用 ``DemoVocab`` 的布局构造 ``kind_of``。"""
    structure = set(vocab.structure.values())
    decisions = set(vocab.decisions.values())
    validations = set(vocab.validations.values())
    unk_id = int(getattr(vocab, "unk_id", -1))
    pad_id = int(getattr(vocab, "pad_id", -2))

    def kind_of(tid: int) -> str:
        if tid in structure:
            return "structure"
        if tid in decisions:
            return "decision"
        if tid in validations:
            return "validation"
        if tid == unk_id:
            return "unk"
        if tid == pad_id:
            return "pad"
        return "text"

    return kind_of


def run_probe(ckpt: str, tasks_dir: str, level: str, limit: int, budget: int,
              out_path: str, *, constrain: bool = True) -> Dict[str, Any]:
    from lightprism.demo.eval_ladder import load_tasks
    from lightprism.demo.infer_demo import load_demo_generator

    tasks = [t for t in load_tasks(tasks_dir) if t["level"] == level][:limit]
    if not tasks:
        raise SystemExit(f"没有题目：{tasks_dir} {level}")

    gen = load_demo_generator(ckpt, max_new_tokens=budget,
                              constrain_structure=constrain)
    kind_of = vocab_kind_of(gen.vocab)
    decode_one = make_decode_one(gen.vocab)

    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, task in enumerate(tasks, 1):
        out = gen.generate(task.get("prompt", ""), max_new_tokens=budget)
        ids = list(out.get("ids") or [])
        text = str(out.get("text") or "")
        segs = code_segments(text)
        cls = classify_ids(ids, kind_of=kind_of, decode_one=decode_one)
        rows.append({
            "id": task.get("id"),
            "structure_ok": bool(out.get("structure_ok")),
            "truncated": bool(out.get("truncated")),
            "generated_tokens": int(out.get("generated_tokens") or len(ids)),
            "segments": len(segs),
            "n_open": text.count("<CODE>"),
            "n_close": text.count("</CODE>"),
            "first_len": len((segs[0] if segs else "").strip()),
            "all_len": len("".join(s.strip() for s in segs)),
            "max_seg_len": max((len(s.strip()) for s in segs), default=0),
            "first_seg_empty": bool(segs) and not segs[0].strip(),
            **{k: v for k, v in cls.items() if k != "digest"},
            "digest_head": cls["digest"][:48],
            "digest_tail": cls["digest"][48:],
        })
        if i % 5 == 0:
            print(f"  …{i}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)

    summary = summarize(rows)
    bundle = {
        "ckpt": ckpt,
        "level": level,
        "budget": budget,
        "constrain": constrain,
        "tasks_dir": tasks_dir,
        "elapsed_s": round(time.time() - t0, 1),
        "summary": summary,
        "rows": rows,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(
        json.dumps(bundle, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"[写入] {out_path}", flush=True)
    return bundle


# --------------------------------------------------------------------------
# selftest：不需要 GPU / checkpoint
# --------------------------------------------------------------------------
def selftest() -> int:
    # 1) 多段代码：extract_code 只取第一段（候选 C 的最小复现）
    text = "<TASK>x</TASK>\n<CODE></CODE><CODE>print(1)\nprint(2)</CODE>\n<V:PASS>"
    segs = code_segments(text)
    assert len(segs) == 2, segs
    assert extract_first_code(text) == "", repr(extract_first_code(text))
    assert len("".join(s.strip() for s in segs)) == 17

    # 2) 单段正常
    ok = "<CODE>print(1)</CODE>"
    assert extract_first_code(ok) == "print(1)"

    # 3) 分类：结构 / 文本 / 空白 / unk
    fake_kind = {1: "structure", 2: "structure", 3: "text", 4: "text", 9: "unk"}
    fake_dec = {1: "<CODE>", 2: "</CODE>", 3: "print(1)\n", 4: "   ", 9: "?"}

    cls = classify_ids([1, 3, 4, 2, 9], kind_of=lambda i: fake_kind[i],
                       decode_one=lambda i: fake_dec[i])
    assert cls["total_tokens"] == 5
    assert cls["kinds"]["structure"] == 2
    assert cls["kinds"]["text"] == 2
    assert cls["kinds"]["unk"] == 1
    assert cls["whitespace_token_ratio"] == 0.2, cls["whitespace_token_ratio"]
    assert cls["body_tokens"] == 1
    assert cls["longest_same_id_run"] == 1

    # 4) 连跑与结构段数
    cls2 = classify_ids([2, 2, 2, 1, 1, 2, 2], kind_of=lambda i: fake_kind[i],
                        decode_one=lambda i: fake_dec[i])
    assert cls2["longest_same_id_run"] == 3
    assert cls2["max_structure_run"] == 1  # 全是结构 token：只有 1 个连续段
    cls3 = classify_ids([1, 3, 2], kind_of=lambda i: fake_kind[i],
                        decode_one=lambda i: fake_dec[i])
    assert cls3["max_structure_run"] == 2  # 结构-文本-结构：2 个连续段

    # 5) 摘要：多段题会被记为长度低估
    rows = [
        {"segments": 2, "n_open": 2, "n_close": 2, "first_len": 0, "all_len": 15,
         "max_seg_len": 15, "structure_ratio": 0.2, "whitespace_token_ratio": 0.1,
         "longest_same_id_run": 2, "truncated": True, "structure_ok": True},
        {"segments": 1, "n_open": 1, "n_close": 1, "first_len": 40, "all_len": 40,
         "max_seg_len": 40, "structure_ratio": 0.15, "whitespace_token_ratio": 0.2,
         "longest_same_id_run": 4, "truncated": False, "structure_ok": True},
    ]
    s = summarize(rows)
    assert s["multi_segment_tasks"] == 1, s
    assert s["code_len_underestimate"] == 1, s
    assert s["first_seg_len_p50"] == 40, s
    assert s["all_seg_len_p50"] == 40, s
    print("selftest ok：多段/空白/连跑/摘要 5 组断言通过")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-0671 正文塌缩定位探针")
    ap.add_argument("--ckpt")
    ap.add_argument("--label", default="")
    ap.add_argument("--tasks", default="data/eval/ladder")
    ap.add_argument("--level", default="L0")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--budget", type=int, default=480)
    ap.add_argument("--out")
    ap.add_argument("--free", action="store_true",
                    help="关掉结构约束（自由解码对照）")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not (args.ckpt and args.out):
        ap.error("真实探针需要 --ckpt 与 --out；只想自检请加 --selftest")
    run_probe(args.ckpt, args.tasks, args.level, args.limit, args.budget,
              args.out, constrain=not args.free)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
