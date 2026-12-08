# -*- coding: utf-8 -*-
"""T-0715：长度分桶重采样 —— 只改 Stage B 的「代码长度混合比例」。

## 为什么

T-0709 量到训练池代码 token 中位数 909，**99.57% 的样本 >480**；L0 参考实现中位数 46
（19.8×）。模型在 480 步时只写到见过中位长度的 53%，长度先验判定「还远没到收尾」。
T-0630（提 `</CODE>` 权重）与 T-0700（解码侧守卫）都已证伪，所以这次只动**数据分布**。

## 怎么改（单一变量）

按代码 token 长度分桶（≤64 / 64–128 / 128–256 / 256–480 / >480），把短桶（≤480）的
占比抬到目标值；**其余一切不动**：token 预算、步数、seq-len、seed、structure_weight、
题面风格、checker、评测题、G2 门槛。

短桶样本天然很少（T-0709 实测约 0.43%），抬占比只能靠重复。重复过头会背题，
所以设 ``--max-repeat`` 上限；**达不到目标就如实报告实际值**，不许偷偷改目标。

本脚本只产出数据目录与清单，不训练、不评测。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "BUCKETS",
    "bucket_of",
    "summarize_buckets",
    "plan_mix",
    "read_jsonl",
    "build",
    "selftest",
]

#: 分桶上界（含）：(名称, 上界 token 数)。最后一桶是「无上界」。
BUCKETS = (
    ("le64", 64),
    ("64_128", 128),
    ("128_256", 256),
    ("256_480", 480),
)


def bucket_of(tokens: int) -> str:
    """按代码 token 数归桶；``>480`` 单独一桶。"""
    t = int(tokens)
    for name, upper in BUCKETS:
        if t <= upper:
            return name
    return "gt480"


def summarize_buckets(rows: Sequence[Dict[str, Any]],
                      lengths: Sequence[int]) -> Dict[str, Any]:
    counts: Dict[str, int] = {name: 0 for name, _ in BUCKETS}
    counts["gt480"] = 0
    tokens_by: Dict[str, int] = {k: 0 for k in counts}
    for row, n in zip(rows, lengths):
        key = bucket_of(n)
        counts[key] += 1
        tokens_by[key] += int(n)
    total = sum(counts.values())
    short = sum(counts[name] for name, _ in BUCKETS)
    return {
        "rows": total,
        "counts": counts,
        "tokens": tokens_by,
        "short_rows": short,
        "short_share": round(short / total, 6) if total else None,
        "code_tokens_mean": (round(sum(lengths) / len(lengths), 2)
                             if lengths else None),
    }


def plan_mix(short_pool: int, long_pool: int, *, total: int,
             target_short_share: float, max_repeat: int) -> Dict[str, Any]:
    """算「短桶要放多少行、长桶补多少行」，并如实报告上限是否触顶。

    返回值里 ``short_rows`` 是实际能放的行数：``min(目标, len(short_pool)*max_repeat)``，
    如果触顶就记 ``capped=True``，调用方与报告都必须写实际比例而不是目标比例。
    """
    if total <= 0:
        raise ValueError(f"total 必须为正，收到 {total}")
    if short_pool <= 0:
        return {"short_rows": 0, "long_rows": min(total, long_pool),
                "capped": True, "reason": "没有短桶样本",
                "target_short_share": target_short_share,
                "actual_short_share": 0.0}
    if long_pool <= 0:
        return {"short_rows": min(total, short_pool * max_repeat),
                "long_rows": 0, "capped": True, "reason": "没有长桶样本",
                "target_short_share": target_short_share,
                "actual_short_share": 1.0}
    want_short = int(round(total * float(target_short_share)))
    cap = int(short_pool) * max(1, int(max_repeat))
    capped = want_short > cap
    short_rows = min(want_short, cap)
    long_rows = total - short_rows
    return {
        "short_rows": short_rows,
        "long_rows": long_rows,
        "capped": bool(capped),
        "cap": cap,
        "reason": "" if not capped else "短桶样本不足，受 max_repeat 上限约束",
        "target_short_share": target_short_share,
        "actual_short_share": round(short_rows / total, 6),
        "repeat_per_short_row": round(short_rows / short_pool, 3),
        "target_total": total,
    }


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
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
                rows.append(row)
    return rows


def _code_of(row: Dict[str, Any]) -> str:
    for key in ("light", "code"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def build(source: str | Path, out_dir: str | Path,
          encode: Callable[[str], List[int]], *,
          target_short_share: float = 0.25, max_repeat: int = 30,
          seed: int = 20261112, total: int = 0,
          decisions: Optional[str | Path] = None) -> Dict[str, Any]:
    """产出重采样后的 ``translation_tasks.jsonl`` 与清单。"""
    rows = read_jsonl(source)
    if not rows:
        raise SystemExit(f"源文件没有样本：{source}")
    lengths = [len(encode(_code_of(r))) for r in rows]
    base_stats = summarize_buckets(rows, lengths)

    short_idx = [i for i, n in enumerate(lengths) if n <= 480]
    long_idx = [i for i, n in enumerate(lengths) if n > 480]
    n_total = int(total) if int(total) > 0 else len(rows)
    plan = plan_mix(len(short_idx), len(long_idx), total=n_total,
                    target_short_share=target_short_share,
                    max_repeat=max_repeat)

    rng = random.Random(int(seed))
    picked: List[Dict[str, Any]] = []
    # 短桶：有放回抽，尽量均摊（先轮一遍再重复），避免同一条连续刷屏
    if short_idx and plan["short_rows"]:
        order: List[int] = []
        while len(order) < plan["short_rows"]:
            block = list(short_idx)
            rng.shuffle(block)
            order.extend(block)
        picked.extend(rows[i] for i in order[:plan["short_rows"]])
    if long_idx and plan["long_rows"]:
        order_l: List[int] = []
        while len(order_l) < plan["long_rows"]:
            block = list(long_idx)
            rng.shuffle(block)
            order_l.extend(block)
        picked.extend(rows[i] for i in order_l[:plan["long_rows"]])
    rng.shuffle(picked)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "translation_tasks.jsonl"
    with dst.open("w", encoding="utf-8", newline="\n") as fh:
        for row in picked:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    if decisions:
        src_dec = Path(decisions)
        if src_dec.is_file():
            (out / "decisions.jsonl").write_bytes(src_dec.read_bytes())

    out_lengths = [len(encode(_code_of(r))) for r in picked]
    out_stats = summarize_buckets(picked, out_lengths)
    manifest = {
        "task": "T-0715",
        "source": str(source),
        "out": str(dst),
        "seed": int(seed),
        "max_repeat": int(max_repeat),
        "target_short_share": float(target_short_share),
        "plan": plan,
        "source_stats": base_stats,
        "output_stats": out_stats,
        "decisions_copied": bool(decisions and Path(decisions).is_file()),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------
def selftest() -> int:
    assert bucket_of(0) == "le64"
    assert bucket_of(64) == "le64"
    assert bucket_of(65) == "64_128"
    assert bucket_of(128) == "64_128"
    assert bucket_of(300) == "256_480"
    assert bucket_of(480) == "256_480"
    assert bucket_of(481) == "gt480"

    rows = [{"light": "x" * 10}, {"light": "y" * 200}, {"light": "z" * 900}]
    stats = summarize_buckets(rows, [10, 200, 900])
    assert stats["rows"] == 3
    assert stats["counts"]["le64"] == 1
    assert stats["counts"]["128_256"] == 1
    assert stats["counts"]["gt480"] == 1
    assert stats["short_rows"] == 2

    # 短桶够：按目标分配
    p = plan_mix(1000, 5000, total=1000, target_short_share=0.25, max_repeat=10)
    assert p["short_rows"] == 250 and p["long_rows"] == 750
    assert p["capped"] is False
    assert p["actual_short_share"] == 0.25

    # 短桶不够：触顶并如实报告
    p2 = plan_mix(10, 5000, total=1000, target_short_share=0.50, max_repeat=3)
    assert p2["capped"] is True
    assert p2["short_rows"] == 30
    assert p2["actual_short_share"] == 0.03
    assert p2["repeat_per_short_row"] == 3.0

    # 没有短桶
    p3 = plan_mix(0, 100, total=50, target_short_share=0.5, max_repeat=5)
    assert p3["short_rows"] == 0 and p3["capped"] is True

    print("selftest ok：分桶/统计/混合计划（含触顶与缺桶）4 组断言通过")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-0715 长度分桶重采样")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--source", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--vocab", default="data/unified/vocab_4096.json")
    ap.add_argument("--target-short-share", type=float, default=0.25)
    ap.add_argument("--max-repeat", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--total", type=int, default=0,
                    help="输出样本条数，0 = 与源文件一致")
    ap.add_argument("--decisions", default="")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.source or not args.out:
        ap.error("需要 --source 与 --out")

    from lightprism.demo.train_demo import load_demo_vocab

    vocab = load_demo_vocab(args.vocab)
    manifest = build(args.source, args.out, vocab.encode,
                     target_short_share=float(args.target_short_share),
                     max_repeat=int(args.max_repeat), seed=int(args.seed),
                     total=int(args.total),
                     decisions=(args.decisions or None))
    print("MANIFEST " + json.dumps(
        {k: manifest[k] for k in ("plan", "source_stats", "output_stats")},
        ensure_ascii=False), flush=True)
    print(f"[写入] {manifest['out']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
