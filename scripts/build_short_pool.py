# -*- coding: utf-8 -*-
"""T-0721：短解池扩容 —— 从重建的 v2 已验证池里回收 ≤480 token 的样本，并入 Stage B。

## 为什么

T-0715 把短桶从 0.43% 重复到 12.91%，自然收尾只从 3/30 挪到 5/30。根因是**短样本池只有 152 行**：
重复 30 次只是把 5 条模板刷屏（30 题去重只剩 18 个指纹），没有增加多样性。
本脚本不改训练/解码，只把「短代码从哪来」换掉：从 v2 池（构建期 108,011 次真跑验证 100% 通过）
里筛出 ≤480 token 且有 `evidence.ok` 的样本，按来源/类别配额去重后并入 Stage B。

## 口径

* 短解只回收 `evidence.ok` 的样本，**不伪造、不截断长代码**；
* 总行数固定（默认 35,325，与 T-0715 同口径），短桶目标占比 25%，达不到就报 `capped`；
* 单一来源占比 ≤ ``--max-source-share``（默认 0.35，沿用 T-0576 的 `MAX_CONTROL_SHARE` 口径）；
* 单一类别占比 ≤ ``--max-category-share``（默认 0.35）；
* 抽样固定 seed，两次运行输出 byte-identical。

用法::

    python scripts/build_short_pool.py --audit --samples data/train_v2_rebuild/samples.jsonl
    python scripts/build_short_pool.py --samples data/train_v2_rebuild/samples.jsonl \
        --base-stage-b out/ablation_data/S3/stage_b/translation_tasks.jsonl \
        --out out/shortpool_data/short025 --target-short-share 0.25 --seed 20261112
    python scripts/build_short_pool.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

#: 与 T-0579 的 Stage B 口径一致；syntax_synth 原本只进 Stage A，本次作为短解来源引入。
STAGE_B_SOURCES = ("task_program", "decision_err", "translation", "light_source")
SYNTH_SOURCE = "syntax_synth"
#: 优先用「真任务」来源，合成语法源只用来补足额度。
SOURCE_PRIORITY = ("task_program", "translation", "light_source", "decision_err", SYNTH_SOURCE)

#: 短代码的硬定义：代码 token ≤ 480（与 T-0709/T-0715 的预算一致，不许放宽）。
SHORT_MAX_TOKENS = 480

Encode = Callable[[str], Sequence[Any]]

BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("le64", 0, 64),
    ("64_128", 65, 128),
    ("128_256", 129, 256),
    ("256_480", 257, 480),
    ("gt480", 481, 10 ** 9),
)


def bucket_of(tokens: int) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= tokens <= hi:
            return name
    raise ValueError(f"非法 token 数：{tokens}")


def iter_jsonl(path: str | Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------- 收集
def collect_short(samples_path: str | Path, encode: Encode,
                  max_tokens: int = SHORT_MAX_TOKENS) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """从 v2 池里筛「有证据 + 有代码 + 代码 ≤ max_tokens」的样本，并按代码去重。"""
    stats: Counter = Counter()
    seen: set[str] = set()
    rows: List[Dict[str, Any]] = []
    for row in iter_jsonl(samples_path):
        stats["scanned"] += 1
        if not (row.get("evidence") or {}).get("ok"):
            stats["skip_no_evidence"] += 1
            continue
        code = str(row.get("code") or "").strip()
        task = str(row.get("task") or "").strip()
        if not code:
            stats["skip_empty_code"] += 1
            continue
        if not task:
            stats["skip_empty_task"] += 1
            continue
        n_tok = len(encode(code))
        if n_tok > max_tokens:
            stats["skip_over_budget"] += 1
            continue
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        if digest in seen:
            stats["skip_duplicate_code"] += 1
            continue
        seen.add(digest)
        rows.append({
            "kind": "light",
            "instruction": task,
            "light": code,
            "verdict": "PASS",                       # 来自构建期真跑证据，不是自吐
            "source": str(row.get("source") or ""),
            "category": str(row.get("category") or ""),
            "sha256": str(row.get("sample_id") or digest),
            "_tokens": n_tok,
        })
        stats["kept"] += 1
    stats["unique_sources"] = len({r["source"] for r in rows})
    stats["unique_categories"] = len({r["category"] for r in rows})
    return rows, dict(stats)


# ---------------------------------------------------------------- 抽样计划
def plan_selection(pool: Sequence[Dict[str, Any]], want: int,
                   max_source_share: float = 0.35,
                   max_category_share: float = 0.35,
                   seed: int = 20261112) -> Tuple[List[int], Dict[str, Any]]:
    """按来源优先级 + 来源/类别配额挑 ``want`` 条；挑不够就如实返回实际数与原因。"""
    if want <= 0:
        return [], {"want": want, "selected": 0, "capped": True, "reason": "目标≤0"}
    rng = random.Random(seed)
    buckets: Dict[str, List[int]] = defaultdict(list)
    for i, row in enumerate(pool):
        buckets[str(row.get("source") or "")].append(i)
    order: List[str] = [s for s in SOURCE_PRIORITY if s in buckets]
    order += [s for s in sorted(buckets) if s not in order]
    for src in order:
        rng.shuffle(buckets[src])

    src_cap = max(1, int(want * max_source_share))
    cat_cap = max(1, int(want * max_category_share))
    used_src: Counter = Counter()
    used_cat: Counter = Counter()
    chosen: List[int] = []
    # 多轮轮转：每轮每来源取 1 条，避免某一来源被前段吃光
    cursor = {src: 0 for src in order}
    progress = True
    while len(chosen) < want and progress:
        progress = False
        for src in order:
            if len(chosen) >= want:
                break
            lst = buckets[src]
            while cursor[src] < len(lst):
                idx = lst[cursor[src]]
                cursor[src] += 1
                cat = str(pool[idx].get("category") or "")
                if used_src[src] >= src_cap:
                    break
                if used_cat[cat] >= cat_cap:
                    continue
                chosen.append(idx)
                used_src[src] += 1
                used_cat[cat] += 1
                progress = True
                break

    info = {
        "want": want,
        "selected": len(chosen),
        "capped": len(chosen) < want,
        "reason": "" if len(chosen) >= want else "候选不足或受来源/类别配额约束",
        "source_counts": dict(used_src),
        "category_counts": dict(used_cat),
        "pool_size": len(pool),
        "source_pool": {src: len(buckets[src]) for src in order},
    }
    return chosen, info


# ---------------------------------------------------------------- 统计
def summarize(rows: Sequence[Dict[str, Any]], encode: Encode) -> Dict[str, Any]:
    counts: Counter = Counter()
    tokens: Counter = Counter()
    lens: List[int] = []
    for row in rows:
        n = len(encode(str(row.get("light") or "")))
        counts[bucket_of(n)] += 1
        tokens[bucket_of(n)] += n
        lens.append(n)
    total = len(rows)
    lens.sort()
    short_rows = sum(v for k, v in counts.items() if k != "gt480")
    return {
        "rows": total,
        "counts": {name: counts.get(name, 0) for name, _, _ in BUCKETS},
        "tokens": {name: tokens.get(name, 0) for name, _, _ in BUCKETS},
        "short_rows": short_rows,
        "short_share": round(short_rows / total, 6) if total else None,
        "code_tokens_p50": lens[len(lens) // 2] if lens else 0,
        "code_tokens_mean": round(sum(lens) / total, 2) if total else 0.0,
    }


# ---------------------------------------------------------------- 构建
def build(samples_path: str | Path, base_stage_b: str | Path, out_dir: str | Path,
          encode: Encode, target_short_share: float = 0.25, total: int = 35325,
          max_source_share: float = 0.35, max_category_share: float = 0.35,
          seed: int = 20261112, decisions: str | Path | None = None,
          max_tokens: int = SHORT_MAX_TOKENS) -> Dict[str, Any]:
    out = Path(out_dir)
    pool, collect_stats = collect_short(samples_path, encode, max_tokens)

    base_rows = [r for r in iter_jsonl(base_stage_b)]
    base_lens = [len(encode(str(r.get("light") or ""))) for r in base_rows]
    base_short = [r for r, n in zip(base_rows, base_lens) if n <= max_tokens]
    base_long = [r for r, n in zip(base_rows, base_lens) if n > max_tokens]

    want_short = int(round(total * target_short_share))
    chosen, plan = plan_selection(pool, want_short, max_source_share, max_category_share, seed)

    # 避免与长池重复（同一条代码出现两次）
    long_codes = {hashlib.sha256(str(r.get("light") or "").strip().encode("utf-8")).hexdigest()
                  for r in base_long}
    short_rows = [pool[i] for i in chosen
                  if hashlib.sha256(str(pool[i]["light"]).strip().encode("utf-8")).hexdigest()
                  not in long_codes]

    rng = random.Random(seed)
    long_pool = list(base_long)
    rng.shuffle(long_pool)
    n_long = max(0, total - len(short_rows))
    if n_long > len(long_pool):
        plan["capped"] = True
        plan["reason"] = (plan["reason"] + "；" if plan["reason"] else "") + "长池不足以补齐总行数"
        n_long = len(long_pool)
    long_rows = long_pool[:n_long]

    merged = [{k: v for k, v in r.items() if not k.startswith("_")} for r in short_rows] + long_rows
    rng.shuffle(merged)

    n_written = write_jsonl(out / "translation_tasks.jsonl", merged)
    manifest = {
        "task": "T-0721",
        "source_samples": str(samples_path),
        "base_stage_b": str(base_stage_b),
        "short_max_tokens": max_tokens,
        "seed": seed,
        "collect": collect_stats,
        "base": {
            "rows": len(base_rows),
            "short_rows": len(base_short),
            "long_rows": len(base_long),
        },
        "plan": plan,
        "output": summarize(merged, encode),
        "rows_written": n_written,
        "decisions_copied": False,
    }
    if decisions is not None:
        src = Path(decisions)
        if src.is_file():
            (out / "decisions.jsonl").write_text(src.read_text(encoding="utf-8"),
                                                 encoding="utf-8", newline="\n")
            manifest["decisions_copied"] = True
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    return manifest


# ---------------------------------------------------------------- 自检
def _fake_len_encode(text: str) -> List[int]:
    return list(range(len(text) // 10))  # 10 字符 = 1 token


def selftest() -> int:
    pool = [
        {"source": "task_program", "category": "循环迭代", "tokens": 100},
        {"source": "task_program", "category": "循环迭代", "tokens": 200},
        {"source": "translation", "category": "函数封装", "tokens": 300},
        {"source": "syntax_synth", "category": "条件分支", "tokens": 400},
    ]
    chosen, info = plan_selection(pool, 3, 0.5, 0.5, seed=1)
    assert len(chosen) == 3, chosen
    assert info["capped"] is False
    chosen2, info2 = plan_selection(pool, 10, 0.5, 1.0, seed=1)
    assert info2["capped"] is True
    assert len(chosen2) < 10

    rows = [{"light": "x" * 100}, {"light": "y" * 5000}]
    summary = summarize(rows, _fake_len_encode)
    assert summary["rows"] == 2 and summary["short_rows"] == 1
    print("selftest ok：抽样计划（含触顶）与分桶统计 2 组断言通过")
    return 0


# ---------------------------------------------------------------- CLI
def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-0721 短解池扩容")
    ap.add_argument("--samples", type=Path, help="v2 重建池 samples.jsonl")
    ap.add_argument("--base-stage-b", type=Path,
                    default=Path("out/ablation_data/S3/stage_b/translation_tasks.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("out/shortpool_data/short025"))
    ap.add_argument("--target-short-share", type=float, default=0.25)
    ap.add_argument("--total", type=int, default=35325)
    ap.add_argument("--max-source-share", type=float, default=0.35)
    ap.add_argument("--max-category-share", type=float, default=0.35)
    ap.add_argument("--max-tokens", type=int, default=SHORT_MAX_TOKENS)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--decisions", type=Path)
    ap.add_argument("--vocab", default="data/unified/vocab_4096.json")
    ap.add_argument("--audit", action="store_true", help="只统计短解池，不写数据")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.samples:
        print("需要 --samples（或 --selftest）", file=sys.stderr)
        return 2

    from lightprism.demo.train_demo import load_demo_vocab

    encode = load_demo_vocab(args.vocab).encode

    if args.audit:
        pool, stats = collect_short(args.samples, encode, args.max_tokens)
        by_src = Counter(r["source"] for r in pool)
        by_cat = Counter(r["category"] for r in pool)
        lens = sorted(r["_tokens"] for r in pool)
        print(json.dumps({
            "collect": stats,
            "pool": len(pool),
            "by_source": dict(by_src.most_common()),
            "by_category": dict(by_cat.most_common()),
            "tokens_p50": lens[len(lens) // 2] if lens else 0,
            "tokens_p90": lens[int(len(lens) * 0.9)] if lens else 0,
            "tokens_max": lens[-1] if lens else 0,
        }, ensure_ascii=False, indent=1))
        return 0

    manifest = build(args.samples, args.base_stage_b, args.out, encode,
                     args.target_short_share, args.total, args.max_source_share,
                     args.max_category_share, args.seed, args.decisions, args.max_tokens)
    print("MANIFEST " + json.dumps({k: manifest[k] for k in
                                    ("collect", "base", "plan", "output", "rows_written")},
                                   ensure_ascii=False))
    print(f"[写入] {Path(args.out) / 'translation_tasks.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
