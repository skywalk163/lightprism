#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T-0620 C 向：解码路径 A/B。

同一个 checkpoint、同一批评测题，只切换约束解码：
- ``constrained=True``  ：状态机 + 结构推进（评测默认口径）
- ``constrained=False``：裸 argmax（能力口径）

比：generated_tokens 分布、代码段长度分布、checker 通过率、空代码率。
目的：判定 6–7 token 坍缩是「解码器截断」还是「模型自身分布」。

用法：
    python scripts/attr_decode_ab.py --ckpt out/S3/model.pt \
        --tasks data/eval/ladder --light-root /path/to/light \
        --levels L0 --limit-per-level 20 --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(q * (len(s) - 1)))
    return float(s[idx])


def run_arm(ckpt: str, tasks, checker, max_new_tokens: int, constrain: bool) -> dict:
    from lightprism.demo.infer_demo import load_demo_generator
    from lightprism.demo.eval_unconstrained import extract_code

    gen = load_demo_generator(ckpt, max_new_tokens=max_new_tokens,
                              constrain_structure=constrain)
    rows = []
    for i, task in enumerate(tasks, 1):
        out = gen.generate(task["prompt"], max_new_tokens=max_new_tokens)
        text = str(out.get("text") or "")
        code = extract_code(text)
        if code.strip():
            chk = checker.check(code)
        else:
            chk = {"check_pass": False, "error": "empty_code", "stdout": None}
        rows.append({
            "_closed": "</CODE>" in text,
            "id": task["id"],
            "level": task["level"],
            "generated_tokens": int(out.get("generated_tokens") or 0),
            "truncated": bool(out.get("truncated")),
            "code_len": len(code),
            "code_head": code[:120],
            "text_head": text[:160],
            "check_pass": bool(chk.get("check_pass")),
            "error": str(chk.get("error") or "")[:120],
        })
        if i % 5 == 0:
            print(f"  …{i}/{len(tasks)}", flush=True)

    toks = [r["generated_tokens"] for r in rows]
    lens = [r["code_len"] for r in rows]
    n = len(rows)
    short = sum(1 for r in rows if r["code_len"] <= 8)
    return {
        "constrain_structure": constrain,
        "n": n,
        "check_pass": sum(1 for r in rows if r["check_pass"]),
        "check_pass_rate": round(sum(1 for r in rows if r["check_pass"]) / n, 4) if n else 0.0,
        "empty_code": sum(1 for r in rows if r["code_len"] == 0),
        "closed_code": sum(1 for r in rows if r.pop("_closed", False)),
        "truncated": sum(1 for r in rows if r["truncated"]),
        "generated_tokens_mean": round(statistics.mean(toks), 2) if toks else 0.0,
        "generated_tokens_p50": _pct(toks, 0.5),
        "generated_tokens_max": max(toks) if toks else 0,
        "code_len_mean": round(statistics.mean(lens), 2) if lens else 0.0,
        "code_len_p50": _pct(lens, 0.5),
        "code_len_max": max(lens) if lens else 0,
        "code_len_le_8": short,
        "code_len_le_8_rate": round(short / n, 4) if n else 0.0,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", default="data/eval/ladder")
    ap.add_argument("--light-root", default="")
    ap.add_argument("--levels", default="L0")
    ap.add_argument("--limit-per-level", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--budgets", default="",
                    help="逗号分隔的生成预算列表；留空则用 --max-new-tokens")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    from lightprism.demo.eval_ladder import InProcChecker, load_tasks

    levels = [x for x in args.levels.split(",") if x]
    all_tasks = load_tasks(args.tasks)
    picked = []
    for lv in levels:
        lv_tasks = [t for t in all_tasks if t["level"] == lv]
        picked.extend(lv_tasks[: args.limit_per_level] if args.limit_per_level else lv_tasks)
    if not picked:
        print(f"[error] 没有题：levels={levels}", file=sys.stderr)
        return 2

    root = args.light_root or str(Path(args.tasks).resolve().parents[2] / "light-merge")
    checker = InProcChecker(root)
    if not checker.available():
        print(f"[error] checker 不可用：{getattr(checker, 'unavailable_reason', '')}",
              file=sys.stderr)
        return 2

    print(f"题集 {len(picked)} 题（{levels}），ckpt={args.ckpt}", flush=True)
    budgets = ([int(x) for x in args.budgets.split(",") if x.strip()]
               if args.budgets else [args.max_new_tokens])
    report = {"ckpt": args.ckpt, "tasks": len(picked), "levels": levels,
              "max_new_tokens": args.max_new_tokens, "budgets": budgets, "arms": []}
    for budget in budgets:
        for constrain in (True, False):
            print(f"== arm constrain_structure={constrain} budget={budget} ==", flush=True)
            arm = run_arm(args.ckpt, picked, checker, budget, constrain)
            arm["max_new_tokens"] = budget
            report["arms"].append(arm)
            print(f"   pass={arm['check_pass']}/{arm['n']} "
                  f"closed={arm['closed_code']} empty={arm['empty_code']} "
                  f"tokens_p50={arm['generated_tokens_p50']} "
                  f"code_p50={arm['code_len_p50']} code_max={arm['code_len_max']} "
                  f"short(<=8)={arm['code_len_le_8']}", flush=True)

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"[写入] {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
