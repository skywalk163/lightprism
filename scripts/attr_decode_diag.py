#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T-0620 C 向：约束路径首 token 诊断。

回答一个问题：同一条 prompt、同一个 checkpoint，
为什么约束解码第 1 个 token 就出 ``<CODE>``，裸解码却出 ``<D:PLAN=DIRECT>``？

做法：给 ``_DemoCore._apply_constraint`` 挂钩子，抓「掩码之后」的 top-10，
再对比 ``tokenizer.allowed_next(prompt_ids)`` 的白名单，判断是
「白名单把决策 token 排除了」还是「模型在允许集里就没选它」。

用法：
    python scripts/attr_decode_diag.py --ckpt out/S3/model.pt \
        --tasks data/eval/ladder --json out/diag.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _names(vocab, ids):
    out = []
    for i in ids:
        i = int(i)
        out.append(vocab.tokens[i] if 0 <= i < len(vocab.tokens) else f"<id{i}>")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", default="data/eval/ladder")
    ap.add_argument("--level", default="L0")
    ap.add_argument("--task-id", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    from lightprism.demo.eval_ladder import load_tasks
    from lightprism.demo.infer_demo import load_demo_generator

    tasks = [t for t in load_tasks(args.tasks) if t["level"] == args.level]
    if args.task_id:
        tasks = [t for t in tasks if t["id"] == args.task_id]
    task = tasks[0]
    report = {"ckpt": args.ckpt, "task_id": task["id"], "prompt_tail": task["prompt"][-120:]}

    gen = load_demo_generator(args.ckpt, 1, constrain_structure=True)
    vocab = gen.vocab
    prompt_ids, _offsets = vocab.encode_with_offsets(task["prompt"])
    report["prompt_tokens"] = len(prompt_ids)
    report["prompt_tail_tokens"] = _names(vocab, prompt_ids[-8:])

    allowed = gen.core.tokenizer.allowed_next(prompt_ids)
    report["allowed_next"] = _names(vocab, allowed) if allowed else None

    core = gen.core
    original = core._apply_constraint
    captured = {}

    def spy(logits, history):
        masked = original(logits, history)
        if not captured:
            import torch
            vec = masked[0] if masked.dim() > 1 else masked
            vals, idx = torch.topk(vec, 10)
            captured["top10_masked"] = [
                {"token": _names(vocab, [int(i)])[0], "logit": round(float(v), 3)}
                for v, i in zip(vals, idx)
            ]
        return masked

    core._apply_constraint = spy
    out_c = gen.generate(task["prompt"], max_new_tokens=1)
    ids_c = [int(i) for i in (out_c.get("raw_ids") or [])]
    report["constrained_first"] = _names(vocab, ids_c[:1])
    report["top10_after_mask"] = captured.get("top10_masked")

    gen2 = load_demo_generator(args.ckpt, 1, constrain_structure=False)
    out_f = gen2.generate(task["prompt"], max_new_tokens=1)
    ids_f = [int(i) for i in (out_f.get("raw_ids") or [])]
    report["free_first"] = _names(vocab, ids_f[:1])

    # 决策 token 在裸路径是否真的排在最前
    if ids_f:
        report["free_first_is_decision"] = ids_f[0] in set(vocab.decisions.values())

    print(json.dumps(report, ensure_ascii=False, indent=1)[:4000], flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"[写入] {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
