#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T-0620 A 向：词表覆盖归因。

回答一个问题：Stage B 训练/评测里，代码体（`light` 字段 / `<CODE>…</CODE>` 段）
有多少字符根本不在词表里（会被编码成 UNK），以及这些缺口是 ASCII 还是 CJK。

用法：
    python scripts/attr_vocab_unk.py --data data/unified/translation_tasks.jsonl \
        --vocab data/vocab_4096.json --limit 0 --json out.json

口径：
- 词表按“字符集合”使用（demo 词表是字符级 + 少量多字 token）；
- UNK 率 = 不在词表字符集合里的字符数 / 总字符数；
- 同时报 ASCII 与 CJK 的缺口，避免“中文缺字”掩盖“代码符号缺失”。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def load_vocab(path: Path) -> tuple[set[str], list[str]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    tokens = doc.get("tokens") or []
    if not tokens:
        raise SystemExit(f"词表没有 tokens：{path}")
    chars: set[str] = set()
    for tok in tokens:
        if not isinstance(tok, str):
            continue
        for ch in tok:
            chars.add(ch)
    return chars, tokens


def is_ascii(ch: str) -> bool:
    return ord(ch) < 128


def summarize(name: str, text: str, vocab: set[str], missing: Counter) -> dict:
    total = len(text)
    unk = [ch for ch in text if ch not in vocab]
    for ch in unk:
        missing[ch] += 1
    n_unk = len(unk)
    ascii_unk = sum(1 for ch in unk if is_ascii(ch))
    return {
        "name": name,
        "chars": total,
        "unk": n_unk,
        "unk_rate": round(n_unk / total, 6) if total else 0.0,
        "unk_ascii": ascii_unk,
        "unk_cjk": n_unk - ascii_unk,
        "distinct_chars": len(set(text)),
        "distinct_unk": len(set(unk)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vocab", default="data/vocab_4096.json")
    ap.add_argument("--limit", type=int, default=0, help="0=全部")
    ap.add_argument("--json", default="")
    ap.add_argument("--text-field", default="light")
    ap.add_argument("--task-fields", default="note,category,source")
    args = ap.parse_args(argv)

    vocab, tokens = load_vocab(Path(args.vocab))
    task_fields = [f for f in args.task_fields.split(",") if f]

    code_rows: list[dict] = []
    task_rows: list[dict] = []
    miss_code: Counter = Counter()
    miss_task: Counter = Counter()

    n = 0
    with open(args.data, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            code = row.get(args.text_field) or ""
            code_rows.append(summarize("code", code, vocab, miss_code))
            task = " ".join(str(row.get(f) or "") for f in task_fields)
            task_rows.append(summarize("task", task, vocab, miss_task))
            n += 1
            if args.limit and n >= args.limit:
                break

    def agg(rows: list[dict], name: str) -> dict:
        chars = sum(r["chars"] for r in rows)
        unk = sum(r["unk"] for r in rows)
        return {
            "name": name,
            "samples": len(rows),
            "chars": chars,
            "unk": unk,
            "unk_rate": round(unk / chars, 6) if chars else 0.0,
            "unk_ascii": sum(r["unk_ascii"] for r in rows),
            "unk_cjk": sum(r["unk_cjk"] for r in rows),
            "sample_unk_rate_p50": _pct(rows, 0.5),
            "sample_unk_rate_p90": _pct(rows, 0.9),
            "samples_with_unk": sum(1 for r in rows if r["unk"] > 0),
            "samples_with_unk_rate": round(
                sum(1 for r in rows if r["unk"] > 0) / len(rows), 6) if rows else 0.0,
        }

    def top(counter: Counter, k: int = 20) -> list[dict]:
        return [{"char": ch, "code": ord(ch), "ascii": is_ascii(ch), "count": c}
                for ch, c in counter.most_common(k)]

    report = {
        "vocab": str(args.vocab),
        "vocab_tokens": len(tokens),
        "vocab_chars": len(vocab),
        "data": str(args.data),
        "code": agg(code_rows, "code"),
        "task": agg(task_rows, "task"),
        "top_missing_in_code": top(miss_code),
        "top_missing_in_task": top(miss_task),
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"[写入] {args.json}", file=sys.stderr)
    return 0


def _pct(rows: list[dict], q: float) -> float:
    vals = sorted(r["unk_rate"] for r in rows)
    if not vals:
        return 0.0
    idx = min(len(vals) - 1, int(q * (len(vals) - 1)))
    return vals[idx]


if __name__ == "__main__":
    raise SystemExit(main())
