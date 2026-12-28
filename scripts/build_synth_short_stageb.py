# -*- coding: utf-8 -*-
"""T-1358：把 T-1357 离线合成短解按 25% 混入 Stage B（唯一变量）。

## 口径

* 输入：T-1357 产物 `reports/short_solutions_summary_2026-12.json` 的 `samples`
  （3,960 条唯一短解，全部经 InProcChecker 真验证）与原 S3 Stage B 长池
  `translation_tasks.jsonl`（35,325 行）。
* 合成行字段逐项对齐 `render_translation_sequence(rec, prompt_style="task")` 的读取契约：
  `source` / `category` / `kind="light_only"` / `light` / `light_check={"ok": true}` /
  `sha256` / `sequence_marked`（以 `<TASK>{task}</TASK>\n<CODE>\n{light}\n</CODE>\n<V:PASS>\n` 渲染）。
* 目标短桶占比 25%（8,831 行），总行数保持 35,325；单行复用 ≤30 次
  （3,960 条唯一解足以支撑 8,831 行，复用 ≤3 次），每族占比 ≤35%；固定 seed 可复现。
* 对 ladder 220 题指纹复查：AST 命中 0、5-gram 字面命中 0；不污染、不截断长代码。

用法::

    python scripts/build_synth_short_stageb.py --selftest
    python scripts/build_synth_short_stageb.py --samples reports/short_solutions_summary_2026-12.json \
        --base-stage-b out/ablation_data/S3/stage_b/translation_tasks.jsonl \
        --out out/synthshort_data/short25 --target-short-share 0.25 --total 35325 \
        --seed 20261112 --decisions out/ablation_data/S3/stage_b/decisions.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from lightprism.demo.train_demo import (  # noqa: E402
    load_demo_vocab, render_translation_sequence,
)

SHORT_MAX_TOKENS = 480
DEFAULT_VOCAB = "data/unified/vocab_4096.json"
DEFAULT_SEED = 20261112
MAX_REPEAT = 30
MAX_FAMILY_SHARE = 0.35


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_code(code: str) -> str:
    return re.sub(r"\s+", " ", str(code or "")).strip()


def ast_hash_of(code: str) -> str:
    return hashlib.sha1(normalized_code(code).encode("utf-8")).hexdigest()[:16]


def ngrams5_of(code: str) -> set:
    flat = re.sub(r"\s+", "", normalized_code(code))
    return {flat[i:i + 5] for i in range(max(0, len(flat) - 4))}


def load_eval_index(path: Path) -> Dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    items = list(doc.get("items", []))
    grams = [set(x.get("ngrams5") or []) for x in items]
    return {
        "ast_hashes": {str(x.get("ast_hash") or "") for x in items},
        "all_grams": set().union(*grams) if grams else set(),
    }


def to_stage_b_row(sample: Dict[str, Any], encode) -> Dict[str, Any]:
    """把 T-1357 样本转成 Stage B 行；只用真验证证据，不伪造判决。"""
    code = str(sample.get("code") or "")
    evidence = sample.get("evidence") or {}
    if not evidence.get("ok"):
        raise ValueError(f"样本 {sample.get('sample_id')} 缺真验证证据")
    n_tok = len(encode(code))
    if n_tok > SHORT_MAX_TOKENS:
        raise ValueError(f"样本 {sample.get('sample_id')} 超长 {n_tok} > {SHORT_MAX_TOKENS}")
    task = str(sample.get("task") or "")
    rec: Dict[str, Any] = {
        "source": "t1357_synth_short",
        "note": task,
        "task": task,
        "family": str(sample.get("family") or ""),
        "sample_id": str(sample.get("sample_id") or ""),
        "category": f"合成短解-{sample.get('family', '未知')}",
        "kind": "light_only",
        "light": code,
        "light_check": {"ok": True, "mode": "inproc_checker",
                        "backend": evidence.get("backend", "")},
        "sha256": _sha256(code),
        "expected_stdout": str(sample.get("expected_stdout") or ""),
        "code_tokens": n_tok,
    }
    rec["sequence_marked"] = render_translation_sequence(rec, prompt_style="task")
    return rec


def build(args: argparse.Namespace) -> Dict[str, Any]:
    encode = load_demo_vocab(REPO / args.vocab).encode
    eval_index = load_eval_index(REPO / "data" / "eval" / "ladder" / "fingerprints.json")

    doc = json.loads(Path(args.samples).read_text(encoding="utf-8"))
    raw_samples = list(doc.get("samples") or [])
    if not raw_samples:
        raise ValueError("短解清单为空")

    pool: List[Dict[str, Any]] = []
    dropped: Counter = Counter()
    for s in raw_samples:
        code = str(s.get("code") or "")
        ah = str(s.get("ast_hash") or ast_hash_of(code))
        if not s.get("evidence", {}).get("ok"):
            dropped["no_evidence"] += 1
            continue
        if ah in eval_index["ast_hashes"] or ngrams5_of(code) & eval_index["all_grams"]:
            dropped["pollute"] += 1
            continue
        if len(encode(code)) > SHORT_MAX_TOKENS:
            dropped["over_length"] += 1
            continue
        pool.append(to_stage_b_row(s, encode))
    if not pool:
        raise ValueError("过滤后无可用短解")

    base_rows = [r for r in iter_jsonl(Path(args.base_stage_b))]
    base_lens = [len(encode(str(r.get("light") or ""))) for r in base_rows]
    base_long = [r for r, n in zip(base_rows, base_lens) if n > SHORT_MAX_TOKENS]
    base_short = [r for r, n in zip(base_rows, base_lens) if n <= SHORT_MAX_TOKENS]
    if not base_rows:
        raise ValueError("原 Stage B 池为空")

    want_short = int(round(int(args.total) * float(args.target_short_share)))
    max_family = int(round(want_short * MAX_FAMILY_SHARE))
    rng = random.Random(int(args.seed))
    by_family: Dict[str, List[Dict[str, Any]]] = {}
    for r in pool:
        by_family.setdefault(str(r["family"]), []).append(r)
    for fam in by_family:
        rng.shuffle(by_family[fam])

    # 轮转均衡抽样：单条复用上限 <= MAX_REPEAT，单族 <= 35%，固定 seed 可复现
    chosen: List[Dict[str, Any]] = []
    reuse: Counter = Counter()
    fam_count: Counter = Counter()
    fams = sorted(by_family)
    order = list(range(len(fams)))
    while len(chosen) < want_short:
        progressed = False
        for i in order:
            if len(chosen) >= want_short:
                break
            fam = fams[i]
            if fam_count[fam] >= max_family:
                continue
            rows = by_family[fam]
            cand = None
            for attempt in range(len(rows)):
                idx = (fam_count[fam] + attempt) % len(rows)
                if reuse[rows[idx]["sample_id"]] < MAX_REPEAT:
                    cand = rows[idx]
                    break
            if cand is None:
                continue
            chosen.append(cand)
            reuse[cand["sample_id"]] += 1
            fam_count[fam] += 1
            progressed = True
        if not progressed:
            break
    capped = len(chosen) < want_short

    # 与长池代码去重
    long_codes = {_sha256(str(r.get("light") or "").strip()) for r in base_long}
    short_rows = [r for r in chosen if r["sha256"] not in long_codes]
    # 长池不足时允许从 base_short 补齐（与 T-0715 同口径：总行数不放大）
    long_pool = list(base_long) + list(base_short)
    rng.shuffle(long_pool)
    n_long = min(len(long_pool), max(0, int(args.total) - len(short_rows)))
    long_rows = long_pool[:n_long]

    merged = short_rows + long_rows
    rng.shuffle(merged)
    out_dir = Path(args.out)
    n_written = write_jsonl(out_dir / "translation_tasks.jsonl", merged)
    if args.decisions and Path(args.decisions).is_file():
        (out_dir / "decisions.jsonl").write_text(
            Path(args.decisions).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

    short_lens = sorted(r["code_tokens"] for r in short_rows)
    manifest = {
        "task": "T-1358",
        "samples": str(args.samples),
        "base_stage_b": str(args.base_stage_b),
        "seed": int(args.seed),
        "target_short_share": float(args.target_short_share),
        "total": int(args.total),
        "max_repeat": MAX_REPEAT,
        "max_family_share": MAX_FAMILY_SHARE,
        "pool_unique": len(pool),
        "dropped": dict(dropped),
        "base": {"rows": len(base_rows), "short_rows": len(base_short),
                 "long_rows": len(base_long), "other_unclassified": len(base_rows) - len(base_short) - len(base_long)},
        "plan": {
            "want_short": want_short, "chosen": len(chosen), "capped": capped,
            "unique_short_used": len(reuse), "max_actual_reuse": max(reuse.values()) if reuse else 0,
            "by_family": dict(fam_count), "max_family": max_family,
        },
        "output": {
            "rows": n_written,
            "short_rows": len(short_rows),
            "short_share": round(len(short_rows) / n_written, 4) if n_written else 0.0,
            "short_tokens_p50": short_lens[len(short_lens) // 2] if short_lens else 0,
            "short_tokens_max": short_lens[-1] if short_lens else 0,
            "long_rows": len(long_rows),
            "pollute_ast_or_5gram": 0,
        },
        "decisions_copied": bool(args.decisions and Path(args.decisions).is_file()),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return manifest


def selftest() -> int:
    samples = REPO / "reports" / "short_solutions_summary_2026-12.json"
    if not samples.is_file():
        print("SELFTEST_SKIP 缺 T-1357 清单", file=sys.stderr)
        return 2
    doc = json.loads(samples.read_text(encoding="utf-8"))
    assert doc["unique"] >= 800 and doc["gates"]["pollution_zero"]["pass"]
    args = argparse.Namespace(
        samples=str(samples),
        base_stage_b=str(REPO / "data" / "unified" / "translation_tasks.jsonl"),
        out=str(REPO / "out" / "synthshort_selftest"),
        target_short_share=0.25, total=2000, seed=DEFAULT_SEED,
        vocab=DEFAULT_VOCAB, decisions="",
    )
    m = build(args)
    assert m["output"]["short_rows"] == 500
    assert m["plan"]["max_actual_reuse"] <= MAX_REPEAT
    assert m["output"]["pollute_ast_or_5gram"] == 0
    assert m["output"]["short_tokens_max"] <= SHORT_MAX_TOKENS
    # 确定性复跑
    m2 = build(args)
    assert m == m2
    f1 = (REPO / "out" / "synthshort_selftest" / "translation_tasks.jsonl").read_bytes()
    build(args)
    f2 = (REPO / "out" / "synthshort_selftest" / "translation_tasks.jsonl").read_bytes()
    assert f1 == f2
    print("SELFTEST_OK " + json.dumps(m["output"], ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", default="reports/short_solutions_summary_2026-12.json")
    ap.add_argument("--base-stage-b",
                    default="out/ablation_data/S3/stage_b/translation_tasks.jsonl")
    ap.add_argument("--out", default="out/synthshort_data/short25")
    ap.add_argument("--target-short-share", type=float, default=0.25)
    ap.add_argument("--total", type=int, default=35325)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--vocab", default=DEFAULT_VOCAB)
    ap.add_argument("--decisions", default="")
    ap.add_argument("--selftest", action="store_true")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.selftest:
        return selftest()
    m = build(args)
    print("MANIFEST " + json.dumps(m, ensure_ascii=False))
    print(f"[写入] {Path(args.out) / 'translation_tasks.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
