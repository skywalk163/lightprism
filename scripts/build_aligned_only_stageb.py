# -*- coding: utf-8 -*-
"""T-1541: LightPrism ALIGN100 全对齐短解 Stage B 数据构建与审计（零训练）。

唯一变量（相对 T-1490）：prompt-code 操作数对齐样本占比 → 100%。
把 T-1490 的 26,494 行 prompt 脱钩长池全部移除，用同一 7,920 唯一对齐短解池
（T-1357 简单 3,960 + T-1488 多步 3,960，24 族）按固定 seed 20261112 均衡抽成
35,325 行（simple 17,662 + multi 17,663；min_reuse=4、max_reuse=5；long_rows=0）；
decisions 241 行原样拷贝。

用法：
    python scripts/build_aligned_only_stageb.py --build --repo /home/lightprism \
        --simple-summary /tmp/code/_syn25c_short_simple.json \
        --multi-summary /tmp/code/_syn25c_short_multi.json \
        --decisions /home/lightprism/t1358_data/decisions.jsonl \
        --out /home/lightprism/align100_work/data/align100 \
        --audit-out /tmp/code/_pull_t1358/align100_data_merge_audit.json
    python scripts/build_aligned_only_stageb.py --selftest
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_compositional_short_stageb as old  # noqa: E402

DEFAULT_SEED = old.DEFAULT_SEED
TOTAL_ROWS = 35325
SIMPLE_ROWS = 17662
MULTI_ROWS = 17663
LONG_ROWS = 0
SIMPLE_SOURCE = old.SIMPLE_SOURCE
MULTI_SOURCE = old.MULTI_SOURCE
SIMPLE_SHA = "84dc6ac06ad2c0cfc83cbc2146392261bbd78205d548973369fe40a388023c9e"
MULTI_SHA = "a2617a4b6558a6f55bf32d1a6d62f9aa205c69480933404015cb157d4509da43"
DECISIONS_SHA = "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668"
AUDIT_OUT = REPO / "reports" / "align100_data_merge_audit_2026-12.json"
FAMILY_MIN = 1471
FAMILY_MAX = 1472
MAX_REUSE = 5
MIN_REUSE = 4


def aligned_lines(simple_samples: List[Dict[str, Any]], multi_samples: List[Dict[str, Any]],
                  seed: int, encode, render_translation_sequence) -> Dict[str, Any]:
    """确定性构造 35,325 行全对齐短解（无长池），返回 raw lines 与选择统计。"""
    simple_ids = {s["sample_id"] for s in simple_samples}
    picked, sel = old.select_short_rows(simple_samples, multi_samples, SIMPLE_ROWS, MULTI_ROWS, seed)
    lines: List[str] = []
    for s in picked:
        src = SIMPLE_SOURCE if s["sample_id"] in simple_ids else MULTI_SOURCE
        rec = old.to_stage_b_row(s, src, encode, render_translation_sequence)
        lines.append(json.dumps(rec, ensure_ascii=False))
    random.Random(int(seed) ^ 0x5A17).shuffle(lines)
    return {"lines": lines, "selection": sel}


def run_build(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "src"))
    from lightprism.demo.train_demo import load_demo_vocab, render_translation_sequence

    vocab = load_demo_vocab(repo / args.vocab)
    encode = vocab.encode
    simple_samples, simple_meta = old.load_pool(Path(args.simple_summary), "simple")
    multi_samples, multi_meta = old.load_pool(Path(args.multi_summary), "multi")
    assert simple_meta["sha256"] == SIMPLE_SHA, f"simple summary sha {simple_meta['sha256']} != {SIMPLE_SHA}"
    assert multi_meta["sha256"] == MULTI_SHA, f"multi summary sha {multi_meta['sha256']} != {MULTI_SHA}"
    simple_codes = {s["code"] for s in simple_samples}
    multi_codes = {s["code"] for s in multi_samples}
    assert not (simple_codes & multi_codes), "simple/multi 池存在相同 code"
    dec_path = Path(args.decisions)
    dec_bytes = dec_path.read_bytes()
    dec_rows = sum(1 for ln in dec_bytes.decode("utf-8").splitlines() if ln.strip())
    assert dec_rows == 241, f"decisions rows {dec_rows} != 241"
    assert old.sha256_bytes(dec_bytes) == DECISIONS_SHA, f"decisions sha {old.sha256_bytes(dec_bytes)} != {DECISIONS_SHA}"

    built = aligned_lines(simple_samples, multi_samples, int(args.seed), encode, render_translation_sequence)
    merged_lines = built["lines"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "translation_tasks.jsonl"
    out_file.write_text("\n".join(merged_lines) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "decisions.jsonl").write_bytes(dec_bytes)
    out_sha = old.sha256_file(out_file)
    out_bytes = out_file.stat().st_size

    source_counts: Counter = Counter()
    family_counts: Counter = Counter()
    reuse: Counter = Counter()
    short_tokens: List[int] = []
    short_rows = 0
    long_rows = 0
    codes: List[str] = []
    for ln in merged_lines:
        r = json.loads(ln)
        src = str(r.get("source") or "")
        source_counts[src] += 1
        if src in (SIMPLE_SOURCE, MULTI_SOURCE):
            short_rows += 1
            family_counts[str(r.get("family") or "")] += 1
            reuse[str(r.get("sample_id") or "")] += 1
            short_tokens.append(int(r.get("code_tokens") or 0))
            codes.append(str(r.get("light") or ""))
        else:
            long_rows += 1
    short_tokens.sort()
    idx = old.load_fingerprint_index(repo)
    ast_hits = sum(1 for c in codes if old.ast_hash_of(c) in idx["all_ast_hashes"])
    gram_hits = sum(1 for c in codes if old.ngrams5_of(c) & idx["all_grams"])
    max_overlap = 0.0
    if idx["count"]:
        inv: Dict[str, List[int]] = {}
        for i, grams in enumerate(idx["grams_by_item"]):
            for g in grams:
                inv.setdefault(g, []).append(i)
        for c in codes:
            grams = old.ngrams5_of(c)
            if not grams:
                continue
            cnt: Dict[int, int] = {}
            for g in grams:
                for i in inv.get(g, ()):
                    cnt[i] = cnt.get(i, 0) + 1
            if cnt:
                i, hit = max(cnt.items(), key=lambda kv: kv[1])
                max_overlap = max(max_overlap, hit / (len(idx["grams_by_item"][i]) or 1))
    reuse_dist = dict(sorted(Counter(reuse.values()).items()))
    short_share = round(short_rows / len(merged_lines), 6) if merged_lines else 0.0
    dec_out_sha = old.sha256_file(out_dir / "decisions.jsonl")

    gates = {
        "total_rows_35325": {"target": TOTAL_ROWS, "actual": len(merged_lines), "pass": len(merged_lines) == TOTAL_ROWS},
        "short_rows_35325": {"target": TOTAL_ROWS, "actual": short_rows, "pass": short_rows == TOTAL_ROWS},
        "long_rows_0": {"target": 0, "actual": long_rows, "pass": long_rows == 0},
        "short_share_100pct": {"target": 1.0, "actual": short_share, "pass": short_share == 1.0},
        "simple_rows_range": {"target": [17660, 17665], "actual": source_counts.get(SIMPLE_SOURCE, 0),
                              "pass": 17660 <= source_counts.get(SIMPLE_SOURCE, 0) <= 17665},
        "multi_rows_range": {"target": [17660, 17665], "actual": source_counts.get(MULTI_SOURCE, 0),
                             "pass": 17660 <= source_counts.get(MULTI_SOURCE, 0) <= 17665},
        "unique_short_pool_7920": {"target": 7920, "actual": len(reuse),
                                   "pass": len(reuse) == 7920 and len(simple_codes) + len(multi_codes) == 7920},
        "max_reuse_le_5": {"target": 5, "actual": max(reuse.values()) if reuse else 0,
                           "pass": bool(reuse) and max(reuse.values()) <= MAX_REUSE},
        "min_reuse_ge_4": {"target": 4, "actual": min(reuse.values()) if reuse else 0,
                           "pass": bool(reuse) and min(reuse.values()) >= MIN_REUSE},
        "family_range_1471_1472": {"target": [FAMILY_MIN, FAMILY_MAX],
                                   "actual": [min(family_counts.values()) if family_counts else 0,
                                              max(family_counts.values()) if family_counts else 0],
                                   "pass": bool(family_counts) and min(family_counts.values()) >= FAMILY_MIN
                                   and max(family_counts.values()) <= FAMILY_MAX and len(family_counts) == 24},
        "short_tokens_max_le_480": {"target": 480, "actual": max(short_tokens) if short_tokens else 0,
                                    "pass": bool(short_tokens) and max(short_tokens) <= 480},
        "ast_hit_zero": {"target": 0, "actual": ast_hits, "pass": ast_hits == 0},
        "5gram_hit_zero": {"target": 0, "actual": gram_hits, "pass": gram_hits == 0},
        "max_eval_overlap_zero": {"target": 0.0, "actual": round(max_overlap, 4), "pass": round(max_overlap, 4) == 0.0},
        "decisions_241": {"target": 241, "actual": dec_rows, "pass": dec_rows == 241},
        "decisions_sha_match": {"target": DECISIONS_SHA, "actual": dec_out_sha, "pass": dec_out_sha == DECISIONS_SHA},
    }
    verdict = "pass" if all(g["pass"] for g in gates.values()) else "fail"
    notes = {
        "single_variable_align100": (
            "相对 T-1490 唯一变量：prompt-code 操作数对齐样本占比 25.0% 行/5.74% 字符 → 100%；"
            "26,494 长池行（prompt 脱钩）全部移除，替换为同池对齐短解行；总行数固定 35,325。"),
        "reuse_distribution": (
            f"7,920 唯一短解池需填充 35,325 行：35,325=4*7,920+3,645；复用分布 {reuse_dist}，"
            "min_reuse=4、max_reuse=5 为固定 total_rows/unique_pool 的算术结果，如实记录。"),
        "token_distribution": "混合对齐池 code_tokens min/p50/p90/max 见 output.short_tokens；T-1488 源池 p50=148 偏差已由 T-1488 记录。",
    }
    audit = {
        "schema_version": 1,
        "task": "T-1541",
        "title": "LightPrism ALIGN100 全对齐短解 Stage B 数据构建与审计（零训练）",
        "generated_at": "2026-12-30",
        "seed": int(args.seed),
        "verdict": verdict,
        "sources": {"simple_summary": simple_meta, "multi_summary": multi_meta,
                    "decisions": {"path": str(dec_path), "rows": dec_rows, "sha256": old.sha256_bytes(dec_bytes)},
                    "long_pool": {"rows": 0, "removed_by_variable": "ALIGN100"}},
        "pools": {"simple_unique": len(simple_samples), "multi_unique": len(multi_samples),
                  "total_unique": len(simple_samples) + len(multi_samples),
                  "simple_multi_code_intersection": len(simple_codes & multi_codes)},
        "output": {
            "path": str(out_file), "rows": len(merged_lines), "bytes": out_bytes, "sha256": out_sha,
            "short_rows": short_rows, "short_share": short_share,
            "simple_rows": source_counts.get(SIMPLE_SOURCE, 0), "multi_rows": source_counts.get(MULTI_SOURCE, 0),
            "long_rows": long_rows, "source_counts": dict(sorted(source_counts.items())),
            "family_counts_short": dict(sorted(family_counts.items())),
            "max_family_count": max(family_counts.values()) if family_counts else 0,
            "min_family_count": min(family_counts.values()) if family_counts else 0,
            "unique_short_used": len(reuse), "max_reuse": max(reuse.values()) if reuse else 0,
            "min_reuse": min(reuse.values()) if reuse else 0, "reuse_distribution": reuse_dist,
            "short_tokens": {"min": short_tokens[0] if short_tokens else 0, "p50": old._pct(short_tokens, 0.5),
                             "p90": old._pct(short_tokens, 0.9), "max": short_tokens[-1] if short_tokens else 0},
            "decisions_rows_copied": dec_rows, "decisions_sha256": dec_out_sha,
        },
        "fingerprint": {"eval_items": idx["count"], "ast_hit_samples": ast_hits,
                        "5gram_hit_samples": gram_hits, "max_eval_overlap": round(max_overlap, 4)},
        "gates": gates,
        "notes": notes,
        "selection": built["selection"],
    }
    out_audit = Path(args.audit_out)
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    if not args.skip_audit_write:
        out_audit.write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("AUDIT " + json.dumps({
        "verdict": verdict, "rows": len(merged_lines), "short_rows": short_rows,
        "simple_rows": source_counts.get(SIMPLE_SOURCE, 0), "multi_rows": source_counts.get(MULTI_SOURCE, 0),
        "long_rows": long_rows, "max_family_count": audit["output"]["max_family_count"],
        "min_family_count": audit["output"]["min_family_count"],
        "max_reuse": audit["output"]["max_reuse"], "min_reuse": audit["output"]["min_reuse"],
        "reuse_distribution": reuse_dist, "short_tokens": audit["output"]["short_tokens"],
        "out_sha256": out_sha, "gates_fail": [k for k, v in gates.items() if not v["pass"]],
    }, ensure_ascii=False), flush=True)
    return 0 if verdict == "pass" else 1


def _mini_encode(code: str) -> List[int]:
    return list(code.encode("utf-8"))


def _mini_render(rec: Dict[str, Any], prompt_style: str = "task") -> str:
    return f"<TASK>{rec.get('task', '')}</TASK>\n<CODE>\n{rec.get('light', '')}\n</CODE>\n<V:PASS>\n"


def validate_audit(doc: Dict[str, Any], repo: Path = REPO) -> Dict[str, Any]:
    assert doc.get("task") == "T-1541", f"task != T-1541: {doc.get('task')}"
    assert doc.get("verdict") == "pass", f"verdict={doc.get('verdict')}"
    assert doc.get("seed") == DEFAULT_SEED
    o = doc.get("output") or {}
    assert o.get("rows") == 35325 and o.get("short_rows") == 35325 and o.get("long_rows") == 0
    assert o.get("short_share") == 1.0
    assert 17660 <= o.get("simple_rows", 0) <= 17665 and 17660 <= o.get("multi_rows", 0) <= 17665
    assert o.get("simple_rows") + o.get("multi_rows") == 35325
    assert o.get("source_counts") == {SIMPLE_SOURCE: o["simple_rows"], MULTI_SOURCE: o["multi_rows"]}
    fam = o.get("family_counts_short") or {}
    assert len(fam) == 24 and sum(fam.values()) == 35325
    assert o.get("max_family_count") == FAMILY_MAX and o.get("min_family_count") == FAMILY_MIN
    assert all(v in (FAMILY_MIN, FAMILY_MAX) for v in fam.values())
    assert o.get("unique_short_used") == 7920 and o.get("max_reuse") == MAX_REUSE and o.get("min_reuse") == MIN_REUSE
    rd = {int(k): int(v) for k, v in (o.get("reuse_distribution") or {}).items()}
    assert sum(rd.values()) == 7920 and sum(k * v for k, v in rd.items()) == 35325
    assert set(rd) <= {MIN_REUSE, MAX_REUSE}
    st = o.get("short_tokens") or {}
    assert 1 <= st.get("min", 0) <= st.get("p50", 0) <= st.get("p90", 0) <= st.get("max", 0) <= 480
    assert o.get("decisions_rows_copied") == 241 and o.get("decisions_sha256") == DECISIONS_SHA
    assert len(str(o.get("sha256") or "")) == 64
    pools = doc.get("pools") or {}
    assert pools == {"simple_unique": 3960, "multi_unique": 3960, "total_unique": 7920,
                     "simple_multi_code_intersection": 0}
    src = doc.get("sources") or {}
    assert src["simple_summary"]["n"] == 3960 and src["multi_summary"]["n"] == 3960
    assert src["decisions"]["rows"] == 241 and src["decisions"]["sha256"] == DECISIONS_SHA
    assert src["simple_summary"]["sha256"] == old.sha256_file(repo / "reports" / "short_solutions_summary_2026-12.json")
    assert src["multi_summary"]["sha256"] == old.sha256_file(repo / "reports" / "compositional_short_solutions_summary_2026-12.json")
    assert src["simple_summary"]["sha256"] == SIMPLE_SHA and src["multi_summary"]["sha256"] == MULTI_SHA
    fp = doc.get("fingerprint") or {}
    assert fp == {"eval_items": 220, "ast_hit_samples": 0, "5gram_hit_samples": 0, "max_eval_overlap": 0.0}
    gates = doc.get("gates") or {}
    assert gates and all(g.get("pass") is True for g in gates.values()), "gates 未全过"
    assert "single_variable_align100" in (doc.get("notes") or {})
    sel = doc.get("selection") or {}
    assert sel.get("chosen") == 35325 and sel.get("unique_used") == 7920
    return o


def selftest(repo: Path = REPO) -> Dict[str, Any]:
    audit_path = repo / "reports" / "align100_data_merge_audit_2026-12.json"
    assert audit_path.is_file(), f"缺少 {audit_path}"
    doc = json.loads(audit_path.read_text(encoding="utf-8"))
    out = validate_audit(doc, repo)
    # 迷你选择确定性：用每族 2 条（共 48 条）验证配额/复用/确定性（不写盘、不依赖 light 编译器）
    simple = json.loads((repo / "reports" / "short_solutions_summary_2026-12.json").read_text(encoding="utf-8"))
    multi = json.loads((repo / "reports" / "compositional_short_solutions_summary_2026-12.json").read_text(encoding="utf-8"))
    mini_s = []
    for fam in sorted({s["family"] for s in simple["samples"]}):
        mini_s += [{k: v for k, v in s.items() if k != "code_tokens"}
                   for s in [x for x in simple["samples"] if x["family"] == fam][:2]]
    mini_m = []
    for fam in sorted({s["family"] for s in multi["samples"]}):
        mini_m += [{k: v for k, v in s.items() if k != "code_tokens"}
                   for s in [x for x in multi["samples"] if x["family"] == fam][:2]]
    a = aligned_lines(mini_s, mini_m, DEFAULT_SEED, _mini_encode, _mini_render)
    b = aligned_lines(mini_s, mini_m, DEFAULT_SEED, _mini_encode, _mini_render)
    assert a["lines"] == b["lines"] and len(a["lines"]) == 35325
    assert a["selection"]["chosen"] == 35325 and a["selection"]["unique_used"] == 48
    assert all(v in (FAMILY_MIN, FAMILY_MAX) for v in a["selection"]["family_counts"].values())
    rows = [json.loads(x) for x in a["lines"][:6]]
    assert all(r["kind"] == "light_only" and r["light_check"]["ok"] is True for r in rows)
    assert all(r["sequence_marked"].startswith("<TASK>") and "</CODE>" in r["sequence_marked"] for r in rows)
    print("SELFTEST OK T-1541 ALIGN100: "
          f"rows={out['rows']} short={out['short_rows']} simple={out['simple_rows']} multi={out['multi_rows']} "
          f"long={out['long_rows']} max_family={out['max_family_count']} min_family={out['min_family_count']} "
          f"min_reuse={out['min_reuse']} max_reuse={out['max_reuse']} "
          f"out_sha256={out['sha256']}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1541 ALIGN100 全对齐短解 Stage B 构建")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--vocab", default="data/unified/vocab_4096.json")
    ap.add_argument("--simple-summary", default=str(REPO / "reports" / "short_solutions_summary_2026-12.json"))
    ap.add_argument("--multi-summary", default=str(REPO / "reports" / "compositional_short_solutions_summary_2026-12.json"))
    ap.add_argument("--decisions", required=False)
    ap.add_argument("--out", required=False)
    ap.add_argument("--audit-out", default=str(AUDIT_OUT))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--skip-audit-write", action="store_true")
    args = ap.parse_args(argv)
    if args.build:
        if not args.decisions or not args.out:
            ap.error("--build 需要 --decisions 和 --out")
        return run_build(args)
    selftest(Path(args.repo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())