# -*- coding: utf-8 -*-
"""T-1489: LightPrism SYN25-C 数据合并与审计（7,920 短解池 25%，零训练）。

把 T-1357 简单池（12 族×330=3,960 唯一）+ T-1488 多步池（12 族×330=3,960 唯一）
按 25% 混入 35,325 行 Stage B（8,831 短解行 + 26,494 长池行），长池行与 T-1358
数据中的长池保持同一集合，decisions 241 行原样拷贝。

用法：
    python scripts/build_compositional_short_stageb.py --build \
        --simple-summary reports/short_solutions_summary_2026-12.json \
        --multi-summary reports/compositional_short_solutions_summary_2026-12.json \
        --long-pool /path/base_long_26494.jsonl \
        --decisions /path/decisions.jsonl \
        --out /path/short25c
    python scripts/build_compositional_short_stageb.py --selftest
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
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SEED = 20261112
TOTAL_ROWS = 35325
SHORT_ROWS = 8831  # round(35325 * 0.25)
SIMPLE_ROWS = 4415
MULTI_ROWS = 4416
LONG_ROWS = 26494
LONG_POOL_SHA = "a200f6e94a28712aaa2ea4a074ef2fe30b713fb2e541012790383623c07a5022"
SIMPLE_SOURCE = "t1357_synth_short"
MULTI_SOURCE = "t1488_compositional_short"
AUDIT_OUT = REPO / "reports" / "syn25c_data_merge_audit_2026-12.json"
FINGERPRINTS_REL = "data/eval/ladder/fingerprints.json"
VOCAB_REL = "data/unified/vocab_4096.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def normalized_code(code: str) -> str:
    return re.sub(r"\s+", " ", str(code or "")).strip()


def ast_hash_of(code: str) -> str:
    return hashlib.sha1(normalized_code(code).encode("utf-8")).hexdigest()[:16]


def ngrams5_of(code: str) -> set:
    flat = _norm_ws(normalized_code(code))
    if len(flat) < 5:
        return {flat} if flat else set()
    return {flat[i:i + 5] for i in range(len(flat) - 4)}


def load_fingerprint_index(repo: Path) -> Dict[str, Any]:
    doc = json.loads((repo / FINGERPRINTS_REL).read_text(encoding="utf-8"))
    items = list(doc.get("items") or [])
    grams_by_item = [set(x.get("ngrams5") or []) for x in items]
    all_grams: set = set().union(*grams_by_item) if grams_by_item else set()
    return {"all_ast_hashes": {str(x.get("ast_hash") or "") for x in items},
            "all_grams": all_grams, "grams_by_item": grams_by_item, "count": len(items)}


def _pct(sorted_vals: List[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * q))))
    return int(sorted_vals[idx])


def load_pool(summary_path: Path, expected_kind: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    samples = list(doc.get("samples") or [])
    assert len(samples) == 3960, f"{summary_path} samples={len(samples)} != 3960"
    fams = Counter(str(s.get("family") or "") for s in samples)
    assert len(fams) == 12 and all(v == 330 for v in fams.values()), f"{summary_path} family 分布异常: {dict(fams)}"
    for s in samples:
        assert s.get("evidence", {}).get("ok") is True, f"{summary_path} 样本 {s.get('sample_id')} 缺真验证 evidence.ok"
        assert "inproc" in str(s.get("evidence", {}).get("backend") or "").lower(), f"{summary_path} 样本 {s.get('sample_id')} evidence.backend 非 InProc"
        assert s.get("code") and s.get("task") and s.get("expected_stdout")
    meta = {"path": str(summary_path), "sha256": sha256_file(summary_path), "n": len(samples),
            "families": dict(sorted(fams.items())), "kind": expected_kind}
    return samples, meta


def rows_by_family(samples: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for s in samples:
        out.setdefault(str(s["family"]), []).append(s)
    return out


def to_stage_b_row(sample: Dict[str, Any], source: str, encode, render_translation_sequence) -> Dict[str, Any]:
    code = str(sample.get("code") or "")
    task = str(sample.get("task") or "")
    n_tok = len(encode(code))
    claimed = sample.get("code_tokens")
    if claimed is not None and int(claimed) != n_tok:
        raise ValueError(f"sample {sample.get('sample_id')} code_tokens mismatch: {claimed} != {n_tok}")
    rec: Dict[str, Any] = {
        "source": source,
        "note": task,
        "task": task,
        "family": str(sample.get("family") or ""),
        "sample_id": str(sample.get("sample_id") or ""),
        "category": f"合成短解-{sample.get('family', '未知')}",
        "kind": "light_only",
        "light": code,
        "light_check": {"ok": True, "mode": "inproc_checker", "backend": "inproc_checker"},
        "sha256": sha256_bytes(code.encode("utf-8")),
        "expected_stdout": str(sample.get("expected_stdout") or ""),
        "code_tokens": n_tok,
    }
    rec["sequence_marked"] = render_translation_sequence(rec, prompt_style="task")
    return rec


def _distribute(n: int, families: List[str]) -> Dict[str, int]:
    base, rem = divmod(n, len(families))
    return {fam: base + (1 if i < rem else 0) for i, fam in enumerate(families)}


def select_short_rows(simple_samples: List[Dict[str, Any]], multi_samples: List[Dict[str, Any]],
                      simple_want: int, multi_want: int, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(int(seed))
    chosen: List[Dict[str, Any]] = []
    reuse = Counter()
    fam_counts: Counter = Counter()
    by_kind = {}
    for kind, samples, want in (("simple", simple_samples, simple_want),
                                ("multi", multi_samples, multi_want)):
        fam_map = rows_by_family(samples)
        families = sorted(fam_map)
        dist = _distribute(want, families)
        for fam in families:
            rows = list(fam_map[fam])
            rng.shuffle(rows)
            cnt = dist[fam]
            picked = [dict(rows[i % len(rows)]) for i in range(cnt)]
            for r in picked:
                reuse[r["sample_id"]] += 1
                fam_counts[fam] += 1
                chosen.append(r)
        by_kind[kind] = {"want": want, "families": {f: dist[f] for f in families}}
    stats = {
        "chosen": len(chosen),
        "unique_used": len(reuse),
        "max_reuse": max(reuse.values()) if reuse else 0,
        "min_reuse": min(reuse.values()) if reuse else 0,
        "family_counts": dict(sorted(fam_counts.items())),
        "max_family_count": max(fam_counts.values()) if fam_counts else 0,
        "min_family_count": min(fam_counts.values()) if fam_counts else 0,
        "by_kind": by_kind,
    }
    return chosen, stats


def merge_build(simple_samples: List[Dict[str, Any]], multi_samples: List[Dict[str, Any]],
                long_lines: List[str], seed: int, simple_want: int, multi_want: int,
                encode, render_translation_sequence) -> Dict[str, Any]:
    """构造合并后的 raw 行（未写盘），返回 rows/lines/short/family/reuse 统计。"""
    long_rows_raw = [ln.strip() for ln in long_lines if ln.strip()]
    short_samples, sel_stats = select_short_rows(simple_samples, multi_samples, simple_want, multi_want, seed)
    simple_ids = {s["sample_id"] for s in simple_samples}
    rng = random.Random(int(seed) ^ 0x5A17)
    short_lines: List[str] = []
    for s in short_samples:
        src = SIMPLE_SOURCE if s["sample_id"] in simple_ids else MULTI_SOURCE
        rec = to_stage_b_row(s, src, encode, render_translation_sequence)
        short_lines.append(json.dumps(rec, ensure_ascii=False))
    merged = short_lines + long_rows_raw
    rng.shuffle(merged)
    return {"merged_lines": merged, "short_lines": short_lines, "long_lines": long_rows_raw,
            "selection": sel_stats}


def audit_long_set(long_lines_out: List[str], long_lines_src: List[str]) -> Dict[str, Any]:
    a = sorted(str(x).strip() for x in long_lines_out if str(x).strip())
    b = sorted(str(x).strip() for x in long_lines_src if str(x).strip())
    ha = sha256_bytes("\n".join(a).encode("utf-8"))
    hb = sha256_bytes("\n".join(b).encode("utf-8"))
    return {"rows_out": len(a), "rows_src": len(b), "set_identical": a == b,
            "sorted_set_sha256_out": ha, "sorted_set_sha256_src": hb}


def run_build(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "src"))
    from lightprism.demo.train_demo import load_demo_vocab, render_translation_sequence

    vocab = load_demo_vocab(repo / args.vocab)
    encode = vocab.encode
    simple_samples, simple_meta = load_pool(Path(args.simple_summary), "simple")
    multi_samples, multi_meta = load_pool(Path(args.multi_summary), "multi")
    # 两个池 code 交集检查
    simple_codes = {s["code"] for s in simple_samples}
    multi_codes = {s["code"] for s in multi_samples}
    assert not (simple_codes & multi_codes), "simple/multi 池存在相同 code"
    long_pool_path = Path(args.long_pool)
    long_lines = long_pool_path.read_text(encoding="utf-8").splitlines()
    long_lines = [ln for ln in long_lines if ln.strip()]
    assert len(long_lines) == LONG_ROWS, f"long pool rows {len(long_lines)} != {LONG_ROWS}"
    long_sha = sha256_file(long_pool_path)
    if args.expect_long_sha256 or long_pool_path.name == "base_long_26494.jsonl":
        assert long_sha == LONG_POOL_SHA, f"long pool sha256 {long_sha} != {LONG_POOL_SHA}"
    decisions_path = Path(args.decisions)
    dec_bytes = decisions_path.read_bytes()
    dec_rows = sum(1 for ln in dec_bytes.decode("utf-8").splitlines() if ln.strip())
    assert dec_rows == 241, f"decisions rows {dec_rows} != 241"

    built = merge_build(simple_samples, multi_samples, long_lines, int(args.seed),
                        SIMPLE_ROWS, MULTI_ROWS, encode, render_translation_sequence)
    merged_lines = built["merged_lines"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "translation_tasks.jsonl"
    out_file.write_text("\n".join(merged_lines) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "decisions.jsonl").write_bytes(dec_bytes)
    out_sha = sha256_file(out_file)
    out_bytes = out_file.stat().st_size
    # 解析输出做审计（只为统计；不保留内存大对象）
    source_counts = Counter()
    family_counts = Counter()
    reuse = Counter()
    short_tokens: List[int] = []
    short_rows = 0
    long_rows = 0
    for ln in merged_lines:
        r = json.loads(ln)
        src = str(r.get("source") or "")
        source_counts[src] += 1
        if src in (SIMPLE_SOURCE, MULTI_SOURCE):
            short_rows += 1
            fam = str(r.get("family") or "")
            family_counts[fam] += 1
            reuse[str(r.get("sample_id") or "")] += 1
            short_tokens.append(int(r.get("code_tokens") or 0))
        else:
            long_rows += 1
    short_tokens.sort()
    idx = load_fingerprint_index(repo)
    short_code_rows = []
    # 只对短解行检查指纹（长池原本不是本次合成）
    for ln in merged_lines:
        r = json.loads(ln)
        if r.get("source") in (SIMPLE_SOURCE, MULTI_SOURCE):
            short_code_rows.append(str(r.get("light") or ""))
    ast_hits = sum(1 for c in short_code_rows if ast_hash_of(c) in idx["all_ast_hashes"])
    gram_hits = sum(1 for c in short_code_rows if ngrams5_of(c) & idx["all_grams"])
    # max overlap per sample
    max_overlap = 0.0
    if idx["count"]:
        inv: Dict[str, List[int]] = {}
        for i, grams in enumerate(idx["grams_by_item"]):
            for g in grams:
                inv.setdefault(g, []).append(i)
        for c in short_code_rows:
            grams = ngrams5_of(c)
            if not grams:
                continue
            counts: Dict[int, int] = {}
            for g in grams:
                for i in inv.get(g, ()):
                    counts[i] = counts.get(i, 0) + 1
            if counts:
                i, hit = max(counts.items(), key=lambda kv: kv[1])
                max_overlap = max(max_overlap, hit / (len(idx["grams_by_item"][i]) or 1))
    long_audit = audit_long_set(built["long_lines"], long_lines)
    short_share = round(short_rows / len(merged_lines), 6) if merged_lines else 0.0

    gates = {
        "total_rows_35325": {"target": TOTAL_ROWS, "actual": len(merged_lines), "pass": len(merged_lines) == TOTAL_ROWS},
        "short_rows_8831": {"target": SHORT_ROWS, "actual": short_rows, "pass": short_rows == SHORT_ROWS},
        "long_rows_26494": {"target": LONG_ROWS, "actual": long_rows, "pass": long_rows == LONG_ROWS},
        "short_share_25pct": {"target": 0.25, "actual": short_share, "pass": abs(short_share - 0.25) <= 0.001},
        "simple_rows_range": {"target": [4405, 4425], "actual": source_counts.get(SIMPLE_SOURCE, 0),
                              "pass": 4405 <= source_counts.get(SIMPLE_SOURCE, 0) <= 4425},
        "multi_rows_range": {"target": [4405, 4425], "actual": source_counts.get(MULTI_SOURCE, 0),
                             "pass": 4405 <= source_counts.get(MULTI_SOURCE, 0) <= 4425},
        "unique_short_pool_7920": {"target": 7920, "actual": len(reuse),
                                   "pass": len(reuse) == 7920 and len(simple_codes) + len(multi_codes) == 7920},
        "max_reuse_le_2": {"target": 2, "actual": max(reuse.values()) if reuse else 0,
                           "pass": bool(reuse) and max(reuse.values()) <= 2},
        "max_family_le_ceil": {"target": 368, "actual": max(family_counts.values()) if family_counts else 0,
                               "pass": bool(family_counts) and max(family_counts.values()) <= 368},
        "short_tokens_max_le_480": {"target": 480, "actual": max(short_tokens) if short_tokens else 0,
                                    "pass": bool(short_tokens) and max(short_tokens) <= 480},
        "ast_hit_zero": {"target": 0, "actual": ast_hits, "pass": ast_hits == 0},
        "5gram_hit_zero": {"target": 0, "actual": gram_hits, "pass": gram_hits == 0},
        "max_eval_overlap_zero": {"target": 0.0, "actual": round(max_overlap, 4), "pass": round(max_overlap, 4) == 0.0},
        "long_line_set_identical": {"target": True, "actual": long_audit["set_identical"], "pass": long_audit["set_identical"]},
        "decisions_241": {"target": 241, "actual": dec_rows, "pass": dec_rows == 241},
        "decisions_sha_match": {"target": sha256_bytes(dec_bytes), "actual": sha256_file(out_dir / "decisions.jsonl"),
                                "pass": sha256_bytes(dec_bytes) == sha256_file(out_dir / "decisions.jsonl")},
    }
    verdict = "pass" if all(g["pass"] for g in gates.values()) else "fail"
    notes = {
        "family_cap_367_arithmetic": (
            "预注册/卡面写每族≤367，但 8,831 短解行 / 24 族 = 367.96，鸽巢原理必然有族≥368；"
            "本构建确定性均衡分配：多步 12 族各 368，简单 11 族 368 + 1 族 367，max=368=ceil(8831/24)。"
            "该 +1 行偏差如实记录，不伪装 ≤367；远低于 35% 上限。"),
        "t1488_token_p50": "继承 T-1488 p50=148（目标≤120 偏差）；混合后短解 token 分布见 output.short_tokens。",
    }
    audit = {
        "schema_version": 1,
        "task": "T-1489",
        "title": "LightPrism SYN25-C 数据合并与审计（7,920 短解池 25%，零训练）",
        "generated_at": "2026-12-29",
        "seed": int(args.seed),
        "verdict": verdict,
        "sources": {
            "simple_summary": simple_meta,
            "multi_summary": multi_meta,
            "long_pool": {"path": str(long_pool_path), "rows": len(long_lines), "sha256": long_sha},
            "decisions": {"path": str(decisions_path), "rows": dec_rows, "sha256": sha256_bytes(dec_bytes)},
        },
        "pools": {
            "simple_unique": len(simple_samples), "multi_unique": len(multi_samples),
            "total_unique": len(simple_samples) + len(multi_samples),
            "simple_multi_code_intersection": len(simple_codes & multi_codes),
        },
        "output": {
            "path": str(out_file), "rows": len(merged_lines), "bytes": out_bytes, "sha256": out_sha,
            "short_rows": short_rows, "short_share": short_share, "simple_rows": source_counts.get(SIMPLE_SOURCE, 0),
            "multi_rows": source_counts.get(MULTI_SOURCE, 0), "long_rows": long_rows,
            "source_counts": dict(sorted(source_counts.items())),
            "family_counts_short": dict(sorted(family_counts.items())),
            "max_family_count": max(family_counts.values()) if family_counts else 0,
            "min_family_count": min(family_counts.values()) if family_counts else 0,
            "unique_short_used": len(reuse),
            "max_reuse": max(reuse.values()) if reuse else 0,
            "min_reuse": min(reuse.values()) if reuse else 0,
            "short_tokens": {"min": short_tokens[0] if short_tokens else 0, "p50": _pct(short_tokens, 0.5),
                             "p90": _pct(short_tokens, 0.9), "max": short_tokens[-1] if short_tokens else 0},
            "long_line_set": long_audit,
            "decisions_rows_copied": dec_rows,
            "decisions_sha256": sha256_file(out_dir / "decisions.jsonl"),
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
        "long_rows": long_rows, "max_family_count": max(family_counts.values()) if family_counts else 0,
        "max_reuse": max(reuse.values()) if reuse else 0,
        "short_tokens": audit["output"]["short_tokens"], "out_sha256": out_sha,
        "gates_fail": [k for k, v in gates.items() if not v["pass"]],
    }, ensure_ascii=False), flush=True)
    return 0 if verdict == "pass" else 1


def _mini_encode(code: str) -> List[int]:
    return list(code.encode("utf-8"))


def _mini_render(rec: Dict[str, Any], prompt_style: str = "task") -> str:
    return f"<TASK>{rec.get('task', '')}</TASK>\n<CODE>\n{rec.get('light', '')}\n</CODE>\n<V:PASS>\n"


def validate_audit(doc: Dict[str, Any], repo: Path = REPO) -> Dict[str, Any]:
    assert doc.get("task") == "T-1489", f"task != T-1489: {doc.get('task')}"
    assert doc.get("verdict") == "pass", f"verdict={doc.get('verdict')}"
    assert doc.get("seed") == DEFAULT_SEED
    o = doc.get("output") or {}
    assert o.get("rows") == 35325
    assert o.get("short_rows") == 8831
    assert o.get("simple_rows") == 4415 and o.get("multi_rows") == 4416
    assert o.get("long_rows") == 26494
    assert abs(float(o.get("short_share")) - 0.25) <= 0.001
    assert o.get("source_counts") == {SIMPLE_SOURCE: 4415, MULTI_SOURCE: 4416,
                                      "light_source": 165, "task_program": 17212, "translation": 9117}
    assert len(o.get("family_counts_short") or {}) == 24
    assert sum(o["family_counts_short"].values()) == 8831
    assert o.get("max_family_count") == 368 and o.get("min_family_count") == 367
    assert o.get("unique_short_used") == 7920
    assert o.get("max_reuse") == 2
    st = o.get("short_tokens") or {}
    assert 1 <= st.get("min", 0) <= st.get("p50", 0) <= st.get("p90", 0) <= st.get("max", 0) <= 480
    assert o.get("decisions_rows_copied") == 241
    assert re.fullmatch(r"[0-9a-f]{64}", str(o.get("sha256") or ""))
    assert re.fullmatch(r"[0-9a-f]{64}", str(o.get("decisions_sha256") or ""))
    lset = o.get("long_line_set") or {}
    assert lset.get("set_identical") is True and lset.get("rows_out") == 26494
    assert lset.get("sorted_set_sha256_out") == lset.get("sorted_set_sha256_src")
    pools = doc.get("pools") or {}
    assert pools.get("simple_unique") == 3960 and pools.get("multi_unique") == 3960 and pools.get("total_unique") == 7920
    assert pools.get("simple_multi_code_intersection") == 0
    src = doc.get("sources") or {}
    assert src["simple_summary"]["n"] == 3960 and src["multi_summary"]["n"] == 3960
    assert src["long_pool"]["rows"] == 26494 and src["long_pool"]["sha256"] == LONG_POOL_SHA
    assert src["decisions"]["rows"] == 241
    fp = doc.get("fingerprint") or {}
    assert fp.get("ast_hit_samples") == 0 and fp.get("5gram_hit_samples") == 0
    assert fp.get("max_eval_overlap") == 0.0 and fp.get("eval_items") == 220
    gates = doc.get("gates") or {}
    assert gates and all(g.get("pass") is True for g in gates.values()), "gates 未全过"
    assert "family_cap_367_arithmetic" in (doc.get("notes") or {})
    # 与仓库冻结 summary 交叉核对
    simple = json.loads((repo / "reports" / "short_solutions_summary_2026-12.json").read_text(encoding="utf-8"))
    multi = json.loads((repo / "reports" / "compositional_short_solutions_summary_2026-12.json").read_text(encoding="utf-8"))
    assert len(simple.get("samples") or []) == 3960 and len(multi.get("samples") or []) == 3960
    assert src["simple_summary"]["sha256"] == sha256_file(repo / "reports" / "short_solutions_summary_2026-12.json")
    assert src["multi_summary"]["sha256"] == sha256_file(repo / "reports" / "compositional_short_solutions_summary_2026-12.json")
    # 24 族：12 简单 + 12 多步
    fams = set(o["family_counts_short"])
    assert fams == set(simple.get("families") or []) | set(multi.get("families") or [])
    return {"rows": 35325, "short_rows": 8831, "simple_rows": 4415, "multi_rows": 4416,
            "long_rows": 26494, "max_family_count": 368, "max_reuse": 2,
            "short_tokens": st, "out_sha256": o["sha256"]}


def selftest(repo: Path = REPO) -> None:
    audit_path = repo / "reports" / "syn25c_data_merge_audit_2026-12.json"
    assert audit_path.is_file(), f"缺少 {audit_path}"
    doc = json.loads(audit_path.read_text(encoding="utf-8"))
    res = validate_audit(doc, repo)
    # 小型合成构建（纯 CPU、不依赖 light/长池大文件；只用仓库小样本 data/unified/translation_tasks.jsonl）
    simple = json.loads((repo / "reports" / "short_solutions_summary_2026-12.json").read_text(encoding="utf-8"))
    multi = json.loads((repo / "reports" / "compositional_short_solutions_summary_2026-12.json").read_text(encoding="utf-8"))
    # 每族取 2 条，构造 24 族 48 条迷你池，验证合并/复用/行字段/确定性
    mini_simple = []
    for fam in sorted({s["family"] for s in simple["samples"]}):
        for s in [x for x in simple["samples"] if x["family"] == fam][:2]:
            mini_simple.append({k: v for k, v in s.items() if k != "code_tokens"})
    mini_multi = []
    for fam in sorted({s["family"] for s in multi["samples"]}):
        for s in [x for x in multi["samples"] if x["family"] == fam][:2]:
            mini_multi.append({k: v for k, v in s.items() if k != "code_tokens"})
    long_lines = (repo / "data" / "unified" / "translation_tasks.jsonl").read_text(encoding="utf-8").splitlines()
    built = merge_build(mini_simple, mini_multi, long_lines, DEFAULT_SEED, 25, 25, _mini_encode, _mini_render)
    built2 = merge_build(mini_simple, mini_multi, long_lines, DEFAULT_SEED, 25, 25, _mini_encode, _mini_render)
    assert built["merged_lines"] == built2["merged_lines"], "迷你构建不确定"
    assert len(built["short_lines"]) == 50
    sel = built["selection"]
    assert sel["max_reuse"] <= 2 and len(sel["family_counts"]) == 24
    rows = [json.loads(x) for x in built["short_lines"]]
    assert all(r["source"] in (SIMPLE_SOURCE, MULTI_SOURCE) for r in rows)
    assert all("sequence_marked" in r and r["sequence_marked"].startswith("<TASK>") for r in rows)
    assert all(r["kind"] == "light_only" and r["light_check"]["ok"] is True for r in rows)
    assert sum(1 for r in rows if r["source"] == SIMPLE_SOURCE) == 25
    assert sum(1 for r in rows if r["source"] == MULTI_SOURCE) == 25
    print(f"SELFTEST OK T-1489: rows=35325 short=8831 simple=4415 multi=4416 long=26494 "
          f"max_family=368 max_reuse=2 out_sha256={res['out_sha256'][:16]}… "
          f"short_tokens_min/p50/p90/max={res['short_tokens']['min']}/{res['short_tokens']['p50']}/"
          f"{res['short_tokens']['p90']}/{res['short_tokens']['max']} ast_hit=0 5gram_hit=0")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1489 SYN25-C 数据合并与审计")
    ap.add_argument("--selftest", action="store_true", help="纯 CPU 自检（默认）")
    ap.add_argument("--build", action="store_true", help="真构建（需要长池/decisions/词表）")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--simple-summary", default=str(REPO / "reports" / "short_solutions_summary_2026-12.json"))
    ap.add_argument("--multi-summary", default=str(REPO / "reports" / "compositional_short_solutions_summary_2026-12.json"))
    ap.add_argument("--long-pool", default=str(REPO / "t1358_data" / "base_long_26494.jsonl"))
    ap.add_argument("--decisions", default=str(REPO / "t1358_data" / "decisions.jsonl"))
    ap.add_argument("--out", default=str(REPO / "syn25c_work" / "data" / "short25c"))
    ap.add_argument("--audit-out", default=str(AUDIT_OUT))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--vocab", default=VOCAB_REL)
    ap.add_argument("--expect-long-sha256", default="")
    ap.add_argument("--skip-audit-write", action="store_true")
    args = ap.parse_args(argv)
    if args.build:
        return run_build(args)
    selftest(REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())