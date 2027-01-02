#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1885：配对因果数据 v2 确定性生成器（失败 pre → 决策 → 验证 → 修复 post）。

* 固定 seed（默认 20270102），生成 3,000 条（checker_fail / runtime / semantic 各 1,000）
  合成修复配对；全部写入外部文件 `G:\\t\\paircausal_v2\\paircausal_v2.jsonl`，不入 git。
* 每条含 pre `<CODE>…</CODE>` + 失败 `<V:ERR=CHECKER_FAIL|ERR=RUNTIME>` → 决策
  `<D:EDIT=PATCH>`/`<D:RETRY=YES>` → `<D:NEXT=EDIT>` → 修复 post `<CODE>…</CODE>` + `<V:PASS>`，
  并给出可直接训练/审计的 `sequence_marked`（沿用 T-1838 的多 `<CODE>/<V>` 序列 schema）。
* 防泄漏审计：与 L0..L3、repair_pairs_smoke.jsonl（及存在时的 eval_pairs.jsonl）做
  id / 5-gram / 代码骨架重合检查，任何命中都拒绝生成（抛错退出非零）。
* 输出 manifest（rows/sha256/seed/类别计数/泄漏审计）与规格文档；本数据**不自动成为
  训练变量**，是否进入 DECSFT / 下一轮实验由后续预注册决定。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from lightprism.sequence import parse_sequence  # noqa: E402
from lightprism.tokens import TokenSpace  # noqa: E402

TASK_ID = "T-1885"
DEFAULT_SEED = 20270102
TOTAL_ROWS = 3000
CLASS_COUNTS = {"checker_fail": 1000, "runtime": 1000, "semantic": 1000}
DEFAULT_OUT = Path(r"G:\t\paircausal_v2\paircausal_v2.jsonl")
MANIFEST_PATH = REPO / "reports" / "paircausal_v2_manifest_2027-01d.json"
PRE_DECISIONS = (("EDIT", "PATCH"), ("RETRY", "YES"))
ON_FAIL_DECISIONS = (("NEXT", "EDIT"), ("EDIT", "PATCH"))
EXPECTED_PRE_VALIDATION = {"checker_fail": "ERR=CHECKER_FAIL", "runtime": "ERR=RUNTIME",
                           "semantic": "ERR=CHECKER_FAIL"}
EVAL_PAIRS_CANDIDATES = (
    Path(os.environ.get("PAIRCAUSAL_EVAL_PAIRS", "")) if os.environ.get("PAIRCAUSAL_EVAL_PAIRS") else None,
    Path(r"G:\t\paircausal_run\eval_pairs.jsonl"),
)

_KEYWORDS = {
    "段落", "设", "为", "打印", "返回", "如果", "那么", "否则", "遍历", "在", "当",
    "加", "减", "乘", "除", "小于", "大于", "等于", "并且", "或", "结束", "循环",
}
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[\u4e00-\u9fff]+|[0-9]+")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _tokens(text: Any) -> List[str]:
    """按行切 token，并在行间插入 <NL> 标记，避免跨行偶然 5-gram 重合。"""
    s = str(text or "").replace("\r\n", "\n")
    out: List[str] = []
    for i, line in enumerate(s.split("\n")):
        if i > 0:
            out.append("<NL>")
        out.extend(_TOKEN_RE.findall(line))
    return out


def ngrams(text: Any, n: int = 5) -> Set[Tuple[str, ...]]:
    toks = _tokens(text)
    if len(toks) < n:
        return set()
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _skeleton_line(line: str) -> str:
    out = []
    for tok in _tokens(line):
        out.append(tok if tok in _KEYWORDS else "X")
    return " ".join(out)


def skeleton(text: Any) -> str:
    lines = []
    for raw in str(text or "").replace("\r\n", "\n").split("\n"):
        s = _skeleton_line(raw)
        if s:
            lines.append(s)
    return "\n".join(lines)


def _make_pair(idx: int, error_class: str, rng: random.Random) -> Dict[str, Any]:
    """三条独立合成模板；标识符统一 v2_<idx> 前缀、数值取 101..899，避免与评测集 5-gram 偶然重合。"""
    tag = f"v2_{idx:04d}"
    if error_class == "checker_fail":
        family = "ARITH3-CHECKER"
        a, b, c = rng.randint(101, 899), rng.randint(101, 899), rng.randint(101, 899)
        task = f"把 {a}、{b}、{c} 三个数相加并打印结果。"
        pre_code = (f"设 {tag}_a 为 {a}\n设 {tag}_b 为 {b}\n设 {tag}_c 为 {c}\n"
                    f"设 {tag}_ab 为 {tag}_a 加 {tag}_b\n打印 {tag}_ab\n")
        post_code = (f"设 {tag}_a 为 {a}\n设 {tag}_b 为 {b}\n设 {tag}_c 为 {c}\n"
                     f"设 {tag}_ab 为 {tag}_a 加 {tag}_b\n设 {tag}_abc 为 {tag}_ab 加 {tag}_c\n"
                     f"打印 {tag}_abc\n")
        bug = "漏加第三个数"
        decisions = {"PLAN": "DIRECT", "CTX": "KEEP", "EDIT": "PATCH", "NEXT": "EDIT", "RETRY": "YES"}
    elif error_class == "runtime":
        family = "LIST-INDEX-RUNTIME"
        nums = ", ".join(str(rng.randint(211, 899)) for _ in range(3))
        bad_idx = rng.randint(3, 5)
        good_idx = rng.randint(0, 2)
        task = f"从列表 [{nums}] 中取第 {good_idx + 1} 个元素并打印。"
        pre_code = (f"设 {tag}_arr 为 [{nums}]\n设 {tag}_i 为 {bad_idx}\n"
                    f"打印 {tag}_arr[{tag}_i]\n")
        post_code = (f"设 {tag}_arr 为 [{nums}]\n设 {tag}_i 为 {good_idx}\n"
                     f"打印 {tag}_arr[{tag}_i]\n")
        bug = "索引越界导致运行错误"
        decisions = {"PLAN": "DIRECT", "CTX": "KEEP", "EDIT": "PATCH", "NEXT": "FIX", "RETRY": "YES"}
    else:  # semantic
        family = "SCALE-SEMANTIC"
        a, factor = rng.randint(101, 899), rng.randint(3, 9)
        task = f"把 {a} 乘以 {factor} 并打印结果。"
        pre_code = (f"设 {tag}_x 为 {a}\n设 {tag}_k 为 {factor}\n"
                    f"设 {tag}_tmp 为 {tag}_x 加 {tag}_k\n设 {tag}_v 为 {tag}_tmp\n打印 {tag}_v\n")
        post_code = (f"设 {tag}_x 为 {a}\n设 {tag}_k 为 {factor}\n"
                     f"设 {tag}_tmp 为 {tag}_x 乘 {tag}_k\n设 {tag}_v 为 {tag}_tmp\n打印 {tag}_v\n")
        bug = "把乘法写成加法（语义错）"
        decisions = {"PLAN": "DIRECT", "CTX": "KEEP", "EDIT": "REWRITE", "NEXT": "EDIT", "RETRY": "YES"}
    pre_validation = EXPECTED_PRE_VALIDATION[error_class]
    decision_tokens = [f"<D:{p}={o}>" for p, o in PRE_DECISIONS] + \
                      [f"<D:{p}={o}>" for p, o in ON_FAIL_DECISIONS]
    # 额外 task-specific 决策 token 保持可用（不改变字段口径）
    decisions = dict(decisions)
    golden_post = post_code
    lines = [f"<TASK>{task}</TASK>"]
    lines += [f"<D:{p}={o}>" for p, o in PRE_DECISIONS]
    lines += [f"<CODE>\n{pre_code}</CODE>", f"<V:{pre_validation}>"]
    lines += [f"<D:{p}={o}>" for p, o in ON_FAIL_DECISIONS]
    lines += [f"<CODE>\n{golden_post}</CODE>", "<V:PASS>"]
    sequence_marked = "\n".join(lines)
    return {
        "sample_id": f"V2-{error_class}-{idx:04d}",
        "family": family,
        "task": task,
        "bug": bug,
        "error_class": error_class,
        "pre_code": pre_code,
        "pre_validation": pre_validation,
        "post_code": golden_post,
        "post_validation": "PASS",
        "decisions": decisions,
        "decision_tokens": decision_tokens,
        "sequence_marked": sequence_marked,
        "synthetic": True,
    }


def _eval_texts_from_ladder() -> Iterable[Tuple[str, str]]:
    for level in ("L0", "L1", "L2", "L3"):
        p = REPO / "data" / "eval" / "ladder" / f"{level}.json"
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for item in data if isinstance(data, list) else []:
            ident = str(item.get("id") or "")
            for key in ("prompt", "task", "reference", "source", "expect", "expected_stdout"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    yield ident, val


def _eval_texts_from_jsonl(path: Path, id_keys=("sample_id", "id", "pair_id")) -> Iterable[Tuple[str, str]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ident = ""
            for k in id_keys:
                if rec.get(k) is not None:
                    ident = str(rec[k])
                    break
            for key in ("task", "pre_code", "gold_post_code", "post_code", "generated_text"):
                val = rec.get(key)
                if isinstance(val, str) and val.strip():
                    yield ident, val


def _find_eval_pairs() -> Path | None:
    for cand in EVAL_PAIRS_CANDIDATES:
        if cand is not None and Path(cand).is_file():
            return Path(cand)
    return None


def collect_eval_corpus() -> List[Dict[str, Any]]:
    sources = []
    ladder_p = REPO / "data" / "eval" / "ladder"
    for level in ("L0", "L1", "L2", "L3"):
        p = ladder_p / f"{level}.json"
        if p.is_file():
            sources.append({"kind": "ladder", "path": str(p.relative_to(REPO)),
                            "sha256": sha256_file(p),
                            "texts": list(_eval_texts_from_ladder_level(p))})
    smoke = REPO / "data" / "eval" / "repair_pairs_smoke.jsonl"
    if smoke.is_file():
        sources.append({"kind": "repair_pairs_smoke", "path": str(smoke.relative_to(REPO)),
                        "sha256": sha256_file(smoke),
                        "texts": list(_eval_texts_from_jsonl(smoke))})
    ep = _find_eval_pairs()
    if ep is not None:
        sources.append({"kind": "eval_pairs", "path": str(ep), "sha256": sha256_file(ep),
                        "texts": list(_eval_texts_from_jsonl(ep))})
    return sources


def _eval_texts_from_ladder_level(p: Path) -> List[Tuple[str, str]]:
    data = json.loads(p.read_text(encoding="utf-8"))
    out: List[Tuple[str, str]] = []
    for item in data if isinstance(data, list) else []:
        ident = str(item.get("id") or "")
        for key in ("prompt", "task", "reference", "source", "expect", "expected_stdout"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                out.append((ident, val))
    return out


def build_dataset(seed: int = DEFAULT_SEED, total_rows: int = TOTAL_ROWS) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    idx = 0
    for cls in ("checker_fail", "runtime", "semantic"):
        n = CLASS_COUNTS[cls] if total_rows == TOTAL_ROWS else max(1, total_rows // 3)
        for _ in range(n):
            idx += 1
            rows.append(_make_pair(idx, cls, rng))
    return rows


def audit_leakage(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sources = collect_eval_corpus()
    gen_ids: Set[str] = set()
    gen_ngrams: Set[Tuple[str, ...]] = set()
    gen_skels: Set[str] = set()
    for r in rows:
        gen_ids.add(str(r["sample_id"]))
        for key in ("task", "pre_code", "post_code"):
            gen_ngrams |= ngrams(r[key], 5)
            if key in ("pre_code", "post_code"):
                gen_skels.add(skeleton(r[key]))
    audit_sources = []
    total_hits = 0
    for s in sources:
        src_ids: Set[str] = set()
        src_ngrams: Set[Tuple[str, ...]] = set()
        src_skels: Set[str] = set()
        for ident, text in s["texts"]:
            if ident:
                src_ids.add(ident)
            src_ngrams |= ngrams(text, 5)
            src_skels.add(skeleton(text))
        id_hits = sorted(gen_ids & src_ids)
        ng_hits = list(gen_ngrams & src_ngrams)
        sk_hits = sorted(gen_skels & src_skels)
        hits = len(id_hits) + len(ng_hits) + len(sk_hits)
        total_hits += hits
        audit_sources.append({
            "kind": s["kind"], "path": s["path"], "sha256": s["sha256"],
            "id_hits": len(id_hits), "ngram5_hits": len(ng_hits), "skeleton_hits": len(sk_hits),
            "hits": hits,
            "examples": {
                "id": id_hits[:3],
                "ngram5": [" ".join(x) for x in ng_hits[:3]],
                "skeleton": sk_hits[:3],
            },
        })
    eval_pairs_checked = any(x["kind"] == "eval_pairs" for x in audit_sources)
    return {
        "method": "id + 5-gram(normalized token) + code skeleton overlap; any hit => reject",
        "sources": audit_sources,
        "eval_pairs_checked": eval_pairs_checked,
        "total_hits": total_hits,
        "passed": total_hits == 0,
    }


def validate_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ts = TokenSpace()
    ids = set()
    for i, r in enumerate(rows):
        sid = str(r["sample_id"])
        if sid in ids:
            raise ValueError(f"duplicate sample_id: {sid}")
        ids.add(sid)
        for field in ("sample_id", "family", "task", "pre_code", "pre_validation",
                      "post_code", "post_validation", "decisions", "decision_tokens",
                      "sequence_marked"):
            if field not in r:
                raise ValueError(f"row {i} missing {field}")
        if r["pre_validation"] not in ("ERR=CHECKER_FAIL", "ERR=RUNTIME"):
            raise ValueError(f"row {sid} bad pre_validation {r['pre_validation']}")
        if r["post_validation"] != "PASS":
            raise ValueError(f"row {sid} post_validation != PASS")
        if "<D:EDIT=" not in r["sequence_marked"] or "<D:" not in r["sequence_marked"]:
            raise ValueError(f"row {sid} missing decision tokens")
        if r["sequence_marked"].count("</CODE>") < 2:
            raise ValueError(f"row {sid} needs >=2 CODE blocks")
        if "<V:PASS>" not in r["sequence_marked"]:
            raise ValueError(f"row {sid} missing <V:PASS>")
        for tok in r["decision_tokens"]:
            m = re.match(r"<D:([A-Z]+)=([A-Z0-9_]+)>$", tok)
            if not m:
                raise ValueError(f"row {sid} bad decision token {tok}")
            ts.decision(m.group(1), m.group(2))
        try:
            parse_sequence(r["sequence_marked"])
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"row {sid} sequence_marked parse failed: {exc}")
    counts = Counter(r["error_class"] for r in rows)
    return {"n": len(rows), "category_counts": dict(counts),
            "family_counts": dict(Counter(r["family"] for r in rows))}


def write_jsonl(rows: Sequence[Dict[str, Any]], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return sha256_file(out_path)


def build_all(seed: int = DEFAULT_SEED, total_rows: int = TOTAL_ROWS) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = build_dataset(seed=seed, total_rows=total_rows)
    stats = validate_rows(rows)
    leak = audit_leakage(rows)
    if not leak["passed"]:
        raise RuntimeError("leakage audit failed: " + json.dumps(leak, ensure_ascii=False))
    return rows, {"stats": stats, "leakage": leak}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build deterministic PAIRCAUSAL v2 dataset + manifest")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--rows", type=int, default=TOTAL_ROWS)
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args(argv)
    rows, meta = build_all(seed=args.seed, total_rows=args.rows)
    out_path = Path(args.out)
    digest = write_jsonl(rows, out_path)
    manifest = {
        "schema_version": 1,
        "task": TASK_ID,
        "name": "paircausal_v2",
        "seed": args.seed,
        "rows": len(rows),
        "sha256": digest,
        "output_path": str(out_path),
        "openi_upload_target": "OpenI 数据集 skywalk163/lp-paircausal-v2-20270102（建议；上传前校验 sha256 与 rows）",
        "category_counts": meta["stats"]["category_counts"],
        "family_counts": meta["stats"]["family_counts"],
        "leakage_audit": meta["leakage"],
        "relation_to_old_pairs_4500": {
            "old_sha256": "ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2",
            "relation": "独立新增合成数据；不替换、不修改旧 4,500 条，不自动成为训练变量",
        },
        "not_auto_training_variable": True,
        "training_started": False,
    }
    if args.write_manifest:
        mp = Path(args.manifest)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "sha256": digest, "out": str(out_path),
                      "leakage_passed": meta["leakage"]["passed"],
                      "eval_pairs_checked": meta["leakage"]["eval_pairs_checked"]},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
