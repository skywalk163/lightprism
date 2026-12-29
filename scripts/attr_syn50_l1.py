# -*- coding: utf-8 -*-
"""T-1487: SYN50 L1 语义 0/60 逐题归因 + 与 T-1358 基线对照（零训练，纯 CPU）。

用法：
    python scripts/attr_syn50_l1.py --build
    python scripts/attr_syn50_l1.py --selftest
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
SYN50_EVAL = REPO / "reports" / "t1358_syn50_g2_eval_2026-12.json"
BASE_ATTR = REPO / "reports" / "t1358_l1_attribution_2026-12.json"
BASE_G2 = REPO / "reports" / "t1358_g2_eval_full_2026-12.json"
SHORT_SUMMARY = REPO / "reports" / "short_solutions_summary_2026-12.json"
OUT = REPO / "reports" / "t1358_syn50_l1_attribution_2026-12.json"

CLASS_ZH = {
    "prompt_missing_operands_check_pass": "题面缺操作数·可跑但答案不可由题面推出",
    "prompt_missing_operands_truncated_check_pass": "题面缺操作数·480 截断但可跑",
    "answerable_constant_template": "题面有操作数·可跑但常量/模板化、忽略输入",
    "answerable_truncated_syntax_or_type_error": "题面有操作数·480 截断并伴语法/类型错",
    "answerable_truncated_timeout": "题面有操作数·480 截断且 checker 10s 超时",
    "answerable_parse_error": "题面有操作数·未截断 ParseError",
    "answerable_type_error": "题面有操作数·未截断 TypeError",
    "answerable_other_error": "题面有操作数·其他错误",
    "empty_code": "空代码",
    "semantic_ok": "语义通过",
}
CLASS_ORDER = list(CLASS_ZH.keys())
EXPECTED_CLASS_COUNTS = {
    "prompt_missing_operands_check_pass": 10,
    "prompt_missing_operands_truncated_check_pass": 5,
    "answerable_constant_template": 30,
    "answerable_truncated_syntax_or_type_error": 5,
    "answerable_truncated_timeout": 5,
    "answerable_parse_error": 2,
    "answerable_type_error": 3,
}
KEYWORDS = ("段落", "遍历", "当 ", "如果", "打印")
LONG_POOL_EVIDENCE = {
    "source": "/home/lightprism/syn50_work/data/base_long_26494.jsonl（C500 只读统计，原 S3 长池 26,494 行子集）",
    "rows": 26494,
    "sources": {"task_program": 17212, "translation": 9117, "light_source": 165},
    "contains": {"遍历": 26235, "当 ": 26288, "如果": 26163, "打印": 26427, "段落": 4137},
}


def _first_line(text: Any, limit: int = 160) -> str:
    lines = str(text or "").splitlines()
    return (lines[0] if lines else "")[:limit]


def has_prompt_operands(prompt: str) -> bool:
    return bool(re.search(r"[0-9]", str(prompt or "")))


def classify_row(row: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(row.get("prompt") or "")
    code = str(row.get("code") or "")
    check_pass = bool(row.get("check_pass"))
    semantic_ok = bool(row.get("semantic_ok"))
    truncated = bool(row.get("truncated"))
    err = str(row.get("check_error") or "")
    empty_code = bool(row.get("empty_code")) or not code.strip()
    operands = has_prompt_operands(prompt)
    head = _first_line(err)
    is_timeout = ("Timeout" in err) or ("_Timeout" in err)
    is_parse = head.startswith("ParseError") or "ParseError" in head
    is_type = head.startswith("TypeError") or "TypeError" in head

    if empty_code:
        primary = "empty_code"
    elif semantic_ok:
        primary = "semantic_ok"
    elif not operands:
        if truncated and check_pass:
            primary = "prompt_missing_operands_truncated_check_pass"
        elif check_pass:
            primary = "prompt_missing_operands_check_pass"
        else:
            primary = "prompt_missing_operands_error"
    elif is_timeout:
        primary = "answerable_truncated_timeout"
    elif check_pass and not truncated:
        primary = "answerable_constant_template"
    elif truncated and not check_pass:
        primary = "answerable_truncated_syntax_or_type_error"
    elif is_parse:
        primary = "answerable_parse_error"
    elif is_type:
        primary = "answerable_type_error"
    else:
        primary = "answerable_other_error"

    return {
        "prompt_has_operands": operands,
        "error_kind": "timeout" if is_timeout else ("parse_error" if is_parse else ("type_error" if is_type else ("name_error" if head.startswith("NameError") else ("" if not err else "other")))),
        "stdout_empty": row.get("check_stdout") == "",
        "primary_class": primary,
        "primary_class_zh": CLASS_ZH.get(primary, primary),
        "evidence": {
            "check_pass": check_pass,
            "semantic_ok": semantic_ok,
            "truncated": truncated,
            "check_error_head": head,
            "code_head": code.replace("\n", " / ")[:180],
            "stdout_head": str(row.get("check_stdout"))[:120],
            "expect_head": str(row.get("expect") or "")[:120],
        },
    }


def _keyword_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    return {kw: sum(1 for r in rows if kw in str(r.get("code") or "")) for kw in KEYWORDS}


def _short_pool_stats(doc: Dict[str, Any]) -> Dict[str, Any]:
    samples = list(doc.get("samples") or [])
    fams = Counter(str(s.get("family") or "") for s in samples)
    return {
        "n_unique": len(samples),
        "families": dict(sorted(fams.items())),
        "contains": {kw: sum(1 for s in samples if kw in str(s.get("code") or "")) for kw in KEYWORDS},
        "avg_code_tokens": round(
            sum(float(s.get("code_tokens") or 0) for s in samples) / len(samples), 1
        ) if samples else 0.0,
    }


def build_attribution(syn50: Dict[str, Any], base_attr: Dict[str, Any], base_g2: Dict[str, Any],
                      short_doc: Dict[str, Any]) -> Dict[str, Any]:
    base_by_id = {r["id"]: r for r in (base_attr.get("rows") or [])}
    rows = list(syn50.get("L1_rows") or [])
    out_rows: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {k: 0 for k in CLASS_ZH}
    per_family: Dict[str, Dict[str, Any]] = {}
    transitions: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        item = dict(r)
        attr = classify_row(item)
        item["attribution"] = attr
        base = base_by_id.get(r["id"]) or {}
        item["baseline_t1358"] = {
            "check_pass": bool(base.get("check_pass")),
            "semantic_ok": bool(base.get("semantic_ok")),
            "truncated": bool(base.get("truncated")),
            "primary_class": (base.get("attribution") or {}).get("primary_class"),
            "check_stdout_head": str(base.get("check_stdout"))[:120],
            "code_head": str(base.get("code") or "").replace("\n", " / ")[:160],
        }
        out_rows.append(item)
        cls = attr["primary_class"]
        class_counts[cls] = class_counts.get(cls, 0) + 1
        bcls = item["baseline_t1358"]["primary_class"] or "unknown"
        transitions[bcls][cls] += 1
        fam = str(r.get("id") or "")[:5]
        f = per_family.setdefault(fam, {
            "n": 0, "check_pass": 0, "semantic_ok": 0, "truncated": 0, "check_timeout": 0,
            "classes": {}, "distinct_code": set(), "base_check_pass": 0, "base_truncated": 0,
        })
        f["n"] += 1
        f["check_pass"] += int(bool(r.get("check_pass")))
        f["semantic_ok"] += int(bool(r.get("semantic_ok")))
        f["truncated"] += int(bool(r.get("truncated")))
        f["check_timeout"] += int("Timeout" in str(r.get("check_error") or ""))
        f["base_check_pass"] += int(item["baseline_t1358"]["check_pass"])
        f["base_truncated"] += int(item["baseline_t1358"]["truncated"])
        f["classes"][cls] = f["classes"].get(cls, 0) + 1
        f["distinct_code"].add(str(r.get("code") or ""))
    for f in per_family.values():
        f["distinct_code"] = len(f["distinct_code"])

    n = len(out_rows)
    base_rows = list(base_attr.get("rows") or [])
    summary = {
        "n": n,
        "check_pass": sum(1 for r in out_rows if r.get("check_pass")),
        "semantic_ok": sum(1 for r in out_rows if r.get("semantic_ok")),
        "semantic_rate": round(sum(1 for r in out_rows if r.get("semantic_ok")) / n, 4) if n else 0.0,
        "counts_toward": sum(1 for r in out_rows if r.get("counts_toward")),
        "natural_close": sum(1 for r in out_rows if r.get("natural_close")),
        "truncated": sum(1 for r in out_rows if r.get("truncated")),
        "empty_code": sum(1 for r in out_rows if r.get("empty_code")),
        "check_timeout": sum(1 for r in out_rows if "Timeout" in str(r.get("check_error") or "")),
        "prompt_missing_operands": sum(1 for r in out_rows if not r["attribution"]["prompt_has_operands"]),
        "prompt_has_operands": sum(1 for r in out_rows if r["attribution"]["prompt_has_operands"]),
        "class_counts": class_counts,
        "per_family": per_family,
        "all_classified": sum(class_counts.values()) == n and n == 60,
        "baseline_class_counts": (base_attr.get("summary") or {}).get("class_counts"),
    }
    comparison = {
        "baseline_t1358_summary": {
            "L0": (base_g2.get("summary") or {}).get("L0"),
            "L1": (base_g2.get("summary") or {}).get("L1"),
            "g2": base_g2.get("g2"),
        },
        "syn50_summary": {
            "L0": (syn50.get("summary") or {}).get("L0"),
            "L1": (syn50.get("summary") or {}).get("L1"),
            "g2": syn50.get("g2"),
        },
        "delta_syn50_minus_base": {
            "L1_counts_toward": summary["counts_toward"] - int(((base_g2.get("summary") or {}).get("L1") or {}).get("counts_toward") or 0),
            "L1_truncated": summary["truncated"] - int(((base_g2.get("summary") or {}).get("L1") or {}).get("truncated") or 0),
            "L1_check_pass": summary["check_pass"] - int(((base_g2.get("summary") or {}).get("L1") or {}).get("check_pass") or 0),
            "L1_semantic_ok": summary["semantic_ok"] - int(((base_g2.get("summary") or {}).get("L1") or {}).get("semantic_ok") or 0),
            "L0_counts_toward": int(((syn50.get("summary") or {}).get("L0") or {}).get("counts_toward") or 0) - int(((base_g2.get("summary") or {}).get("L0") or {}).get("counts_toward") or 0),
            "L0_loop_ge100": int(((syn50.get("summary") or {}).get("L0") or {}).get("loop_ge100") or 0) - int(((base_g2.get("summary") or {}).get("L0") or {}).get("loop_ge100") or 0),
        },
        "transitions_base_to_syn50": {k: dict(v) for k, v in sorted(transitions.items())},
    }
    features = {
        "syn50_l1_code_construct_rows": _keyword_counts(out_rows),
        "baseline_l1_code_construct_rows": _keyword_counts(base_rows),
        "short_pool_evidence": _short_pool_stats(short_doc),
        "long_pool_evidence": LONG_POOL_EVIDENCE,
    }
    return {
        "schema_version": 1,
        "task": "T-1487",
        "title": "LightPrism SYN50 L1 语义 0/60 逐题归因与 T-1358 基线对照",
        "model": syn50.get("model"),
        "eval_config": syn50.get("eval_config"),
        "summary": summary,
        "comparison": comparison,
        "features": features,
        "rows": out_rows,
    }


def validate_attribution(doc: Dict[str, Any]) -> None:
    rows = doc.get("rows") or []
    assert len(rows) == 60, f"期望 60 行，实际 {len(rows)}"
    ids = [r.get("id") for r in rows]
    assert len(set(ids)) == 60 and all(str(i).startswith("L1-") for i in ids)
    counts: Dict[str, int] = {}
    for r in rows:
        cls = (r.get("attribution") or {}).get("primary_class")
        assert cls in CLASS_ZH, f"未知主类 {cls} on {r.get('id')}"
        counts[cls] = counts.get(cls, 0) + 1
        assert (r.get("attribution") or {}).get("primary_class_zh")
        assert (r.get("baseline_t1358") or {}).get("primary_class"), f"{r.get('id')} 缺基线归类"
    assert sum(counts.values()) == 60
    s = doc.get("summary") or {}
    assert s.get("n") == 60 and s.get("all_classified") is True
    assert s.get("semantic_ok") == 0 and s.get("check_pass") == 45
    assert s.get("truncated") == 15 and s.get("check_timeout") == 5
    assert s.get("prompt_missing_operands") == 15 and s.get("prompt_has_operands") == 45
    nonzero = {k: v for k, v in (s.get("class_counts") or {}).items() if v}
    assert nonzero == counts, f"class_counts 不一致: {nonzero} vs {counts}"
    for k, v in EXPECTED_CLASS_COUNTS.items():
        assert counts.get(k) == v, f"{k} 应为 {v}，实际 {counts.get(k)}"
    fam = s.get("per_family") or {}
    assert len(fam) == 12 and sum(f["n"] for f in fam.values()) == 60
    assert sum(f["check_pass"] for f in fam.values()) == 45
    assert sum(f["truncated"] for f in fam.values()) == 15
    assert sum(f["check_timeout"] for f in fam.values()) == 5
    trans = (doc.get("comparison") or {}).get("transitions_base_to_syn50") or {}
    assert sum(sum(v.values()) for v in trans.values()) == 60
    feats = doc.get("features") or {}
    assert feats["syn50_l1_code_construct_rows"]["段落"] == 0
    assert feats["syn50_l1_code_construct_rows"]["遍历"] == 0
    assert feats["short_pool_evidence"]["contains"]["段落"] == 0
    assert feats["short_pool_evidence"]["contains"]["遍历"] == 0


def selftest(repo: Path = REPO) -> None:
    out = repo / "reports" / "t1358_syn50_l1_attribution_2026-12.json"
    assert out.is_file(), f"缺少 {out}"
    doc = json.loads(out.read_text(encoding="utf-8"))
    validate_attribution(doc)
    syn = json.loads((repo / "reports" / "t1358_syn50_g2_eval_2026-12.json").read_text(encoding="utf-8"))
    assert doc["summary"]["semantic_ok"] == syn["summary"]["L1"]["semantic_ok"] == 0
    assert doc["summary"]["check_pass"] == syn["summary"]["L1"]["check_pass"] == 45
    assert doc["summary"]["truncated"] == syn["summary"]["L1"]["truncated"] == 15
    assert doc["summary"]["check_timeout"] == syn["summary"]["L1"]["check_timeout"] == 5

    base = {"id": "L1-00-01", "prompt": "", "code": "打印 1", "check_pass": True,
            "semantic_ok": False, "truncated": False, "empty_code": False,
            "check_stdout": "1\n", "expect": "2\n", "check_error": ""}
    cases = [
        ({**base, "prompt": "三行数据分别求和"}, "prompt_missing_operands_check_pass"),
        ({**base, "prompt": "三行数据分别求和", "truncated": True}, "prompt_missing_operands_truncated_check_pass"),
        ({**base, "prompt": "对列表 [1, 2] 求和"}, "answerable_constant_template"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False, "truncated": True,
          "check_error": "TypeError: bad"}, "answerable_truncated_syntax_or_type_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False, "truncated": True,
          "check_error": "_Timeout: checker exceeded 10s"}, "answerable_truncated_timeout"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False,
          "check_error": "ParseError: bad"}, "answerable_parse_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False,
          "check_error": "TypeError: bad"}, "answerable_type_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "code": "  ", "empty_code": True, "check_pass": False}, "empty_code"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "semantic_ok": True, "check_stdout": "2\n", "expect": "2\n"}, "semantic_ok"),
    ]
    for row, want in cases:
        got = classify_row(row)["primary_class"]
        assert got == want, f"classify_row 期望 {want}，实际 {got}（{row}）"
    print("SELFTEST OK T-1487: 60/60 classified; "
          f"class_counts={doc['summary']['class_counts']}; "
          f"syn50_L1_check_pass=45 semantic_ok=0 truncated=15 timeout=5")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1487 SYN50 L1 归因")
    ap.add_argument("--selftest", action="store_true", help="纯 CPU 自检（默认）")
    ap.add_argument("--build", action="store_true", help="从已落盘 JSON 生成归因 JSON")
    args = ap.parse_args(argv)
    if args.build:
        syn = json.loads(SYN50_EVAL.read_text(encoding="utf-8"))
        base_attr = json.loads(BASE_ATTR.read_text(encoding="utf-8"))
        base_g2 = json.loads(BASE_G2.read_text(encoding="utf-8"))
        short_doc = json.loads(SHORT_SUMMARY.read_text(encoding="utf-8"))
        doc = build_attribution(syn, base_attr, base_g2, short_doc)
        validate_attribution(doc)
        OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"WROTE {OUT} rows={len(doc['rows'])} class_counts={doc['summary']['class_counts']}")
        return 0
    selftest(REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())