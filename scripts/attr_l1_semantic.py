# -*- coding: utf-8 -*-
"""T-1485: L1 语义 0/60 逐题归因（零训练）。

输入是 C500 上用冻结 SYN 模型重跑 L1 60 题得到的逐题 JSON（含 code/stdout/expect），
以及 T-1358 全量 G2 实测 JSON（用于对账 check_pass=44 / semantic_ok=0）。

用法：
    python scripts/attr_l1_semantic.py --selftest
    python scripts/attr_l1_semantic.py --input raw.json --out reports/t1358_l1_attribution_2026-12.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ATTR = REPO / "reports" / "t1358_l1_attribution_2026-12.json"
DEFAULT_G2 = REPO / "reports" / "t1358_g2_eval_full_2026-12.json"

CLASS_ZH = {
    "prompt_missing_operands_check_pass": "题面缺操作数·代码可跑但答案不可由题面推出",
    "prompt_missing_operands_error": "题面缺操作数·编译/运行错误",
    "answerable_constant_template": "题面有操作数·可跑但常量/模板化、忽略输入",
    "answerable_undefined_identifier": "题面有操作数·未定义标识符 NameError",
    "answerable_truncated_parse_error": "题面有操作数·触顶截断 ParseError",
    "answerable_type_error": "题面有操作数·类型错误 TypeError",
    "answerable_other_error": "题面有操作数·其他错误",
    "empty_code": "空代码",
}
CLASS_ORDER = list(CLASS_ZH.keys())


def has_prompt_operands(prompt: str) -> bool:
    """题面是否带具体数字操作数（L1-02/06/12 三类题面没有任何数字）。"""
    return bool(re.search(r"[0-9]", str(prompt or "")))


def first_line(text: Any, limit: int = 160) -> str:
    lines = str(text or "").splitlines()
    return (lines[0] if lines else "")[:limit]


def error_kind(check_error: str) -> str:
    err = str(check_error or "").strip()
    if not err:
        return ""
    head = err.splitlines()[0].split(":", 1)[0].strip()
    return {
        "NameError": "name_error",
        "TypeError": "type_error",
        "ParseError": "parse_error",
    }.get(head, "other_error")


def classify_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """给任意一行做互斥主归类，并返回判定证据字段。"""
    prompt = str(row.get("prompt") or "")
    code = str(row.get("code") or "")
    check_pass = bool(row.get("check_pass"))
    semantic_ok = bool(row.get("semantic_ok"))
    truncated = bool(row.get("truncated"))
    stdout = row.get("check_stdout")
    empty_code = bool(row.get("empty_code")) or not code.strip()
    operands = has_prompt_operands(prompt)
    ekind = error_kind(str(row.get("check_error") or ""))

    if empty_code:
        primary = "empty_code"
    elif not operands:
        primary = (
            "prompt_missing_operands_check_pass"
            if check_pass
            else "prompt_missing_operands_error"
        )
    elif semantic_ok:
        # 理论上 T-1485 不存在；保留分支避免把通过题误归因。
        primary = "semantic_ok"
    elif check_pass:
        primary = "answerable_constant_template"
    elif truncated or ekind == "parse_error":
        primary = "answerable_truncated_parse_error"
    elif ekind == "name_error":
        primary = "answerable_undefined_identifier"
    elif ekind == "type_error":
        primary = "answerable_type_error"
    else:
        primary = "answerable_other_error"

    return {
        "prompt_has_operands": operands,
        "error_kind": ekind,
        "stdout_empty": stdout == "",
        "stdout_none": stdout is None,
        "primary_class": primary,
        "primary_class_zh": CLASS_ZH.get(primary, primary),
        "evidence": {
            "check_pass": check_pass,
            "semantic_ok": semantic_ok,
            "truncated": truncated,
            "check_error_head": first_line(row.get("check_error")),
            "code_head": code.replace("\n", " / ")[:160],
            "stdout_head": str(stdout)[:120],
            "expect_head": str(row.get("expect") or "")[:120],
        },
    }


def build_attribution(raw_doc: Dict[str, Any], g2_doc: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rows = list(raw_doc.get("rows") or [])
    out_rows: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {k: 0 for k in CLASS_ZH}
    per_family: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        item = dict(r)
        attr = classify_row(item)
        item["attribution"] = attr
        out_rows.append(item)
        cls = attr["primary_class"]
        class_counts[cls] = class_counts.get(cls, 0) + 1
        fam = str(item.get("id") or "")[:5]
        f = per_family.setdefault(fam, {
            "n": 0, "check_pass": 0, "semantic_ok": 0, "truncated": 0,
            "classes": {}, "distinct_code": set(),
        })
        f["n"] += 1
        f["check_pass"] += int(bool(item.get("check_pass")))
        f["semantic_ok"] += int(bool(item.get("semantic_ok")))
        f["truncated"] += int(bool(item.get("truncated")))
        f["classes"][cls] = f["classes"].get(cls, 0) + 1
        f["distinct_code"].add(str(item.get("code") or ""))

    for f in per_family.values():
        f["distinct_code"] = len(f["distinct_code"])

    n = len(out_rows)
    summary = {
        "n": n,
        "check_pass": sum(1 for r in out_rows if r.get("check_pass")),
        "semantic_ok": sum(1 for r in out_rows if r.get("semantic_ok")),
        "semantic_rate": round(sum(1 for r in out_rows if r.get("semantic_ok")) / n, 4) if n else 0.0,
        "counts_toward": sum(1 for r in out_rows if r.get("counts_toward")),
        "natural_close": sum(1 for r in out_rows if r.get("natural_close")),
        "truncated": sum(1 for r in out_rows if r.get("truncated")),
        "empty_code": sum(1 for r in out_rows if r.get("empty_code")),
        "stdout_empty": sum(1 for r in out_rows if r["attribution"]["stdout_empty"]),
        "stdout_none_on_error": sum(1 for r in out_rows if r["attribution"]["stdout_none"]),
        "distinct_code": len({str(r.get("code") or "") for r in out_rows}),
        "distinct_stdout_check_pass": len({str(r.get("check_stdout") or "") for r in out_rows if r.get("check_pass")}),
        "compile_or_runtime_error": sum(1 for r in out_rows if not r.get("check_pass")),
        "prompt_missing_operands": sum(1 for r in out_rows if not r["attribution"]["prompt_has_operands"]),
        "prompt_has_operands": sum(1 for r in out_rows if r["attribution"]["prompt_has_operands"]),
        "class_counts": class_counts,
        "per_family": per_family,
        "all_classified": sum(class_counts.values()) == n and n > 0,
    }

    g2_check = None
    if g2_doc is not None:
        g2_sum = (g2_doc.get("summary") or {}).get("L1") or {}
        g2_check = {
            "reported_check_pass": summary["check_pass"],
            "reported_semantic_ok": summary["semantic_ok"],
            "g2_check_pass": g2_sum.get("check_pass"),
            "g2_semantic_ok": g2_sum.get("semantic_ok"),
            "g2_counts_toward": g2_sum.get("counts_toward"),
            "g2_truncated": g2_sum.get("truncated"),
            "match_check_pass": summary["check_pass"] == g2_sum.get("check_pass"),
            "match_semantic_ok": summary["semantic_ok"] == g2_sum.get("semantic_ok"),
            "match_counts_toward": summary["counts_toward"] == g2_sum.get("counts_toward"),
            "match_truncated": summary["truncated"] == g2_sum.get("truncated"),
        }

    return {
        "schema_version": 1,
        "task": "T-1485",
        "title": "LightPrism L1 语义 0/60 逐题归因",
        "model": raw_doc.get("model") or {
            "ckpt": raw_doc.get("ckpt"),
            "sha256": raw_doc.get("model_sha256"),
        },
        "eval_config": {
            "budget": raw_doc.get("budget", 480),
            "guard_n": raw_doc.get("guard_n", 0),
            "decoding": "greedy",
            "constrain_structure": True,
            "checker": "InProcChecker(light src) + _norm_stdout(stdout)==_norm_stdout(expect)",
        },
        "summary": summary,
        "g2_consistency": g2_check,
        "rows": out_rows,
    }


def validate_attribution(doc: Dict[str, Any], g2_doc: Optional[Dict[str, Any]] = None) -> None:
    rows = doc.get("rows") or []
    assert len(rows) == 60, f"期望 60 行，实际 {len(rows)}"
    ids = [r.get("id") for r in rows]
    assert len(set(ids)) == 60, "题目 id 有重复"
    assert all(str(i).startswith("L1-") for i in ids), "存在非 L1 行"
    counts: Dict[str, int] = {}
    for r in rows:
        a = r.get("attribution") or {}
        cls = a.get("primary_class")
        assert cls in CLASS_ZH, f"未知归类 {cls} on {r.get('id')}"
        counts[cls] = counts.get(cls, 0) + 1
    assert sum(counts.values()) == 60, "归类未覆盖全部 60 题"
    s = doc.get("summary") or {}
    assert s.get("n") == 60 and s.get("all_classified") is True
    assert s.get("semantic_ok") == 0, "T-1485 归因基线应 semantic_ok=0"
    assert s.get("check_pass") == 44, f"check_pass 应为 44，实际 {s.get('check_pass')}"
    assert s.get("truncated") == 2, f"truncated 应为 2，实际 {s.get('truncated')}"
    nonzero = {k: v for k, v in (s.get("class_counts") or {}).items() if v}
    assert nonzero == counts, "summary.class_counts 与逐题统计不一致"
    if g2_doc is not None:
        gc = doc.get("g2_consistency") or {}
        assert gc.get("match_check_pass") is True, "check_pass 与 T-1358 G2 不一致"
        assert gc.get("match_semantic_ok") is True, "semantic_ok 与 T-1358 G2 不一致"
        assert gc.get("match_counts_toward") is True
        assert gc.get("match_truncated") is True


def selftest(repo: Path = REPO) -> None:
    """纯 CPU 自检：真实归因 JSON 自洽 + 分类器合成用例。"""
    attr_path = repo / "reports" / "t1358_l1_attribution_2026-12.json"
    g2_path = repo / "reports" / "t1358_g2_eval_full_2026-12.json"
    assert attr_path.is_file(), f"缺少 {attr_path}"
    doc = json.loads(attr_path.read_text(encoding="utf-8"))
    g2 = json.loads(g2_path.read_text(encoding="utf-8")) if g2_path.is_file() else None
    validate_attribution(doc, g2)
    expected = {
        "prompt_missing_operands_check_pass": 10,
        "prompt_missing_operands_error": 5,
        "answerable_constant_template": 34,
        "answerable_undefined_identifier": 8,
        "answerable_truncated_parse_error": 2,
        "answerable_type_error": 1,
    }
    for k, v in expected.items():
        assert doc["summary"]["class_counts"].get(k) == v, f"{k} 应为 {v}，实际 {doc['summary']['class_counts'].get(k)}"
    assert doc["summary"]["class_counts"].get("semantic_ok", 0) == 0
    assert sum(expected.values()) == 60

    # 合成用例覆盖各类判定
    base = {"id": "L1-00-01", "prompt": "", "code": "打印 1", "check_pass": True,
            "semantic_ok": False, "truncated": False, "empty_code": False,
            "check_stdout": "1\n", "expect": "2\n", "check_error": ""}
    cases = [
        ({**base, "prompt": "三行数据分别求和"}, "prompt_missing_operands_check_pass"),
        ({**base, "prompt": "三行数据分别求和", "check_pass": False, "check_error": "NameError: name '计' is not defined"}, "prompt_missing_operands_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和"}, "answerable_constant_template"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False, "check_error": "NameError: name '步' is not defined"}, "answerable_undefined_identifier"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False, "truncated": True, "check_error": "ParseError: bad"}, "answerable_truncated_parse_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "check_pass": False, "check_error": "TypeError: bad"}, "answerable_type_error"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "code": "  ", "empty_code": True, "check_pass": False}, "empty_code"),
        ({**base, "prompt": "对列表 [1, 2] 求和", "semantic_ok": True, "check_stdout": "2\n", "expect": "2\n"}, "semantic_ok"),
    ]
    for row, want in cases:
        got = classify_row(row)["primary_class"]
        assert got == want, f"classify_row 期望 {want}，实际 {got}（{row}）"

    # 逐族交叉核对
    fam = doc["summary"]["per_family"]
    assert sum(f["check_pass"] for f in fam.values()) == 44
    assert all(f["semantic_ok"] == 0 for f in fam.values())
    assert fam["L1-04"]["check_pass"] == 0 and fam["L1-09"]["truncated"] == 2
    print("SELFTEST OK: 60/60 classified; check_pass=44; semantic_ok=0; "
          f"class_counts={doc['summary']['class_counts']}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-1485 L1 语义归因")
    ap.add_argument("--selftest", action="store_true", help="纯 CPU 自检（默认）")
    ap.add_argument("--input", default="", help="C500 重跑逐题原始 JSON")
    ap.add_argument("--out", default=str(DEFAULT_ATTR), help="归因 JSON 输出路径")
    ap.add_argument("--g2", default=str(DEFAULT_G2), help="T-1358 全量 G2 JSON")
    args = ap.parse_args(argv)
    if args.input:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        g2 = json.loads(Path(args.g2).read_text(encoding="utf-8")) if Path(args.g2).is_file() else None
        doc = build_attribution(raw, g2)
        validate_attribution(doc, g2)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"WROTE {out} rows={len(doc['rows'])} class_counts={doc['summary']['class_counts']}")
        return 0
    selftest(REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
