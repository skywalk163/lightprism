# -*- coding: utf-8 -*-
"""T-1540 SYN25-C 60/60 归因与失败证据固化（纯 CPU，零训练）。

读取 reports/t1358_syn25c_g2_eval_2026-12.json，输出互斥 60/60 归因 JSON：
reports/t1358_syn25c_attribution_2026-12.json。

用法：
    python scripts/attr_syn25c.py --write     # 从已合入 eval JSON 生成归因 JSON
    python scripts/attr_syn25c.py --selftest  # 校验冻结归因 JSON 与 eval 重算一致
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
EVAL_PATH = REPO / "reports" / "t1358_syn25c_g2_eval_2026-12.json"
AUDIT_PATH = REPO / "reports" / "syn25c_data_merge_audit_2026-12.json"
OUT_PATH = REPO / "reports" / "t1358_syn25c_attribution_2026-12.json"

TASK = "T-1540"
MODEL_SHA = "8347fc97604b799ad95885ff90507896bd06f16852a6ff6a1d3a7520e7197052"
DATA_SHA = "ecded0339bb1f5365939a65522bcf6df1e42378d33eed08757bac10018af88ad"

# C500 实测的 T-1490 训练数据 prompt-code 对齐证据（2026-12-30，见归因报告 §3）：
# 用 train_demo.render_translation_sequence(prompt_style="task") 逐行渲染后统计字符量；
# 长池 instruction 的「（示例 N）」不算操作数，只比较其余数字与 light 代码数字的交集。
ALIGN_CHARS = 1646985
DECOUPLED_CHARS = 27041129
DECOUPLED_NUMERIC_OVERLAP_ROWS = 47
DECOUPLED_ROWS = 26494


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _group(r: Dict[str, Any]) -> str:
    return str(r.get("id") or "")[:5]


def classify_row(r: Dict[str, Any]) -> str:
    """互斥分类，返回四类之一。"""
    err = str(r.get("check_error") or "")
    if r.get("truncated") and "ParseError" in err:
        return "truncated_parseerror"
    if "NameError" in err and not r.get("truncated"):
        return "runtime_nameerror"
    if r.get("check_pass") and not r.get("semantic_ok"):
        if _group(r) == "L1-02" or int(r.get("code_len") or 999) <= 60:
            return "check_pass_constant_output"
        return "check_pass_template_reuse"
    return "other"


def _group_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    errs = collections.Counter()
    for r in rows:
        e = str(r.get("check_error") or "")
        if e:
            errs[e.split(":", 1)[0].split("\n", 1)[0].strip()] += 1
    outs = []
    for r in rows:
        if r.get("check_stdout") is not None and repr(r["check_stdout"]) not in outs:
            outs.append(repr(r["check_stdout"]))
    first_err = next((str(r.get("check_error") or "").split("\n", 1)[0] for r in rows
                      if r.get("check_error")), "")
    return {
        "n": n,
        "category": rows[0].get("category", ""),
        "check_pass": sum(1 for r in rows if r.get("check_pass")),
        "truncated": sum(1 for r in rows if r.get("truncated")),
        "semantic_ok": sum(1 for r in rows if r.get("semantic_ok")),
        "paragraph": sum(1 for r in rows if "段落" in str(r.get("text") or "")),
        "traverse": sum(1 for r in rows if "遍历" in str(r.get("text") or "")),
        "error_types": dict(sorted(errs.items())),
        "code_lens": sorted({int(r.get("code_len") or 0) for r in rows}),
        "stdout_variants": outs,
        "sample_error": first_err,
    }


def build_attribution(repo: Path = REPO) -> Dict[str, Any]:
    eval_path = repo / "reports" / "t1358_syn25c_g2_eval_2026-12.json"
    audit_path = repo / "reports" / "syn25c_data_merge_audit_2026-12.json"
    doc = json.loads(eval_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert doc.get("task") == "T-1490", doc.get("task")
    assert doc["model"]["sha256"] == MODEL_SHA
    assert doc["data"]["sha256"] == DATA_SHA
    l0 = doc["L0_rows"]; l1 = doc["L1_rows"]
    assert len(l0) == 60 and len(l1) == 60

    buckets = collections.defaultdict(list)
    for r in l1:
        buckets[classify_row(r)].append(str(r["id"]))
    cat_counts = {k: len(buckets.get(k, [])) for k in
                  ("runtime_nameerror", "truncated_parseerror", "check_pass_template_reuse",
                   "check_pass_constant_output", "other")}
    want = {
        "runtime_nameerror": 25,
        "truncated_parseerror": 5,
        "check_pass_template_reuse": 21,
        "check_pass_constant_output": 9,
        "other": 0,
    }
    assert cat_counts == want, f"归因分类与预期不符: {cat_counts}"

    groups: Dict[str, Any] = {}
    for g in sorted({_group(r) for r in l1}):
        rs = [r for r in l1 if _group(r) == g]
        st = _group_stats(rs)
        st["attribution"] = classify_row(rs[0])
        groups[g] = st

    s0 = sum(1 for r in l0 if r.get("counts_toward"))
    s1 = sum(1 for r in l1 if r.get("semantic_ok"))
    out = {
        "schema_version": 1,
        "task": TASK,
        "source_task": "T-1490",
        "source_eval": {
            "path": "reports/t1358_syn25c_g2_eval_2026-12.json",
            "sha256": _sha256(eval_path),
        },
        "model_sha256": MODEL_SHA,
        "data_sha256": DATA_SHA,
        "g2": {
            "L0_min": 51, "L1_min": 15,
            "L0_counts_toward": s0, "L1_semantic_ok": s1,
            "L0_pass": s0 >= 51, "L1_pass": s1 >= 15,
            "pass": bool(s0 >= 51 and s1 >= 15),
        },
        "categories": {
            "runtime_nameerror": {"n": cat_counts["runtime_nameerror"], "ids": buckets["runtime_nameerror"],
                                  "groups": sorted({i[:5] for i in buckets["runtime_nameerror"]})},
            "truncated_parseerror": {"n": cat_counts["truncated_parseerror"], "ids": buckets["truncated_parseerror"],
                                     "groups": sorted({i[:5] for i in buckets["truncated_parseerror"]})},
            "check_pass_template_reuse": {"n": cat_counts["check_pass_template_reuse"],
                                          "ids": buckets["check_pass_template_reuse"],
                                          "groups": sorted({i[:5] for i in buckets["check_pass_template_reuse"]})},
            "check_pass_constant_output": {"n": cat_counts["check_pass_constant_output"],
                                           "ids": buckets["check_pass_constant_output"],
                                           "groups": sorted({i[:5] for i in buckets["check_pass_constant_output"]})},
            "other": {"n": cat_counts["other"], "ids": buckets["other"]},
        },
        "attribution_totals": cat_counts,
        "attribution_total": sum(cat_counts.values()),
        "L1_groups": groups,
        "keyword_counts": {
            "L0_paragraph": sum(1 for r in l0 if "段落" in str(r.get("text") or "")),
            "L0_traverse": sum(1 for r in l0 if "遍历" in str(r.get("text") or "")),
            "L1_paragraph": sum(1 for r in l1 if "段落" in str(r.get("text") or "")),
            "L1_traverse": sum(1 for r in l1 if "遍历" in str(r.get("text") or "")),
        },
        "L0_detail": {
            "n": 60,
            "counts_toward": s0,
            "truncated": sum(1 for r in l0 if r.get("truncated")),
            "truncated_ids": [r["id"] for r in l0 if r.get("truncated")],
            "loop_ge100_ids": [r["id"] for r in l0 if int(r.get("max_run") or 0) >= 100],
            "empty_code": sum(1 for r in l0 if r.get("empty_code")),
            "blank_ratio_mean": doc["summary"]["L0"]["blank_ratio_mean"],
        },
        "L1_detail": {
            "n": 60,
            "semantic_ok": s1,
            "check_pass": doc["summary"]["L1"]["check_pass"],
            "truncated": doc["summary"]["L1"]["truncated"],
            "check_timeout": doc["summary"]["L1"].get("check_timeout", 0),
            "counts_toward": doc["summary"]["L1"]["counts_toward"],
            "blank_ratio_mean": doc["summary"]["L1"]["blank_ratio_mean"],
        },
        "data_alignment_evidence": {
            "measured_on": "C500 2026-12-30",
            "rows_total": 35325,
            "aligned_short_rows": 8831,
            "decoupled_long_rows": DECOUPLED_ROWS,
            "aligned_row_share": round(8831 / 35325, 6),
            "aligned_chars": ALIGN_CHARS,
            "decoupled_chars": DECOUPLED_CHARS,
            "aligned_char_share": round(ALIGN_CHARS / (ALIGN_CHARS + DECOUPLED_CHARS), 4),
            "decoupled_numeric_overlap_rows": DECOUPLED_NUMERIC_OVERLAP_ROWS,
            "decoupled_numeric_overlap_rate": round(DECOUPLED_NUMERIC_OVERLAP_ROWS / DECOUPLED_ROWS, 6),
            "method": ("T-1490 translation_tasks.jsonl 逐行 render_translation_sequence(prompt_style='task') 后统计字符量；"
                       "长池 instruction 去掉『（示例 N）』后数字与 light 代码数字交集；合成短解 8,831 行为 prompt-代码操作数对齐样本"),
        },
        "audit_cross_check": {
            "audit_output_sha256": audit["output"]["sha256"],
            "audit_short_rows": audit["output"]["short_rows"],
            "audit_long_rows": audit["output"]["long_rows"],
            "assert_aligned_chars_plus_decoupled": ALIGN_CHARS + DECOUPLED_CHARS,
        },
    }
    assert sum(cat_counts.values()) == 60
    assert out["keyword_counts"] == {"L0_paragraph": 6, "L0_traverse": 10,
                                     "L1_paragraph": 25, "L1_traverse": 21}
    assert out["L0_detail"]["truncated"] == 13 and len(out["L0_detail"]["loop_ge100_ids"]) == 3
    assert out["data_alignment_evidence"]["aligned_row_share"] == round(audit["output"]["short_rows"] / audit["output"]["rows"], 6)
    return out


def selftest(repo: Path = REPO) -> Dict[str, Any]:
    out_path = repo / "reports" / "t1358_syn25c_attribution_2026-12.json"
    assert out_path.is_file(), f"缺少 {out_path}"
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    fresh = build_attribution(repo)
    assert doc == fresh, "归因 JSON 与 eval JSON 重算不一致（可能过期/被篡改）"
    assert doc["task"] == TASK and doc["source_task"] == "T-1490"
    assert doc["attribution_total"] == 60
    assert doc["attribution_totals"] == {
        "runtime_nameerror": 25, "truncated_parseerror": 5,
        "check_pass_template_reuse": 21, "check_pass_constant_output": 9, "other": 0}
    assert len(doc["L1_groups"]) == 12 and all(v["n"] == 5 for v in doc["L1_groups"].values())
    assert doc["g2"] == {"L0_min": 51, "L1_min": 15, "L0_counts_toward": 47, "L1_semantic_ok": 0,
                         "L0_pass": False, "L1_pass": False, "pass": False}
    print("SELFTEST OK T-1540 SYN25-C attribution: "
          f"total=60 NameError=25 ParseError=5 template=21 constant=9 other=0; "
          f"L1_paragraph=25 L1_traverse=21; aligned_char_share={doc['data_alignment_evidence']['aligned_char_share']}")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1540 SYN25-C 归因")
    ap.add_argument("--write", action="store_true", help="从 eval JSON 重算并写归因 JSON")
    ap.add_argument("--selftest", action="store_true", help="校验冻结归因 JSON")
    args = ap.parse_args(argv)
    if args.write:
        doc = build_attribution(REPO)
        OUT_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("wrote", OUT_PATH, OUT_PATH.stat().st_size)
    selftest(REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())