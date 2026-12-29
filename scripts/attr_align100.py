# -*- coding: utf-8 -*-
"""T-1543 ALIGN100 失败归因与训练证据固化（纯 CPU，零训练）。

读取 reports/t1358_align100_g2_eval_2026-12.json 与 reports/align100_data_merge_audit_2026-12.json，
输出 reports/t1358_align100_attribution_2026-12.json。

用法：
    python scripts/attr_align100.py --write     # 从已合入 eval JSON 生成归因 JSON
    python scripts/attr_align100.py --selftest  # 校验冻结归因 JSON 与 eval 重算一致
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
EVAL_PATH = REPO / "reports" / "t1358_align100_g2_eval_2026-12.json"
AUDIT_PATH = REPO / "reports" / "align100_data_merge_audit_2026-12.json"
OUT_PATH = REPO / "reports" / "t1358_align100_attribution_2026-12.json"

TASK = "T-1543"
MODEL_SHA = "b76a4949b64d299d690bed8737c76ffd29cc0702b30bbe5c7314f82a428fd7da"
DATA_SHA = "cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620"
CAT_KEYS = ("check_pass_template_constant", "runtime_parseerror", "lexer_error",
            "type_error", "name_error", "other")


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _group(r: Dict[str, Any]) -> str:
    return str(r.get("id") or "")[:5]


def classify_row(r: Dict[str, Any]) -> str:
    err = str(r.get("check_error") or "")
    if r.get("check_pass") and not r.get("semantic_ok"):
        return "check_pass_template_constant"
    if "LexerError" in err:
        return "lexer_error"
    if "TypeError" in err:
        return "type_error"
    if "NameError" in err:
        return "name_error"
    if "ParseError" in err:
        return "runtime_parseerror"
    return "other"


def _group_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    errs = collections.Counter()
    for r in rows:
        e = str(r.get("check_error") or "")
        if e:
            errs[e.split(":", 1)[0].split("\n", 1)[0].strip()] += 1
    outs = []
    for r in rows:
        if r.get("check_stdout") is not None:
            rep = repr(r["check_stdout"])[:90]
            if rep not in outs:
                outs.append(rep)
    first_err = next((str(r.get("check_error") or "").split("\n", 1)[0] for r in rows
                      if r.get("check_error")), "")
    return {
        "n": len(rows),
        "category": rows[0].get("category", ""),
        "check_pass": sum(1 for r in rows if r.get("check_pass")),
        "truncated": sum(1 for r in rows if r.get("truncated")),
        "semantic_ok": sum(1 for r in rows if r.get("semantic_ok")),
        "paragraph": sum(1 for r in rows if "段落" in str(r.get("text") or "")),
        "traverse": sum(1 for r in rows if "遍历" in str(r.get("text") or "")),
        "error_types": dict(sorted(errs.items())),
        "code_lens": sorted({int(r.get("code_len") or 0) for r in rows}),
        "stdout_variants": outs[:3],
        "sample_error": first_err,
        "attribution": classify_row(rows[0]),
    }


def build_attribution(repo: Path = REPO) -> Dict[str, Any]:
    eval_path = repo / "reports" / "t1358_align100_g2_eval_2026-12.json"
    audit_path = repo / "reports" / "align100_data_merge_audit_2026-12.json"
    doc = json.loads(eval_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert doc.get("task") == "T-1542", doc.get("task")
    assert doc["model"]["sha256"] == MODEL_SHA
    assert doc["data"]["sha256"] == DATA_SHA
    l0 = doc["L0_rows"]; l1 = doc["L1_rows"]
    assert len(l0) == 60 and len(l1) == 60

    buckets = collections.defaultdict(list)
    for r in l1:
        buckets[classify_row(r)].append(str(r["id"]))
    cat_counts = {k: len(buckets.get(k, [])) for k in CAT_KEYS}
    want = {"check_pass_template_constant": 39, "runtime_parseerror": 5, "lexer_error": 5,
            "type_error": 7, "name_error": 4, "other": 0}
    assert cat_counts == want, f"归因分类与预期不符: {cat_counts}"

    groups: Dict[str, Any] = {}
    for g in sorted({_group(r) for r in l1}):
        groups[g] = _group_stats([r for r in l1 if _group(r) == g])

    out = {
        "schema_version": 1,
        "task": TASK,
        "source_task": "T-1542",
        "source_eval": {"path": "reports/t1358_align100_g2_eval_2026-12.json", "sha256": _sha256(eval_path)},
        "model_sha256": MODEL_SHA,
        "data_sha256": DATA_SHA,
        "g2": {
            "L0_min": 51, "L1_min": 15,
            "L0_counts_toward": doc["summary"]["L0"]["counts_toward"],
            "L1_semantic_ok": doc["summary"]["L1"]["semantic_ok"],
            "L0_pass": doc["summary"]["L0"]["counts_toward"] >= 51,
            "L1_pass": doc["summary"]["L1"]["semantic_ok"] >= 15,
            "pass": bool(doc["summary"]["L0"]["counts_toward"] >= 51 and doc["summary"]["L1"]["semantic_ok"] >= 15),
        },
        "categories": {k: {"n": cat_counts[k], "ids": buckets.get(k, []),
                           "groups": sorted({i[:5] for i in buckets.get(k, [])})} for k in CAT_KEYS},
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
            "n": 60, "counts_toward": doc["summary"]["L0"]["counts_toward"],
            "truncated": doc["summary"]["L0"]["truncated"],
            "truncated_ids": [r["id"] for r in l0 if r.get("truncated")],
            "loop_ge100_ids": [r["id"] for r in l0 if int(r.get("max_run") or 0) >= 100],
            "empty_code": doc["summary"]["L0"]["empty_code"],
            "blank_ratio_mean": doc["summary"]["L0"]["blank_ratio_mean"],
        },
        "L1_detail": {
            "n": 60, "semantic_ok": doc["summary"]["L1"]["semantic_ok"],
            "check_pass": doc["summary"]["L1"]["check_pass"],
            "truncated": doc["summary"]["L1"]["truncated"],
            "check_timeout": doc["summary"]["L1"].get("check_timeout", 0),
            "counts_toward": doc["summary"]["L1"]["counts_toward"],
            "blank_ratio_mean": doc["summary"]["L1"]["blank_ratio_mean"],
        },
        "training_evidence": {
            "measured_from": "reports/t1358_align100_train.log + C500 train_log.json (2026-12-30)",
            "steps": 306, "tokens": 20054016,
            "loss_step_3664": 2.56589, "loss_step_3969": 0.11985,
            "loss_mean": 0.37065, "loss_min": 0.11985, "loss_max": 2.56589,
            "loss_last50_mean": 0.15132,
            "sample_counts": {"sft": 363, "light_only": 35325, "decision": 241},
            "sample_tokens": 5394328, "train_blocks": 5267,
            "block_draws": 306 * 64, "approx_epochs": round(306 * 64 / 5267, 2),
            "unique_short_pool": 7920, "max_reuse": 5, "min_reuse": 4,
        },
        "audit_cross_check": {
            "audit_output_sha256": audit["output"]["sha256"],
            "audit_rows": audit["output"]["rows"],
            "audit_long_rows": audit["output"]["long_rows"],
        },
    }
    assert out["attribution_total"] == 60
    assert out["keyword_counts"] == {"L0_paragraph": 2, "L0_traverse": 0,
                                     "L1_paragraph": 10, "L1_traverse": 18}
    assert out["L0_detail"]["counts_toward"] == 60 and out["L0_detail"]["truncated"] == 0
    assert out["L1_detail"]["semantic_ok"] == 0 and out["L1_detail"]["check_pass"] == 39
    assert out["training_evidence"]["approx_epochs"] == 3.72
    return out


def selftest(repo: Path = REPO) -> Dict[str, Any]:
    out_path = repo / "reports" / "t1358_align100_attribution_2026-12.json"
    assert out_path.is_file(), f"缺少 {out_path}"
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    fresh = build_attribution(repo)
    assert doc == fresh, "归因 JSON 与 eval JSON 重算不一致（可能过期/被篡改）"
    assert doc["task"] == TASK and doc["source_task"] == "T-1542"
    assert doc["attribution_total"] == 60
    assert doc["attribution_totals"] == {
        "check_pass_template_constant": 39, "runtime_parseerror": 5,
        "lexer_error": 5, "type_error": 7, "name_error": 4, "other": 0}
    assert len(doc["L1_groups"]) == 12 and all(v["n"] == 5 for v in doc["L1_groups"].values())
    assert doc["g2"] == {"L0_min": 51, "L1_min": 15, "L0_counts_toward": 60, "L1_semantic_ok": 0,
                         "L0_pass": True, "L1_pass": False, "pass": False}
    print("SELFTEST OK T-1543 ALIGN100 attribution: "
          f"total=60 template_constant=39 ParseError=5 LexerError=5 TypeError=7 NameError=4 other=0; "
          f"L0=60/60 L1_semantic=0/60; epochs=3.72")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1543 ALIGN100 归因")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.write:
        doc = build_attribution(REPO)
        OUT_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("wrote", OUT_PATH, OUT_PATH.stat().st_size)
    selftest(REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())