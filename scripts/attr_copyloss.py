# -*- coding: utf-8 -*-
"""T-1701 COPYLOSS 失败归因与 T-1600/T-1603 对齐（纯 CPU，零训练）。"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
EVAL_PATH = REPO / "reports" / "t1358_copyloss_g2_eval_2026-12.json"
AUDIT_PATH = REPO / "reports" / "t1358_l1_spec_audit_2026-12.json"
CDATA_AUDIT_PATH = REPO / "reports" / "cdata_family_repair_audit_2026-12.json"
REPORT_PATH = REPO / "reports" / "COPYLOSS失败归因_2026-12.md"
OUT_PATH = REPO / "reports" / "t1358_copyloss_attribution_2026-12.json"
TASK = "T-1701"
DATA_SHA = "b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef"
CAT_KEYS = ("semantic_ok", "check_pass_template_constant", "name_error",
            "type_error", "parse_error", "checker_timeout", "other")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _group(r: Dict[str, Any]) -> str:
    return str(r.get("id") or "")[:5]


def classify_row(r: Dict[str, Any]) -> str:
    if r.get("semantic_ok"):
        return "semantic_ok"
    err = str(r.get("check_error") or "")
    if "Timeout" in err:
        return "checker_timeout"
    if "NameError" in err:
        return "name_error"
    if "TypeError" in err:
        return "type_error"
    if "ParseError" in err:
        return "parse_error"
    if r.get("check_pass"):
        return "check_pass_template_constant"
    return "other"


def _prompt_numbers(prompt: str) -> List[str]:
    return re.findall(r"\d+", str(prompt or ""))


def _group_stats(rows: List[Dict[str, Any]], audit_group: Dict[str, Any]) -> Dict[str, Any]:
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
    copy_rows = []
    copy_examples = []
    for r in rows:
        nums = _prompt_numbers(r.get("prompt", ""))
        code = str(r.get("code") or "")
        hit = [n for n in nums if n and n in code]
        if hit:
            copy_rows.append(str(r.get("id")))
            if len(copy_examples) < 3:
                copy_examples.append({"id": r.get("id"), "prompt_numbers": nums,
                                      "code_numbers_hit": sorted(set(hit), key=hit.index)})
    tf = audit_group.get("train_family") or {}
    return {
        "n": len(rows), "category": rows[0].get("category", ""),
        "spec_status": audit_group.get("spec_status", ""),
        "train_family": tf.get("family"),
        "train_alignment": tf.get("alignment"),
        "semantic_ok": sum(1 for r in rows if r.get("semantic_ok")),
        "check_pass": sum(1 for r in rows if r.get("check_pass")),
        "truncated": sum(1 for r in rows if r.get("truncated")),
        "paragraph": sum(1 for r in rows if "段落" in str(r.get("text") or "")),
        "traverse": sum(1 for r in rows if "遍历" in str(r.get("text") or "")),
        "error_types": dict(sorted(errs.items())),
        "code_lens": sorted({int(r.get("code_len") or 0) for r in rows}),
        "stdout_variants": outs[:3], "sample_error": first_err,
        "prompt_number_hit_rows": copy_rows,
        "prompt_number_hit_examples": copy_examples,
    }


def _train_log_evidence(repo: Path) -> Dict[str, Any]:
    p = repo / "reports" / "t1358_copyloss_train.log"
    out: Dict[str, Any] = {"exists": p.is_file()}
    if not p.is_file():
        return out
    text = p.read_text(encoding="utf-8", errors="ignore")
    out["bytes"] = p.stat().st_size
    out["has_literal_flag"] = "--literal-loss-weight" in text and "1.0" in text
    out["has_no_loss_mask"] = "--no-loss-mask" in text
    steps = [int(x) for x in re.findall(r'"step"\s*:\s*(\d+)', text)]
    if steps:
        out["last_step"] = max(steps)
    losses = re.findall(r'"loss"\s*:\s*([0-9.]+)', text)
    if losses:
        out["last_loss"] = float(losses[-1])
        out["min_loss"] = min(float(x) for x in losses)
        out["max_loss"] = max(float(x) for x in losses)
    return out


def build_attribution(repo: Path = REPO) -> Dict[str, Any]:
    eval_path = repo / "reports" / "t1358_copyloss_g2_eval_2026-12.json"
    audit_path = repo / "reports" / "t1358_l1_spec_audit_2026-12.json"
    cdata_audit_path = repo / "reports" / "cdata_family_repair_audit_2026-12.json"
    doc = json.loads(eval_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    cdata_audit = json.loads(cdata_audit_path.read_text(encoding="utf-8"))
    assert doc.get("task") == TASK, f"eval task 应为 {TASK}"
    assert doc.get("data", {}).get("sha256") == DATA_SHA
    l0 = doc["L0_rows"]
    l1 = doc["L1_rows"]
    assert len(l0) == 60 and len(l1) == 60
    audit_groups = {g["group"]: g for g in audit["groups"]}

    buckets = collections.defaultdict(list)
    for r in l1:
        buckets[classify_row(r)].append(str(r["id"]))
    cat_counts = {k: len(buckets.get(k, [])) for k in CAT_KEYS}

    groups = {}
    for g in sorted({_group(r) for r in l1}):
        groups[g] = _group_stats([r for r in l1 if _group(r) == g], audit_groups.get(g, {}))

    target_groups = ["L1-01", "L1-05", "L1-09", "L1-10", "L1-11"]
    target_summary = {g: {"semantic_ok": groups[g]["semantic_ok"],
                          "check_pass": groups[g]["check_pass"],
                          "spec_status": groups[g]["spec_status"],
                          "train_alignment": groups[g]["train_alignment"],
                          "prompt_number_hit_rows": groups[g]["prompt_number_hit_rows"]}
                      for g in target_groups if g in groups}

    s0 = doc["summary"]["L0"]
    s1 = doc["summary"]["L1"]
    g2 = {
        "L0_min": 51, "L1_min": 15,
        "L0_counts_toward": s0["counts_toward"],
        "L1_semantic_ok": s1["semantic_ok"],
        "L0_pass": s0["counts_toward"] >= 51,
        "L1_pass": s1["semantic_ok"] >= 15,
        "pass": bool(s0["counts_toward"] >= 51 and s1["semantic_ok"] >= 15),
    }
    out = {
        "schema_version": 1, "task": TASK, "source_eval": {
            "path": "reports/t1358_copyloss_g2_eval_2026-12.json",
            "sha256": _sha(eval_path)},
        "model_sha256": doc["model"]["sha256"], "data_sha256": DATA_SHA,
        "g2": g2,
        "categories": {k: {"n": cat_counts[k], "ids": buckets.get(k, []),
                           "groups": sorted({i[:5] for i in buckets.get(k, [])})} for k in CAT_KEYS},
        "attribution_totals": cat_counts,
        "attribution_total": sum(cat_counts.values()),
        "L1_groups": groups,
        "target_groups": target_summary,
        "audit_cross_check": {
            "audit_path": "reports/t1358_l1_spec_audit_2026-12.json",
            "strict_prompt_upper_bound_tasks": audit["strict_prompt_upper_bound_tasks"],
            "family_matched_groups": audit["family_matched_groups"],
            "fully_specified_groups": audit["fully_specified_groups"],
            "underspecified_output_or_label_groups": audit["underspecified_output_or_label_groups"],
            "missing_operand_groups": audit["missing_operand_groups"],
        },
        "cdata_cross_check": {
            "path": "reports/cdata_family_repair_audit_2026-12.json",
            "verdict": cdata_audit.get("verdict"),
            "sha256": cdata_audit.get("output", {}).get("sha256"),
            "changed_rows": cdata_audit.get("output", {}).get("changed_rows"),
            "repaired_families": {
                k: {"family": v.get("family"), "eval_group": v.get("eval_group"),
                    "verify_pass": v.get("verify_pass")}
                for k, v in (cdata_audit.get("repaired_families") or {}).items()},
        },
        "L0_detail": {
            "n": 60, "counts_toward": s0["counts_toward"],
            "truncated": s0["truncated"],
            "truncated_ids": [r["id"] for r in l0 if r.get("truncated")],
            "loop_ge100_ids": [r["id"] for r in l0 if int(r.get("max_run") or 0) >= 100],
            "empty_code": s0["empty_code"],
            "blank_ratio_mean": s0["blank_ratio_mean"],
        },
        "L1_detail": {
            "n": 60, "semantic_ok": s1["semantic_ok"],
            "check_pass": s1["check_pass"],
            "truncated": s1["truncated"],
            "check_timeout": s1.get("check_timeout", 0),
            "counts_toward": s1["counts_toward"],
            "blank_ratio_mean": s1["blank_ratio_mean"],
        },
        "training_log_evidence": _train_log_evidence(repo),
    }
    assert out["attribution_total"] == 60
    assert len(out["L1_groups"]) == 12 and all(v["n"] == 5 for v in out["L1_groups"].values())
    return out


def write_report(doc: Dict[str, Any], repo: Path = REPO) -> None:
    s0 = doc["L0_detail"]; s1 = doc["L1_detail"]; g2 = doc["g2"]
    lines = []
    lines.append("# COPYLOSS 失败归因（T-1701，零训练）\n")
    lines.append("## 结论\n")
    lines.append(f"- 模型 sha256：`{doc['model_sha256']}`；数据 sha256：`{doc['data_sha256']}`。")
    lines.append(f"- G2：L0 `counts_toward` = **{s0['counts_toward']}/60**（truncated {s0['truncated']}），"
                 f"L1 `semantic_ok` = **{s1['semantic_ok']}/60**（check_pass {s1['check_pass']}，"
                 f"timeout {s1['check_timeout']}，truncated {s1['truncated']}）；G2 **{'PASS' if g2['pass'] else 'FAIL'}**。")
    lines.append("- 逐题归因分类：" + "、".join(f"`{k}`={v}" for k, v in doc["attribution_totals"].items()) + "。")
    tgt = doc["target_groups"]
    lines.append("- 目标组：" + "；".join(
        f"{g} semantic={v['semantic_ok']}/5 check_pass={v['check_pass']}/5 "
        f"spec={v['spec_status']} align={v['train_alignment']} 数字命中行={len(v['prompt_number_hit_rows'])}"
        for g, v in tgt.items()) + "。")
    lines.append("- 若未过 G2：按 T-1700 预注册失败处置，不临时追加第二变量；先完整归因再决定下一单变量。\n")
    lines.append("## L1 逐组归因\n")
    lines.append("| 组 | spec_status | train_alignment | semantic_ok | check_pass | 主要错误 | 数字命中行数 |")
    lines.append("|---|---|---|---:|---:|---|---:|")
    for g, v in doc["L1_groups"].items():
        errs = ", ".join(f"{k}:{n}" for k, n in v["error_types"].items()) or "—"
        lines.append(f"| {g} | `{v['spec_status']}` | `{v['train_alignment']}` | {v['semantic_ok']}/5 | "
                     f"{v['check_pass']}/5 | {errs} | {len(v['prompt_number_hit_rows'])} |")
    lines.append("\n## L0 摘要\n")
    lines.append(f"- counts_toward {s0['counts_toward']}/60，truncated {s0['truncated']} "
                 f"({', '.join(s0['truncated_ids']) or '无'})，loop_ge100 {len(s0['loop_ge100_ids'])}，"
                 f"empty_code {s0['empty_code']}，blank_ratio_mean {s0['blank_ratio_mean']}。")
    lines.append("\n## 训练日志证据\n")
    ev = doc["training_log_evidence"]
    lines.append(f"- 日志存在={ev.get('exists')}，含 `--literal-loss-weight`/1.0={ev.get('has_literal_flag')}，"
                 f"含 `--no-loss-mask`={ev.get('has_no_loss_mask')}，末步={ev.get('last_step')}，"
                 f"末 loss={ev.get('last_loss')}。\n")
    lines.append("## 与 T-1600/T-1603 审计对齐\n")
    ax = doc["audit_cross_check"]
    cx = doc["cdata_cross_check"]
    lines.append(f"- T-1600：严格题面可推导上限 {ax['strict_prompt_upper_bound_tasks']}/60；"
                 f"fully_specified={', '.join(ax['fully_specified_groups'])}；"
                 f"underspecified={', '.join(ax['underspecified_output_or_label_groups'])}；"
                 f"missing_operand={', '.join(ax['missing_operand_groups'])}。")
    lines.append(f"- T-1603：verdict={cx.get('verdict')}，C 数据 sha={cx.get('sha256')}，"
                 f"changed_rows={cx.get('changed_rows')}，修复族={cx.get('repaired_families')}。")
    lines.append("- 不改题面/expect/checker/守卫/G2 阈值；不把 L1 题面注入训练；不解锁 T-0580。")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def selftest(repo: Path = REPO) -> Dict[str, Any]:
    out_path = repo / "reports" / "t1358_copyloss_attribution_2026-12.json"
    assert out_path.is_file(), f"缺少 {out_path}"
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    fresh = build_attribution(repo)
    assert doc == fresh, "归因 JSON 与 eval JSON 重算不一致（可能过期/被篡改）"
    assert doc["task"] == TASK and doc["attribution_total"] == 60
    assert doc["g2"]["L0_min"] == 51 and doc["g2"]["L1_min"] == 15
    assert doc["g2"]["L0_pass"] == (doc["L0_detail"]["counts_toward"] >= 51)
    assert doc["g2"]["L1_pass"] == (doc["L1_detail"]["semantic_ok"] >= 15)
    assert doc["g2"]["pass"] == (doc["g2"]["L0_pass"] and doc["g2"]["L1_pass"])
    assert len(doc["L1_groups"]) == 12 and all(v["n"] == 5 for v in doc["L1_groups"].values())
    assert doc["target_groups"]
    assert doc["cdata_cross_check"]["verdict"] == "pass"
    assert doc["cdata_cross_check"]["sha256"] == DATA_SHA
    print("SELFTEST OK T-1701 COPYLOSS attribution: "
          f"total=60 semantic={doc['attribution_totals']['semantic_ok']} "
          f"check_pass={doc['L1_detail']['check_pass']} L0={doc['L0_detail']['counts_toward']}/60 "
          f"L1_semantic={doc['L1_detail']['semantic_ok']}/60 g2={doc['g2']['pass']}")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1701 COPYLOSS 归因")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.write:
        doc = build_attribution(REPO)
        OUT_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        write_report(doc, REPO)
        print("wrote", OUT_PATH, OUT_PATH.stat().st_size)
    selftest(REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())