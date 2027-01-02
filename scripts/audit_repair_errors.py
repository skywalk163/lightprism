#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1883：留出 500 修复误差解剖（MIX2 slim 逐条预测落盘 + 误差分类统计）。

* 测量协议沿用 T-1839：MIX2 slim（sha256 fcacc0cb…）+ max_new_tokens=480 / 贪心 /
  constrain_structure=True / max_same_token_run=0 / repair_prompt_text 续写；
* eval_pairs.jsonl 500 条（sha256 15f8f877…）逐条记录 generated text、pred/gold ops、
  matched ops、normalized exact-match、族、错误类别；大预测明细写外部 JSONL（container
  或 G:\\t），只把 sha/rows/路径写进 summary，不入 git；
* 统计与 T-1819 MIX2 基线（micro F1 0.0018154311649016639 / macro 0.0008）逐位对照，
  不一致时输出差异与容差说明，不伪造数字；
* C500 不可用时写 blocked 证据，不切 V100。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(REPO / "src"), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TASK_ID = "T-1883"
EXPECTED_SLIM_SHA256 = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
EXPECTED_EVAL_PAIRS_SHA256 = "15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b"
EXPECTED_N = 500
BASELINE_T1819 = {
    "n": 500,
    "micro_precision": 0.0011090573012939,
    "micro_recall": 0.005,
    "micro_f1": 0.0018154311649016639,
    "macro_f1": 0.0008,
    "source": "reports/paircausal_summary_2027-01b.json -> paired_eval.mix2_baseline_*",
    "tolerance_abs": 0.001,
    "tolerance_rule": "优先要求逐位一致（abs diff <= 1e-12）；若因 C500 greedy/算子非确定性出现偏差，"
                      "仅当 |diff| <= 0.001 记为 within_tolerance，并原样报告 exact 与 diff，不静默接受更大差异。",
}
PROTOCOL = {
    "checkpoint_kind": "MIX2_best_slim weights-only fp16",
    "max_new_tokens": 480,
    "decoding": "greedy",
    "constrain_structure": True,
    "force_structure": True,
    "mask_empty_slots": True,
    "max_blank_tokens": 2,
    "max_same_token_run": 0,
    "prompt_kind": "repair_prefix_continuation (run_diag_c500.repair_prompt_text)",
}
FAILURE_CATEGORIES = [
    "empty_code", "no_edit", "wrong_op_type", "truncated_or_structure_error",
    "over_edit", "semantic_error", "other_edit_mismatch",
]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _import_diag():
    import diag_l1_breakdown as dg  # type: ignore

    return dg


def classify_failure(*, generated_post_code: str, truncated: bool, structure_ok: bool,
                     pred_ops: Sequence[Any], gold_ops: Sequence[Any], matched_ops: int,
                     check_result: Optional[Mapping[str, Any]] = None,
                     stdout_match_post: Optional[bool] = None) -> str:
    """把一条预测归入互斥的错误类别（按优先级）。"""
    if not str(generated_post_code or "").strip():
        return "empty_code"
    if bool(truncated) or not bool(structure_ok):
        return "truncated_or_structure_error"
    if not pred_ops:
        return "no_edit"
    pred_types = {o[0] for o in pred_ops}
    gold_types = {o[0] for o in gold_ops}
    if gold_ops and matched_ops == 0 and pred_types and gold_types and not (pred_types & gold_types):
        return "wrong_op_type"
    if len(pred_ops) > max(2 * len(gold_ops), len(gold_ops) + 2):
        return "over_edit"
    if (check_result is not None and bool(check_result.get("check_pass"))
            and stdout_match_post is False):
        return "semantic_error"
    if matched_ops == len(pred_ops) == len(gold_ops) and len(gold_ops) > 0:
        return "other_edit_mismatch"  # ops 数量相同但多重集/内容不一致
    return "other_edit_mismatch"


def _norm_stdout_value(v: Any) -> str:
    from lightprism.demo.eval_ladder import _norm_stdout

    return _norm_stdout(v)


def analyze_predictions(records: Sequence[Mapping[str, Any]], preds: Sequence[Mapping[str, Any]],
                        *, checker=None, check_timeout_s: float = 10.0) -> Dict[str, Any]:
    """把 eval_pairs 记录与 run_repair_smoke 预测对齐，产出逐条明细与汇总。"""
    dg = _import_diag()
    by_id_pred = {str(p.get("sample_id")): p for p in preds}
    if len(preds) != len(records):
        raise ValueError(f"pred rows {len(preds)} != eval pairs {len(records)}")
    detail: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, rec in enumerate(records):
        sid = str(rec.get("sample_id"))
        p = by_id_pred.get(sid)
        if p is None:
            raise ValueError(f"missing prediction for {sid}")
        pre = str(rec.get("pre_code") or "")
        gold = str(rec.get("gold_post_code") or "")
        gen = str(p.get("generated_post_code") or "")
        gold_ops = dg.extract_edit_ops(pre, gold)
        pred_ops = dg.extract_edit_ops(pre, gen)
        matched = dg._matched_ops(pred_ops, gold_ops)
        pr, rc, f1 = dg._prf(matched, len(pred_ops), len(gold_ops))
        exact = dg.normalize_code_whitespace(gen) == dg.normalize_code_whitespace(gold)
        check_result = None
        stdout_match_post = None
        if checker is not None and gen.strip():
            try:
                import signal

                def _handler(signum, frame):  # noqa: ANN001
                    raise TimeoutError(f"checker timeout {check_timeout_s}s")

                old = None
                try:
                    old = signal.signal(signal.SIGALRM, _handler)
                    signal.setitimer(signal.ITIMER_REAL, float(check_timeout_s))
                except Exception:  # noqa: BLE001
                    old = None
                try:
                    check_result = checker.check(gen)
                except Exception as exc:  # noqa: BLE001
                    check_result = {"check_pass": False, "stdout": None,
                                    "error": f"{type(exc).__name__}: {exc}"[:200]}
                finally:
                    try:
                        signal.setitimer(signal.ITIMER_REAL, 0.0)
                        if old is not None:
                            signal.signal(signal.SIGALRM, old)
                    except Exception:  # noqa: BLE001
                        pass
            except Exception as exc:  # noqa: BLE001
                check_result = {"check_pass": False, "stdout": None, "error": str(exc)[:200]}
            if check_result is not None and check_result.get("stdout") is not None:
                try:
                    stdout_match_post = (
                        _norm_stdout_value(check_result.get("stdout"))
                        == _norm_stdout_value(rec.get("post_expected_stdout"))
                    )
                except Exception:  # noqa: BLE001
                    stdout_match_post = False
        category = classify_failure(
            generated_post_code=gen,
            truncated=bool(p.get("truncated")),
            structure_ok=bool(p.get("structure_ok")),
            pred_ops=pred_ops, gold_ops=gold_ops, matched_ops=matched,
            check_result=check_result, stdout_match_post=stdout_match_post,
        )
        detail.append({
            "sample_id": sid,
            "family": str(rec.get("family") or p.get("family") or "unfiled"),
            "template_family": rec.get("template_family"),
            "task": rec.get("task"),
            "bug": rec.get("bug"),
            "pre_code": pre,
            "gold_post_code": gold,
            "generated_text": str(p.get("generated_text") or ""),
            "generated_post_code": gen,
            "generated_tokens": int(p.get("generated_tokens") or 0),
            "truncated": bool(p.get("truncated")),
            "structure_ok": bool(p.get("structure_ok")),
            "structure_problems": list(p.get("structure_problems") or [])[:3],
            "gold_ops": [[o[0], list(o[1]), list(o[2])] for o in gold_ops],
            "pred_ops": [[o[0], list(o[1]), list(o[2])] for o in pred_ops],
            "gold_ops_count": len(gold_ops),
            "pred_ops_count": len(pred_ops),
            "matched_ops": matched,
            "precision": pr, "recall": rc, "f1": f1,
            "normalized_exact_match": exact,
            "checker": check_result,
            "stdout_match_post": stdout_match_post,
            "failure_category": category,
        })
        if (i + 1) % 100 == 0:
            print(f"  [analyze] {i + 1}/{len(records)} {time.time() - t0:.0f}s", flush=True)

    n = len(detail)
    matched_total = sum(r["matched_ops"] for r in detail)
    pred_total = sum(r["pred_ops_count"] for r in detail)
    gold_total = sum(r["gold_ops_count"] for r in detail)
    mp, mr, mf = dg._prf(matched_total, pred_total, gold_total)
    macro_p = sum(r["precision"] for r in detail) / n if n else None
    macro_r = sum(r["recall"] for r in detail) / n if n else None
    macro_f = sum(r["f1"] for r in detail) / n if n else None
    by_family: Dict[str, Any] = {}
    for fam in sorted({r["family"] for r in detail}):
        rs = [r for r in detail if r["family"] == fam]
        m = sum(r["matched_ops"] for r in rs)
        pt = sum(r["pred_ops_count"] for r in rs)
        gt = sum(r["gold_ops_count"] for r in rs)
        _, _, f1 = dg._prf(m, pt, gt)
        by_family[fam] = {
            "n": len(rs), "micro_f1": f1,
            "macro_f1": sum(r["f1"] for r in rs) / len(rs),
            "matched_ops": m, "pred_ops_total": pt, "gold_ops_total": gt,
            "normalized_exact_match_rate": sum(1 for r in rs if r["normalized_exact_match"]) / len(rs),
            "failure_category_counts": dict(Counter(r["failure_category"] for r in rs)),
        }
    cat_counts = Counter(r["failure_category"] for r in detail)
    # top 失败样本：优先 f1=0、非空/结构错误等；按 source index 稳定排序
    top_failures = []
    for r in sorted(detail, key=lambda x: (x["f1"], -x["generated_tokens"], x["sample_id"]))[:20]:
        top_failures.append({
            "sample_id": r["sample_id"], "family": r["family"], "task": r["task"],
            "failure_category": r["failure_category"],
            "gold_ops_count": r["gold_ops_count"], "pred_ops_count": r["pred_ops_count"],
            "matched_ops": r["matched_ops"], "f1": r["f1"],
            "normalized_exact_match": r["normalized_exact_match"],
            "generated_tokens": r["generated_tokens"],
            "generated_excerpt": r["generated_post_code"][:300],
            "gold_excerpt": r["gold_post_code"][:300],
        })
    metrics = {
        "n": n,
        "micro_precision": mp, "micro_recall": mr, "micro_f1": mf,
        "macro_precision": macro_p, "macro_recall": macro_r, "macro_f1": macro_f,
        "normalized_exact_match_n": n,
        "normalized_exact_match_hit": sum(1 for r in detail if r["normalized_exact_match"]),
        "normalized_exact_match_rate": (
            sum(1 for r in detail if r["normalized_exact_match"]) / n if n else None
        ),
        "pred_ops_total": pred_total, "gold_ops_total": gold_total,
        "matched_ops_total": matched_total,
    }
    return {
        "metrics": metrics,
        "by_family": by_family,
        "failure_category_counts": {c: int(cat_counts.get(c, 0)) for c in FAILURE_CATEGORIES},
        "top_failures": top_failures,
        "elapsed_s": round(time.time() - t0, 1),
        "detail": detail,
    }


def compare_baseline(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    diffs = {}
    exact = True
    within = True
    for key in ("micro_precision", "micro_recall", "micro_f1", "macro_f1"):
        actual = metrics.get(key)
        expected = BASELINE_T1819[key]
        if actual is None:
            diffs[key] = {"expected": expected, "actual": None, "abs_diff": None}
            exact = within = False
            continue
        d = abs(float(actual) - float(expected))
        if d > 1e-12:
            exact = False
        if d > float(BASELINE_T1819["tolerance_abs"]):
            within = False
        diffs[key] = {"expected": expected, "actual": float(actual), "abs_diff": d}
    return {
        "baseline": dict(BASELINE_T1819),
        "diffs": diffs,
        "exact_match_to_t1819": exact,
        "within_tolerance": within,
        "consistency": "exact" if exact else ("within_tolerance" if within else "mismatch_investigate"),
        "tolerance_note": BASELINE_T1819["tolerance_rule"] if not exact else "逐位一致",
    }


def run_c500(ckpt: Path, pairs_path: Path, *, light_root: str = "",
             max_new_tokens: int = 480, device: str = "cuda",
             details_out: Path, measurement_out: Path) -> Dict[str, Any]:
    import run_diag_c500 as dc

    if sha256_file(ckpt) != EXPECTED_SLIM_SHA256:
        raise SystemExit("MIX2 slim sha256 mismatch; refuse to measure")
    if sha256_file(pairs_path) != EXPECTED_EVAL_PAIRS_SHA256:
        raise SystemExit("eval_pairs sha mismatch; refuse to measure")
    records = _load_jsonl(pairs_path)
    if len(records) != EXPECTED_N:
        raise SystemExit(f"eval_pairs rows {len(records)} != {EXPECTED_N}")
    gen = dc._load_generator(str(ckpt), max_new_tokens=max_new_tokens, device=device)
    t0 = time.time()
    preds = dc.run_repair_smoke(gen, records, max_new_tokens=max_new_tokens)
    checker = None
    if light_root:
        try:
            checker = dc._load_light_checker(light_root)
        except Exception as exc:  # noqa: BLE001
            checker = None
            print(f"[warn] checker unavailable: {exc}", flush=True)
    res = analyze_predictions(records, preds, checker=checker)
    details_out.parent.mkdir(parents=True, exist_ok=True)
    with open(details_out, "w", encoding="utf-8", newline="\n") as fh:
        for r in res["detail"]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    details_sha = sha256_file(details_out)
    measurement = {
        "schema_version": 1,
        "task": TASK_ID,
        "status": "measured",
        "protocol": dict(PROTOCOL, max_new_tokens=max_new_tokens),
        "checkpoint": {"path": str(ckpt), "file_sha256": sha256_file(ckpt)},
        "eval_pairs": {"path": str(pairs_path), "sha256": sha256_file(pairs_path),
                       "rows": len(records)},
        "checker_available": checker is not None,
        "metrics": res["metrics"],
        "baseline_comparison": compare_baseline(res["metrics"]),
        "by_family": res["by_family"],
        "failure_category_counts": res["failure_category_counts"],
        "top_failures": res["top_failures"],
        "details": {"path": str(details_out), "sha256": details_sha, "rows": len(res["detail"])},
        "elapsed_s": round(time.time() - t0, 1),
    }
    measurement_out.parent.mkdir(parents=True, exist_ok=True)
    measurement_out.write_text(json.dumps(measurement, ensure_ascii=False, indent=1) + "\n",
                               encoding="utf-8")
    return measurement


def static_doc() -> Dict[str, Any]:
    pairs_path = REPO / "reports" / "paircausal_summary_2027-01b.json"
    eval_local = Path(r"G:\t\paircausal_run\eval_pairs.jsonl")
    heldout_local = Path(r"G:\t\paircausal_run\results_maskdec\heldout_500.json")
    sources = {}
    if pairs_path.is_file():
        sources["t1819_summary"] = {"path": str(pairs_path.relative_to(REPO)),
                                     "sha256": sha256_file(pairs_path)}
    if eval_local.is_file():
        sources["eval_pairs_local"] = {"path": str(eval_local), "sha256": sha256_file(eval_local),
                                        "rows": len(_load_jsonl(eval_local))}
    if heldout_local.is_file():
        sources["t1839_heldout_reference"] = {"path": str(heldout_local),
                                               "sha256": sha256_file(heldout_local)}
    ref_1839 = None
    if heldout_local.is_file():
        h = _load_json(heldout_local)
        p3 = (h.get("paircausal") or {}).get("panel3") or {}
        ref_1839 = {"status": "existing_reference_not_new_measurement",
                    "micro_f1": p3.get("micro_f1"), "macro_f1": p3.get("macro_f1"),
                    "source": str(heldout_local)}
    return {
        "schema_version": 1,
        "task": TASK_ID,
        "status": "blocked",
        "blocked_reason": "C500 spec333 不可用/未完成 500 条逐条预测采集；不伪造数字，不切 V100。",
        "protocol": dict(PROTOCOL),
        "expected_slim_sha256": EXPECTED_SLIM_SHA256,
        "expected_eval_pairs_sha256": EXPECTED_EVAL_PAIRS_SHA256,
        "baseline_t1819": dict(BASELINE_T1819),
        "sources": sources,
        "t1839_reference": ref_1839,
        "measurement": None,
        "measurement_status": "blocked",
        "planned_details_path": r"G:\t\paircausal_audit\repair_error_predictions_2027-01d.jsonl",
        "invariants": {
            "no_eval_or_threshold_modified": True,
            "large_predictions_not_in_git": True,
            "no_training": True,
            "no_v100_or_high_cost_fallback": True,
        },
    }


def render_markdown(doc: Mapping[str, Any]) -> str:
    lines = [
        "# 留出 500 修复误差解剖（2027-01d / T-1883）",
        "",
        "## 结论",
        "",
    ]
    if doc.get("status") == "measured":
        m = doc["metrics"]
        cmp_ = doc["baseline_comparison"]
        lines += [
            f"- MIX2 slim 在 `eval_pairs.jsonl` n={m['n']} 上实测：micro F1={m['micro_f1']}，"
            f"macro F1={m['macro_f1']}，micro P={m['micro_precision']}，micro R={m['micro_recall']}，"
            f"normalized exact={m['normalized_exact_match_hit']}/{m['n']}。",
            f"- 与 T-1819 MIX2 基线对照：`{cmp_['consistency']}`"
            f"（exact_match={cmp_['exact_match_to_t1819']}，within_tolerance={cmp_['within_tolerance']}）。"
            f"{cmp_['tolerance_note']}",
            f"- 预测明细（不入 git）：`{doc['details']['path']}`，rows={doc['details']['rows']}，"
            f"sha256=`{doc['details']['sha256']}`。",
            "",
        ]
    else:
        lines += [
            "- 状态：**blocked**，尚未取得 C500 spec333 + MIX2 slim 的 500 条逐条预测；"
            "不伪造数字、不切 V100/高价卡。",
            f"- 既有 T-1819 MIX2 基线（仅引用，不是本次新测）：micro F1=0.0018154311649016639，"
            f"macro F1=0.0008（n=500，eval_pairs sha `{EXPECTED_EVAL_PAIRS_SHA256}`，"
            f"MIX2 slim sha `{EXPECTED_SLIM_SHA256}`）。",
            f"- 既有 T-1839 参考：{json.dumps(doc.get('t1839_reference'), ensure_ascii=False)}。",
            f"- 复现命令（C500 spec333 容器内）：`python scripts/audit_repair_errors.py --run-c500 "
            "--checkpoint /workspace/work/MIX2_best.pt --pairs /workspace/work/eval_pairs.jsonl "
            "--light-root /workspace/light_root --details-out /workspace/work/repair_error_predictions_2027-01d.jsonl "
            "--measurement-out /workspace/work/repair_error_anatomy_measurement.json`。",
            "",
        ]
    lines += [
        "## 协议与 provenance",
        "",
        f"- 协议：`{json.dumps(doc['protocol'], ensure_ascii=False)}`",
        f"- eval_pairs sha256：`{doc.get('expected_eval_pairs_sha256')}`；MIX2 slim sha256：`{doc.get('expected_slim_sha256')}`。",
        f"- 基线 T-1819：`{json.dumps(doc['baseline_t1819'], ensure_ascii=False)}`",
        "",
    ]
    if doc.get("status") == "measured":
        lines += [
            "## 按族分解",
            "",
            "| 族 | n | micro F1 | macro F1 | 精确匹配率 | 失败类别计数 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for fam, s in doc["by_family"].items():
            lines.append(
                f"| `{fam}` | {s['n']} | {s['micro_f1']} | {s['macro_f1']} | "
                f"{s['normalized_exact_match_rate']} | {json.dumps(s['failure_category_counts'], ensure_ascii=False)} |"
            )
        lines += [
            "", "## 失败类型分解（互斥主类别）", "",
            f"- `{json.dumps(doc['failure_category_counts'], ensure_ascii=False)}`",
            "", "## Top 失败样本（最多 20 条）", "",
            "| sample_id | 族 | 类别 | gold/pred ops | matched | f1 | 生成摘要 |",
            "| --- | --- | --- | --- | ---: | ---: | --- |",
        ]
        for f in doc.get("top_failures", []):
            ex = str(f.get("generated_excerpt") or "").replace("|", "\\|").replace("\n", " // ")[:160]
            lines.append(
                f"| `{f['sample_id']}` | `{f['family']}` | `{f['failure_category']}` | "
                f"{f['gold_ops_count']}/{f['pred_ops_count']} | {f['matched_ops']} | {f['f1']} | {ex} |"
            )
    else:
        lines += ["## 失败类型分解与 Top 失败样本", "", "- 待 C500 实测采集后填充（当前 blocked）。"]
    lines += [
        "",
        "## 修复数据/课程建议（不改评测集/阈值）",
        "",
        "- 优先补 v2 风格的『失败 pre → 决策 → 修复 post』短序列（见 T-1885 外部数据 3,000 对，不自动生效）；"
        "重点先解决空代码/无 edit/结构截断，再优化 op 类型与过度编辑。",
        "- 下一单变量预注册前必须先看这里的失败类别占比与 by_family；不把本报告当作 pass/go 或 950M 解锁。",
        f"- 不变量：`{json.dumps(doc.get('invariants', {}), ensure_ascii=False)}`",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-1883 repair error anatomy")
    ap.add_argument("--out-json", default=str(REPO / "reports" / "repair_error_anatomy_2027-01d.json"))
    ap.add_argument("--out-md", default=str(REPO / "reports" / "repair_error_anatomy_2027-01d.md"))
    ap.add_argument("--measurement", default="")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--run-c500", action="store_true")
    ap.add_argument("--checkpoint", default=str(REPO / "MIX2_best.pt"))
    ap.add_argument("--pairs", default=r"G:\t\paircausal_run\eval_pairs.jsonl")
    ap.add_argument("--light-root", default="")
    ap.add_argument("--details-out", default=r"G:\t\paircausal_audit\repair_error_predictions_2027-01d.jsonl")
    ap.add_argument("--measurement-out", default="")
    ap.add_argument("--max-new-tokens", type=int, default=480)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    if args.run_c500:
        mo = Path(args.measurement_out or (Path(args.details_out).with_suffix(".summary.json")))
        m = run_c500(Path(args.checkpoint), Path(args.pairs), light_root=args.light_root,
                     max_new_tokens=args.max_new_tokens, device=args.device,
                     details_out=Path(args.details_out), measurement_out=mo)
        print(json.dumps({"status": m["status"], "metrics": m["metrics"],
                          "failure_category_counts": m["failure_category_counts"]},
                         ensure_ascii=False), flush=True)
        return 0
    doc = static_doc()
    if args.measurement:
        m = _load_json(Path(args.measurement))
        doc["status"] = "measured"
        doc["measurement_status"] = "measured"
        doc["measurement"] = m
        for k in ("metrics", "baseline_comparison", "by_family", "failure_category_counts",
                  "top_failures", "details", "checkpoint", "eval_pairs", "protocol"):
            if k in m:
                doc[k] = m[k]
        doc["measurement_source"] = {"path": args.measurement,
                                     "sha256": sha256_file(Path(args.measurement))}
    if args.write:
        pj, pm = Path(args.out_json), Path(args.out_md)
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        pm.write_text(render_markdown(doc), encoding="utf-8")
    print(json.dumps({"out_json": args.out_json, "status": doc["status"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
