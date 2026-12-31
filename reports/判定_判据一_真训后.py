# -*- coding: utf-8 -*-
"""T-0580 · 判据①真训后判定：U（决策进共享序列）vs X（决策只放前缀）。

只读两份原始评测 JSON，不碰 ``train_openi.py`` 的 judge 门禁。

口径（沿用 T-0568 / 旧 SCNet 复现脚本，不放松）：

* 语义通过 = 外部 checker 判 ok **且** stdout 与固定 expect 一致；
* 模型自吐 ``<V:PASS>`` 不计通过；空 ``<CODE>`` 留在分母，semantic_ok=False；
* checker 不可用 / 未复核 → ``unknown``，不许硬判 pass；
* 语义率与多数类基线（T-0568 二项口径：max(hit, n-hit)/n）、随机基线、
  Wilson 95% 区间一起报；U−X 差值用 Newcombe–Wilson 95% 区间；
* 线性探针准确率与决策点多数类基线、随机基线、Wilson 95% 一起报；
* 结论只分三档：``pass`` / ``fail`` / ``unknown``（零信号 -> fail）。

用法::

    python reports/判定_判据一_真训后.py \\
        --u reports/eval_judge1_u.json --x reports/eval_judge1_x.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

Z95 = 1.959963984540054
LEVELS = ("L1", "L3")


def wilson(hit: int, n: int, z: float = Z95) -> Dict[str, float]:
    """Wilson 95% 区间（二项比例）；n=0 时返回全 0。"""
    if n <= 0:
        return {"low": 0.0, "high": 0.0, "center": 0.0}
    p = hit / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"low": max(0.0, center - half), "high": min(1.0, center + half),
            "center": center}


def majority_baseline(hit: int, n: int) -> Dict[str, Any]:
    """T-0568 二项口径：恒预测多数类（pass/fail）的准确率与标签。"""
    if n <= 0:
        return {"rate": 0.0, "label": "unknown",
                "counts": {"pass": 0, "fail": 0}}
    fails = n - hit
    label = "pass" if hit >= fails else "fail"
    return {"rate": max(hit, fails) / n, "label": label,
            "counts": {"pass": hit, "fail": fails}}


def random_baseline(hit: int, n: int) -> Dict[str, float]:
    """随机基线：按观测类别先验抽签的期望准确率 + 均匀随机 0.5。"""
    if n <= 0:
        return {"prior_matched": 0.0, "uniform": 0.5, "prior_pass": 0.0}
    p = hit / n
    return {"prior_matched": p * p + (1 - p) * (1 - p),
            "uniform": 0.5, "prior_pass": p}


def newcombe_diff_ci(hit1: int, n1: int, hit2: int, n2: int) -> Dict[str, Any]:
    """独立比例的 U−X 差值及 Newcombe–Wilson 95% 区间。"""
    if n1 <= 0 or n2 <= 0:
        return {"diff": 0.0, "low": 0.0, "high": 0.0,
                "p1": 0.0, "p2": 0.0, "method": "newcombe-wilson-95"}
    p1, p2 = hit1 / n1, hit2 / n2
    w1, w2 = wilson(hit1, n1), wilson(hit2, n2)
    diff = p1 - p2
    low = diff - math.sqrt((p1 - w1["low"]) ** 2 + (w2["high"] - p2) ** 2)
    high = diff + math.sqrt((w1["high"] - p1) ** 2 + (p2 - w2["low"]) ** 2)
    return {"diff": diff, "low": max(-1.0, low), "high": min(1.0, high),
            "p1": p1, "p2": p2, "method": "newcombe-wilson-95"}


def rate_verdict(hit: int, n: int, *, checker_status: str,
                 checker_reviewed: int, has_wilson: bool = True) -> Dict[str, Any]:
    """语义率判定：按 T-0568 规则给 pass / fail / unknown。"""
    if not has_wilson or n <= 0:
        return {"verdict": "unknown", "verdict3": "unknown",
                "reason": "缺少样本或 Wilson 区间"}
    if checker_status != "ok" or checker_reviewed <= 0:
        return {"verdict": "unknown", "verdict3": "unknown",
                "reason": f"checker 未复核（status={checker_status}，reviewed={checker_reviewed}/{n}）"}
    maj = majority_baseline(hit, n)
    ci = wilson(hit, n)
    rate = hit / n
    # T-0568 的 majority_baseline=max(hit,n-hit)/n 在 hit>n/2 时恒等于语义率，
    # 若拿它当门槛会自指（永远不能 pass）。判定用非自指的「恒预测失败类」基线
    # (n-hit)/n：准确率必须 > 50% 且 Wilson 下界超过它；原式仍原样报出。
    fail_floor = (n - hit) / n
    if rate <= fail_floor:
        return {"verdict": "fail_zero_signal", "verdict3": "fail",
                "reason": (f"语义率 {hit}/{n}={rate:.2%} ≤ 恒预测失败类基线 "
                           f"{fail_floor:.2%}（T-0568 多数类基线 {maj['rate']:.2%}，"
                           f"恒预测 {maj['label']}），零信号")}
    if ci["low"] <= fail_floor:
        return {"verdict": "unknown", "verdict3": "unknown",
                "reason": (f"语义率 {rate:.2%} 高于恒预测失败类基线 {fail_floor:.2%}，"
                           f"但 Wilson 下界 {ci['low']:.2%} 未超过基线")}
    return {"verdict": "pass", "verdict3": "pass",
            "reason": (f"语义率 {rate:.2%} 高于恒预测失败类基线 {fail_floor:.2%}，"
                       f"且 Wilson 下界 {ci['low']:.2%} 超过基线")}


def probe_verdict(probe: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """线性探针判定：准确率对比决策点多数类/全局多数类基线（取更严者）。"""
    if not isinstance(probe, dict):
        return {"verdict": "unknown", "verdict3": "unknown",
                "reason": "缺少 probe 字段"}
    n = int(probe.get("n_tokens") or 0)
    hit = int(probe.get("test_correct") or 0)
    acc = float(probe.get("test_accuracy") or 0.0)
    ci = probe.get("wilson95") or {}
    maj_opt = probe.get("majority_option_baseline")
    maj_cls = probe.get("majority_class_baseline")
    if n <= 0 or not ci or maj_opt is None:
        return {"verdict": "unknown", "verdict3": "unknown",
                "reason": "缺少 probe 样本/区间/多数类基线"}
    baseline = max(float(maj_opt), float(maj_cls if maj_cls is not None else 0.0))
    if acc <= baseline:
        return {"verdict": "fail_zero_signal", "verdict3": "fail",
                "reason": (f"探针准确率 {hit}/{n}={acc:.2%} ≤ 多数类基线 "
                           f"{baseline:.2%}（决策点多数类 {float(maj_opt):.2%}，"
                           f"全局多数类 {float(maj_cls or 0.0):.2%}），零信号")}
    if float(ci.get("low", 0.0)) <= baseline:
        return {"verdict": "unknown", "verdict3": "unknown",
                "reason": (f"探针准确率 {acc:.2%} 高于多数类 {baseline:.2%}，"
                           f"但 Wilson 下界 {float(ci.get('low', 0.0)):.2%} 未超过基线")}
    return {"verdict": "pass", "verdict3": "pass",
            "reason": (f"探针准确率 {acc:.2%} 高于多数类 {baseline:.2%}，"
                       f"且 Wilson 下界 {float(ci.get('low', 0.0)):.2%} 超过基线")}


def summarize_level(payload: Dict[str, Any], level: str) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = list(payload.get(f"{level}_rows") or [])
    summary = (payload.get("summary") or {}).get(level) or {}
    n = len(rows)
    hit = sum(1 for r in rows if r.get("semantic_ok"))
    check_pass = sum(1 for r in rows if r.get("check_pass"))
    empty = sum(1 for r in rows if r.get("empty_code"))
    # 与 T-0568 对齐的 checker 复核口径：非空代码送入外部 checker 的行数
    reviewed = sum(1 for r in rows if not r.get("empty_code"))
    status = str(summary.get("checker_status") or
                 ("ok" if n > 0 and all("check_error" in r for r in rows) else "unknown"))
    ci = wilson(hit, n)
    maj = majority_baseline(hit, n)
    rnd = random_baseline(hit, n)
    dec_tok = sum(int(r.get("decision_tokens") or 0) for r in rows)
    ctrl_tok = sum(int(r.get("control_tokens") or 0) for r in rows)
    tot_tok = sum(int(r.get("tokens") or 0) for r in rows)
    mean_dec = (sum(float(r.get("decision_density") or 0.0) for r in rows) / n) if n else 0.0
    mean_ctrl = (sum(float(r.get("control_density") or 0.0) for r in rows) / n) if n else 0.0
    verdict = rate_verdict(hit, n, checker_status=status,
                           checker_reviewed=reviewed, has_wilson=bool(ci))
    return {
        "level": level, "n": n,
        "semantic_hit": hit,
        "semantic_rate": (hit / n) if n else 0.0,
        "check_pass": check_pass,
        "wilson95": ci,
        "majority": maj,
        "random": rnd,
        "checker_status": status,
        "checker_reviewed": reviewed,
        "coverage": (reviewed / n) if n else 0.0,
        "empty_code": empty,
        "empty_code_rate": (empty / n) if n else 0.0,
        "vpass_counted_as_pass": 0,
        "decision_tokens": dec_tok,
        "control_tokens": ctrl_tok,
        "total_tokens": tot_tok,
        "decision_density_pooled": (dec_tok / tot_tok) if tot_tok else 0.0,
        "control_density_pooled": (ctrl_tok / tot_tok) if tot_tok else 0.0,
        "mean_decision_density": mean_dec,
        "mean_control_density": mean_ctrl,
        "verdict": verdict["verdict"],
        "verdict3": verdict["verdict3"],
        "verdict_reason": verdict["reason"],
    }


def summarize_probe(probe: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(probe, dict):
        return {"available": False, "verdict": "unknown", "verdict3": "unknown",
                "verdict_reason": "缺少 probe 字段"}
    n = int(probe.get("n_tokens") or 0)
    hit = int(probe.get("test_correct") or 0)
    acc = float(probe.get("test_accuracy") or 0.0)
    counts = probe.get("class_counts") or {}
    total_c = sum(int(v) for v in counts.values()) or 1
    prior_matched = sum((int(v) / total_c) ** 2 for v in counts.values())
    cls_maj = max((int(v) / total_c for v in counts.values()), default=0.0)
    v = probe_verdict(probe)
    return {
        "available": True,
        "method": probe.get("method", ""),
        "input": probe.get("input", ""),
        "n_tokens": n, "n_rows": int(probe.get("n_rows") or 0),
        "n_classes": int(probe.get("n_classes") or 0),
        "feature_dim": int(probe.get("feature_dim") or 0),
        "param_count": int(probe.get("param_count") or 0),
        "test_correct": hit,
        "test_accuracy": acc,
        "wilson95": probe.get("wilson95") or (wilson(hit, n) if n else {}),
        "majority_option_baseline": float(probe.get("majority_option_baseline") or 0.0),
        "majority_class_baseline": float(probe.get("majority_class_baseline") or cls_maj),
        "random_baseline": {
            "uniform_per_point": float((probe.get("random_baseline") or {}).get("uniform_per_point") or 0.0),
            "prior_matched": prior_matched,
        },
        "macro_accuracy_by_point": float(probe.get("macro_accuracy_by_point") or 0.0),
        "macro_majority_option_baseline": float(probe.get("macro_majority_option_baseline") or 0.0),
        "per_point": probe.get("per_point") or {},
        "dataset_split": probe.get("dataset_split", ""),
        "verdict": v["verdict"], "verdict3": v["verdict3"],
        "verdict_reason": v["reason"],
    }


def evaluate_pair(u_payload: Dict[str, Any], x_payload: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"arms": {}, "comparison": {}, "levels": list(LEVELS)}
    for arm, payload in (("U", u_payload), ("X", x_payload)):
        levels = {lv: summarize_level(payload, lv) for lv in LEVELS}
        probe = summarize_probe(payload.get("probe"))
        # 每个 level 独立三档；arm 语义 verdict 取更差的一档（fail > unknown > pass）
        order = {"fail": 0, "unknown": 1, "pass": 2}
        sem_bad = min((levels[lv]["verdict3"] for lv in LEVELS), key=lambda v: order[v])
        arm_verdict = "fail" if sem_bad == "fail" else ("unknown" if sem_bad == "unknown" else "pass")
        out["arms"][arm] = {
            "model": payload.get("model") or {},
            "levels": levels,
            "probe": probe,
            "semantic_verdict": sem_bad,
            "arm_verdict": arm_verdict,
        }
    for lv in LEVELS:
        lu, lx = out["arms"]["U"]["levels"][lv], out["arms"]["X"]["levels"][lv]
        out["comparison"][lv] = {
            "u_semantic_hit": lu["semantic_hit"], "u_n": lu["n"],
            "x_semantic_hit": lx["semantic_hit"], "x_n": lx["n"],
            "u_minus_x_semantic": newcombe_diff_ci(
                lu["semantic_hit"], lu["n"], lx["semantic_hit"], lx["n"]),
            "u_minus_x_mean_decision_density":
                lu["mean_decision_density"] - lx["mean_decision_density"],
            "u_minus_x_mean_control_density":
                lu["mean_control_density"] - lx["mean_control_density"],
            "u_minus_x_empty_code_rate": lu["empty_code_rate"] - lx["empty_code_rate"],
        }
    pu, px = out["arms"]["U"]["probe"], out["arms"]["X"]["probe"]
    if pu.get("available") and px.get("available"):
        out["comparison"]["probe"] = {
            "u_test_correct": pu["test_correct"], "u_n": pu["n_tokens"],
            "x_test_correct": px["test_correct"], "x_n": px["n_tokens"],
            "u_minus_x_accuracy": newcombe_diff_ci(
                pu["test_correct"], pu["n_tokens"], px["test_correct"], px["n_tokens"]),
            "u_minus_x_macro_accuracy_by_point":
                pu["macro_accuracy_by_point"] - px["macro_accuracy_by_point"],
        }
    else:
        out["comparison"]["probe"] = {"u_minus_x_accuracy": {"diff": 0.0, "low": 0.0, "high": 0.0},
                                      "note": "probe unavailable"}
    # 总判定
    u = out["arms"]["U"]
    unknown_reason = None
    for arm in ("U", "X"):
        for lv in LEVELS:
            lv_s = out["arms"][arm]["levels"][lv]
            if lv_s["checker_status"] != "ok" or lv_s["checker_reviewed"] <= 0:
                unknown_reason = f"{arm}/{lv} checker 未复核"
        if not out["arms"][arm]["probe"].get("available"):
            unknown_reason = f"{arm} 缺少 probe"
    if unknown_reason:
        overall = "unknown"
        overall_reason = unknown_reason
    elif u["semantic_verdict"] == "fail" or u["probe"]["verdict3"] == "fail":
        overall = "fail"
        overall_reason = ("U 臂语义或探针低于多数类基线，判零信号（fail）；"
                          "U−X 差值区间见 comparison，不拿旧 9/36 条跨口径硬减")
    elif u["semantic_verdict"] == "pass" and u["probe"]["verdict3"] == "pass":
        overall = "pass"
        overall_reason = "U 臂 L1/L3 语义与探针均显著高于多数类基线，且 checker 复核完成"
    else:
        overall = "unknown"
        overall_reason = "U 臂存在高于多数类但 Wilson 下界未超过基线的项，样本量不足以判 pass"
    out["overall"] = {"verdict": overall, "verdict3": overall, "reason": overall_reason}
    return out


def _pct(x: float) -> str:
    return f"{float(x) * 100:.2f}%"


def print_summary(result: Dict[str, Any]) -> None:
    print("== T-0580 判据①真训后判定（U 共享序列 vs X 前缀外挂） ==\n")
    for arm in ("U", "X"):
        a = result["arms"][arm]
        print(f"[{arm}] 语义判定: {a['semantic_verdict']} / 臂判定: {a['arm_verdict']}")
        for lv in LEVELS:
            s = a["levels"][lv]
            ci = s["wilson95"]
            print(f"  {lv}: n={s['n']} 语义 {s['semantic_hit']}/{s['n']} = {_pct(s['semantic_rate'])}；"
                  f"check_pass {s['check_pass']}；空代码 {s['empty_code']}；"
                  f"checker {s['checker_status']} 复核 {s['checker_reviewed']}/{s['n']}")
            print(f"    多数类基线 {_pct(s['majority']['rate'])}（恒预测 {s['majority']['label']}）；"
                  f"随机 prior={_pct(s['random']['prior_matched'])}/uniform={_pct(s['random']['uniform'])}；"
                  f"Wilson [{_pct(ci['low'])}, {_pct(ci['high'])}]")
            print(f"    决策密度均 {_pct(s['mean_decision_density'])}/pooled {_pct(s['decision_density_pooled'])}；"
                  f"控制密度均 {_pct(s['mean_control_density'])}/pooled {_pct(s['control_density_pooled'])}")
            print(f"    判定: {s['verdict']} — {s['verdict_reason']}")
        p = a["probe"]
        if p.get("available"):
            ci = p["wilson95"]
            print(f"  probe: 准确率 {p['test_correct']}/{p['n_tokens']} = {_pct(p['test_accuracy'])}；"
                  f"Wilson [{_pct(ci.get('low', 0))}, {_pct(ci.get('high', 0))}]；"
                  f"参数 {p['param_count']}")
            print(f"    多数类基线（决策点多数类 {_pct(p['majority_option_baseline'])} / "
                  f"全局多数类 {_pct(p['majority_class_baseline'])}）；"
                  f"随机 uniform={_pct(p['random_baseline']['uniform_per_point'])} / "
                  f"prior={_pct(p['random_baseline']['prior_matched'])}")
            print(f"    宏平均(按决策点) {_pct(p['macro_accuracy_by_point'])} vs 多数类 {_pct(p['macro_majority_option_baseline'])}")
            print(f"    判定: {p['verdict']} — {p['verdict_reason']}")
        else:
            print(f"  probe: {p['verdict_reason']}")
        print()
    print("== U−X 对比（Newcombe–Wilson 95%） ==")
    for lv in LEVELS:
        c = result["comparison"][lv]
        d = c["u_minus_x_semantic"]
        print(f"{lv} 语义差: {c['u_semantic_hit']}/{c['u_n']} − {c['x_semantic_hit']}/{c['x_n']} = "
              f"{_pct(d['diff'])}，95% [{_pct(d['low'])}, {_pct(d['high'])}]；"
              f"决策密度差 {c['u_minus_x_mean_decision_density']:+.4%}，"
              f"控制密度差 {c['u_minus_x_mean_control_density']:+.4%}，"
              f"空代码率差 {c['u_minus_x_empty_code_rate']:+.4%}")
    if "probe" in result["comparison"] and "u_test_correct" in result["comparison"]["probe"]:
        c = result["comparison"]["probe"]
        d = c["u_minus_x_accuracy"]
        print(f"probe 准确率差: {c['u_test_correct']}/{c['u_n']} − {c['x_test_correct']}/{c['x_n']} = "
              f"{_pct(d['diff'])}，95% [{_pct(d['low'])}, {_pct(d['high'])}]；"
              f"宏平均差 {c['u_minus_x_macro_accuracy_by_point']:+.4%}")
    o = result["overall"]
    print(f"\n总判定: {o['verdict']} — {o['reason']}")


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-0580 判据①真训后判定（只读两份原始评测 JSON）")
    ap.add_argument("--u", default="reports/eval_judge1_u.json")
    ap.add_argument("--x", default="reports/eval_judge1_x.json")
    ap.add_argument("--json", default=None, help="可选：把判定统计写到指定 JSON")
    args = ap.parse_args(list(argv) if argv is not None else None)
    pu, px = Path(args.u), Path(args.x)
    for p in (pu, px):
        if not p.is_file():
            print(f"缺少产物：{p}", file=sys.stderr)
            return 2
    u_payload = json.loads(pu.read_text(encoding="utf-8"))
    x_payload = json.loads(px.read_text(encoding="utf-8"))
    result = evaluate_pair(u_payload, x_payload)
    print_summary(result)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
