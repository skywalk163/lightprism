# -*- coding: utf-8 -*-
"""T-0568 · 判据①的 SCNet 移植口径：裸生成 + 外部 checker 的可判定结论。

本脚本不碰 ``train_openi.py`` 的 judge 门禁，只读 T-0568 的三份 SCNet 评测产物：

    reports/scnet_judge1_300m_2000.json
    reports/scnet_judge1_ab_a.json
    reports/scnet_judge1_ab_b.json

口径（与 T-0558 / T-0559 / T-0567 一致，不放松）：

* 语义通过 = 外部 checker 判 ok **且** 程序 stdout 与固定 ``expect`` 一致；
* 模型自吐 ``<V:PASS>`` 不计通过；空 ``<CODE>`` 不送 checker，但**留在分母**；
* checker 不可用 / 覆盖不足时判 ``unknown``，不许硬判 pass；
* 判据①的 SCNet 代理问题：C（统一序列裸生成）的语义正确率是否高于
  「恒预测多数类」与随机基线。C ≤ 多数类基线即记「零信号」。

用法：

    python reports/判定_判据一_SCNet复现.py
    python reports/判定_判据一_SCNet复现.py --json reports/判据一_stats.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

MODELS = ("300m_2000", "ab_a", "ab_b")
PREFIX_CATEGORY = {
    "fs": "文件排序",
    "js": "读 JSON 字段",
    "tx": "文本计数/替换",
    "ls": "列表统计",
    "ar": "简单算术函数",
    "th": "阈值/诊断类",
}
CATEGORY_ORDER = [
    "文件排序",
    "读 JSON 字段",
    "文本计数/替换",
    "列表统计",
    "简单算术函数",
    "阈值/诊断类",
]
Z95 = 1.959963984540054


def wilson(hit: int, n: int, z: float = Z95) -> Dict[str, float]:
    """Wilson 95% 区间（二项比例），n=0 时返回 0。"""
    if n <= 0:
        return {"low": 0.0, "high": 0.0, "center": 0.0}
    p = hit / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"low": max(0.0, center - half), "high": min(1.0, center + half),
            "center": center}


def majority_baseline(hit: int, n: int) -> Dict[str, Any]:
    """恒预测多数类的准确率；同时给出多数类标签。"""
    if n <= 0:
        return {"rate": 0.0, "label": "unknown", "counts": {"pass": 0, "fail": 0}}
    fails = n - hit
    label = "pass" if hit >= fails else "fail"
    return {"rate": max(hit, fails) / n, "label": label,
            "counts": {"pass": hit, "fail": fails}}


def random_baseline(hit: int, n: int) -> Dict[str, Any]:
    """随机基线：按观测类别先验抽签的期望准确率；另给均匀随机 0.5。"""
    if n <= 0:
        return {"prior_matched": 0.0, "uniform": 0.5, "prior_pass": 0.0}
    p = hit / n
    return {"prior_matched": p * p + (1 - p) * (1 - p),
            "uniform": 0.5, "prior_pass": p}


def load_category_map(tasks_file: Optional[Path]) -> Dict[str, str]:
    """优先读 T-0567 的固定评测集；文件不在时按 id 前缀回退。"""
    if tasks_file and tasks_file.is_file():
        raw = json.loads(tasks_file.read_text(encoding="utf-8"))
        items = raw.get("prompts") if isinstance(raw, dict) else raw
        return {str(p["id"]): str(p["category"]) for p in items or []}
    return {}


def category_of(row: Dict[str, Any], mapping: Dict[str, str]) -> str:
    if row.get("id") in mapping:
        return mapping[row["id"]]
    prefix = str(row.get("id", "")).split("-", 1)[0]
    return PREFIX_CATEGORY.get(prefix, "未分类")


def load_report(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"缺少产物：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(payload: Dict[str, Any], mapping: Dict[str, str]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = list(payload.get("samples", {}).get("unconstrained", []))
    n = len(rows)
    hit = sum(1 for r in rows if r.get("semantic_ok"))
    checker_ok_or_fail = sum(1 for r in rows if r.get("checker") in ("ok", "fail"))
    checker_pass = sum(1 for r in rows if r.get("checker") == "ok")
    empty = sum(1 for r in rows if r.get("code_empty"))
    vpass = sum(1 for r in rows if r.get("vpass_generated"))
    degenerate = sum(1 for r in rows if r.get("repetition", {}).get("degenerate"))
    status = str(payload.get("summary", {}).get("checker_status") or "unknown")

    per_cat: Dict[str, Dict[str, Any]] = {}
    for cat in CATEGORY_ORDER:
        cat_rows = [r for r in rows if category_of(r, mapping) == cat]
        cat_hit = sum(1 for r in cat_rows if r.get("semantic_ok"))
        per_cat[cat] = {"n": len(cat_rows), "hit": cat_hit,
                        "rate": (cat_hit / len(cat_rows)) if cat_rows else 0.0}
    cat_rates = [v["rate"] for v in per_cat.values() if v["n"]]
    macro = sum(cat_rates) / len(cat_rates) if cat_rates else 0.0

    structure_legal = sum(1 for r in rows if r.get("structure_legal"))
    decision_tokens = sum(
        int(r.get("density", {}).get("decision_tokens") or 0) for r in rows)
    control_tokens = sum(
        int(r.get("density", {}).get("control_tokens") or 0) for r in rows)
    total_tokens = sum(
        int(r.get("density", {}).get("total_tokens") or 0) for r in rows)
    rows_with_decision = sum(
        1 for r in rows if (r.get("density", {}).get("decision_tokens") or 0) > 0)
    # 与评测器 md 表一致的「逐样本均值」；pooled 是全体 token 的汇总占比。
    mean_decision = (sum(float(r.get("density", {}).get("decision_density") or 0.0)
                         for r in rows) / n) if n else 0.0
    mean_control = (sum(float(r.get("density", {}).get("control_density") or 0.0)
                        for r in rows) / n) if n else 0.0

    maj = majority_baseline(hit, n)
    rnd = random_baseline(hit, n)
    ci = wilson(hit, n)

    if status != "ok" or checker_ok_or_fail == 0:
        verdict = "unknown"
        reason = (f"checker 未复核（status={status}，复核 {checker_ok_or_fail}/{n}），"
                  "语义正确率不能作为能力证据")
    elif hit / n <= maj["rate"]:
        verdict = "fail_zero_signal"
        reason = (f"C = {hit}/{n} = {hit / n:.2%} ≤ 多数类基线 "
                  f"{maj['rate']:.2%}（恒预测 {maj['label']}），判零信号")
    elif ci["low"] <= maj["rate"]:
        verdict = "unknown"
        reason = (f"C = {hit}/{n} = {hit / n:.2%} 高于多数类基线 "
                  f"{maj['rate']:.2%}，但 Wilson 下界 {ci['low']:.2%} 未超过基线，"
                  "样本量不足以判 pass")
    else:
        verdict = "pass"
        reason = (f"C = {hit}/{n} = {hit / n:.2%} 高于多数类基线 "
                  f"{maj['rate']:.2%}，且 Wilson 下界 {ci['low']:.2%} 超过基线")

    return {
        "label": payload.get("label", ""),
        "n": n,
        "semantic_hit": hit,
        "semantic_rate": (hit / n) if n else 0.0,
        "macro_rate": macro,
        "wilson95": ci,
        "majority": maj,
        "random": rnd,
        "checker_status": status,
        "checker_reviewed": checker_ok_or_fail,
        "checker_passed": checker_pass,
        "coverage": (checker_ok_or_fail / n) if n else 0.0,
        "structure_legal": structure_legal,
        "empty_code": empty,
        "vpass_generated": vpass,
        "vpass_counted_as_pass": 0,
        "degenerate": degenerate,
        "decision_tokens": decision_tokens,
        "control_tokens": control_tokens,
        "total_tokens": total_tokens,
        "decision_density": (decision_tokens / total_tokens) if total_tokens else 0.0,
        "control_density": (control_tokens / total_tokens) if total_tokens else 0.0,
        "mean_decision_density": mean_decision,
        "mean_control_density": mean_control,
        "rows_with_decision_token": rows_with_decision,
        "per_category": per_cat,
        "verdict": verdict,
        "verdict_reason": reason,
        "external_baseline": {
            "status": "unknown",
            "gap": None,
            "note": "SCNet 侧没有可用的外挂决策分类器基线（V100/OpenI 的 A 组不可移植），"
                    "按卡面口径记 unknown，不拿 1~2 条差异凑 pass",
        },
    }


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def print_summary(stats: Dict[str, Dict[str, Any]]) -> None:
    print("== 判据① SCNet 移植口径（裸生成 + 外部 checker） ==\n")
    for model in MODELS:
        s = stats[model]
        print(f"[{model}] n={s['n']} 语义 {s['semantic_hit']}/{s['n']} = "
              f"{_pct(s['semantic_rate'])}；宏平均 {_pct(s['macro_rate'])}")
        print(f"  多数类基线 {_pct(s['majority']['rate'])}"
              f"（恒预测 {s['majority']['label']}）；"
              f"随机基线 prior={_pct(s['random']['prior_matched'])} / "
              f"uniform={_pct(s['random']['uniform'])}")
        ci = s["wilson95"]
        print(f"  Wilson 95%: [{_pct(ci['low'])}, {_pct(ci['high'])}]")
        print(f"  checker: {s['checker_status']}，复核 {s['checker_reviewed']}/{s['n']}"
              f"（ok {s['checker_passed']}）；空代码 {s['empty_code']}；"
              f"V:PASS {s['vpass_generated']}（计 0）")
        print(f"  决策密度（逐样本均值）{_pct(s['mean_decision_density'])} / "
              f"控制密度 {_pct(s['mean_control_density'])}；"
              f"pooled 决策 {_pct(s['decision_density'])} / 控制 {_pct(s['control_density'])}；"
              f"含决策 token 的样本 {s['rows_with_decision_token']}/{s['n']}")
        print(f"  判定: {s['verdict']} — {s['verdict_reason']}\n")


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="判据① SCNet 复现判定（只读产物）")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--tasks-file", default="data/eval/unconstrained_tasks.json")
    ap.add_argument("--json", default=None, help="把统计写到指定 JSON（可选）")
    args = ap.parse_args(list(argv) if argv is not None else None)

    root = Path(__file__).resolve().parents[1]
    reports = (root / args.reports_dir).resolve()
    tasks = (root / args.tasks_file).resolve()
    mapping = load_category_map(tasks)

    stats: Dict[str, Dict[str, Any]] = {}
    for model in MODELS:
        payload = load_report(reports / f"scnet_judge1_{model}.json")
        stats[model] = evaluate(payload, mapping)

    print_summary(stats)
    if args.json:
        out = Path(args.json)
        if not out.is_absolute():
            out = root / out
        out.write_text(json.dumps({"models": stats}, ensure_ascii=False, indent=2)
                       + "\n", encoding="utf-8")
        print(f"统计已写入：{out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())