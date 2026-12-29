#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1358 判据复核的只读 shadow rescore（不修改 T-1358 原判定）。

输入（全部为冻结产物，不重新训练）：
  - reports/t1358_guard_L0_480_n0.json      L0@480 30 题原始 guard 明细
  - reports/t1358_attribution_2026-12.json  含 gold 参考解代理（同一 DemoVocab 编码）
  - reports/t1358_shadow_outputs_2026-12.json  冻结 SYN 模型重生成的 L0/L1 30 题明细
  - data/eval/ladder/L0.json / L1.json     题集参考解与 expect

输出（写到 --out，默认 reports/t1358_shadow_rescore_2026-12.json）：
  - 复现校验（重生成 L0 30 题与 guard 冻结明细逐项一致）
  - 原预注册判据实际值（T-1358 官方结论仍为未通过 3/5，本脚本不改变）
  - D1-B 候选：gold 参考解锚定的空白率超额
  - D2-B 候选：去字面量/标识符的骨架哈希多样性（相对 gold 参考解）
  - L1：冻结模型 L1 30 题同驱动评测（语义 stdout==expect 判定）
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from lightprism.demo.train_demo import code_skeleton  # noqa: E402


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-1358 shadow rescore (read-only)")
    ap.add_argument("--guard", default=str(REPO / "reports/t1358_guard_L0_480_n0.json"))
    ap.add_argument("--attr", default=str(REPO / "reports/t1358_attribution_2026-12.json"))
    ap.add_argument("--outputs", default=str(REPO / "reports/t1358_shadow_outputs_2026-12.json"))
    ap.add_argument("--l0-tasks", default=str(REPO / "data/eval/ladder/L0.json"))
    ap.add_argument("--out", default=str(REPO / "reports/t1358_shadow_rescore_2026-12.json"))
    args = ap.parse_args(argv)

    guard = load_json(Path(args.guard))
    attr = load_json(Path(args.attr))
    shadow = load_json(Path(args.outputs))
    l0_tasks = load_json(Path(args.l0_tasks))[:30]
    l1_tasks = load_json(Path(str(args.l0_tasks).replace("L0.json", "L1.json")))[:30]

    # ---- 0. 复现校验：重生成 L0 30 题必须逐项复现冻结 guard -------------------
    gmap = {r["id"]: r for r in guard["rows"]}
    mismatches = []
    for row in shadow["l0"]:
        g = gmap.get(row["id"])
        if g is None:
            mismatches.append({"id": row["id"], "field": "missing_in_guard"})
            continue
        for field in ("counts_toward", "natural_close", "truncated", "code_len", "max_run"):
            if row.get(field) != g.get(field):
                mismatches.append({"id": row["id"], "field": field, "shadow": row.get(field), "guard": g.get(field)})
        if abs(float(row.get("blank_ratio", 0)) - float(g.get("blank_ratio", 0))) > 1e-3:
            mismatches.append({"id": row["id"], "field": "blank_ratio", "shadow": row.get("blank_ratio"), "guard": g.get("blank_ratio")})
    reproduction = {"l0_rows": len(shadow["l0"]), "mismatches": len(mismatches), "ok": not mismatches}

    # ---- 1. 原预注册判据（不改 T-1358 官方未通过记录） -------------------------
    gs = guard.get("summary") or guard
    original = {
        "verdict": "FAIL",
        "criteria_passed": 3,
        "criteria_total": 5,
        "counts_toward": gs.get("counts_toward"),
        "natural_close": gs.get("natural_close"),
        "loop_ge100": gs.get("loop_ge100"),
        "blank_ratio_mean": gs.get("blank_ratio_mean"),
        "unique_fingerprints": gs.get("unique_fingerprints"),
    }

    # ---- 2. D1-B：gold 参考解锚定的空白率超额 ---------------------------------
    gold_rows = {r["id"]: r for r in attr["fingerprint_attribution"]["reference_proxy_30"]["code_only"]["rows"]}
    l0 = shadow["l0"]
    pairs = []
    for row in l0:
        gold = gold_rows.get(row["id"])
        if gold is None:
            continue
        pairs.append({
            "id": row["id"],
            "category": row.get("category", ""),
            "model_blank": row["blank_ratio"],
            "gold_blank": gold["blank_ratio"],
            "excess": round(row["blank_ratio"] - gold["blank_ratio"], 4),
            "max_run": row["max_run"],
            "natural_close": row["natural_close"],
        })
    model_mean = statistics.mean(p["model_blank"] for p in pairs) if pairs else 0.0
    gold_mean = statistics.mean(p["gold_blank"] for p in pairs) if pairs else 0.0
    nonloop = [p for p in pairs if p["max_run"] < 100]
    closed = [p for p in pairs if p["natural_close"]]
    d1 = {
        "gold_blank_mean": round(gold_mean, 4),
        "model_blank_mean": round(model_mean, 4),
        "excess_mean_pp": round((model_mean - gold_mean) * 100, 2),
        "nonloop_n": len(nonloop),
        "nonloop_model_blank_mean": round(statistics.mean(p["model_blank"] for p in nonloop), 4) if nonloop else 0.0,
        "nonloop_gold_blank_mean": round(statistics.mean(p["gold_blank"] for p in nonloop), 4) if nonloop else 0.0,
        "nonloop_excess_pp": round(statistics.mean(p["excess"] for p in nonloop) * 100, 2) if nonloop else 0.0,
        "closed_n": len(closed),
        "closed_model_blank_mean": round(statistics.mean(p["model_blank"] for p in closed), 4) if closed else 0.0,
        "closed_gold_blank_mean": round(statistics.mean(p["gold_blank"] for p in closed), 4) if closed else 0.0,
        "closed_excess_pp": round(statistics.mean(p["excess"] for p in closed) * 100, 2) if closed else 0.0,
        "model_gt_gold_tasks": sum(1 for p in pairs if p["model_blank"] > p["gold_blank"]),
        "overall_tolerance_table": [
            {"tolerance_pp": t, "pass": bool(model_mean <= gold_mean + t / 100.0)}
            for t in (0, 2, 5, 7, 8, 10)
        ],
        "proposed_rule": "硬门：非循环题（max_run<100）的 gold 锚定空白超额 ≤ +2pp；全量 blank_ratio_mean 保留为诊断项",
        "proposed_pass": bool(nonloop and statistics.mean(p["excess"] for p in nonloop) <= 0.02),
        "per_task": pairs,
    }

    # ---- 3. D2-B：骨架哈希多样性（相对 gold 参考解） ---------------------------
    def gold_skeleton(t: Dict[str, Any]) -> str:
        return sha1(code_skeleton(t["reference"]))

    gold_map = {t["id"]: gold_skeleton(t) for t in l0_tasks}
    gold_unique = len(set(gold_map.values()))
    gold_unique_codes = len({sha1(t["reference"]) for t in l0_tasks})
    model_skel_counts = collections.Counter(r["skeleton_sha1"] for r in l0)
    model_unique = len(model_skel_counts)
    model_unique_codes = len({r["code_sha1"] for r in l0})
    gold_fam: Dict[str, set] = collections.defaultdict(set)
    for t in l0_tasks:
        gold_fam[t["id"].rsplit("-", 1)[0]].add(gold_map[t["id"]])
    model_fam: Dict[str, set] = collections.defaultdict(set)
    for r in l0:
        model_fam[r["id"].rsplit("-", 1)[0]].add(r["skeleton_sha1"])
    h2fam: Dict[str, set] = collections.defaultdict(set)
    for r in l0:
        h2fam[r["skeleton_sha1"]].add(r["id"].rsplit("-", 1)[0])
    d2 = {
        "model_unique_skeletons": model_unique,
        "gold_unique_skeletons": gold_unique,
        "model_unique_codes": model_unique_codes,
        "gold_unique_codes": gold_unique_codes,
        "skeleton_group_sizes": sorted(model_skel_counts.values(), reverse=True),
        "gold_per_family_skeletons": {k: len(v) for k, v in sorted(gold_fam.items())},
        "model_per_family_skeletons": {k: len(v) for k, v in sorted(model_fam.items())},
        "cross_family_skeleton_groups": [sorted(v) for v in h2fam.values() if len(v) > 1],
        "proposed_rule": "硬门：30 题去字面量/标识符骨架哈希去重数 ≥ gold 参考解同口径去重数（6），且每族至少 1 个、无跨族骨架同构；原长度指纹降为诊断项",
        "proposed_pass": bool(
            model_unique >= gold_unique
            and all(len(model_fam[k]) >= 1 for k in gold_fam)
            and not any(len(v) > 1 for v in h2fam.values())
        ),
    }

    # ---- 4. L1 30 题语义护栏（同驱动；不推断未跑的基线） ------------------------
    l1_rows = shadow.get("l1", [])
    l1_sum = shadow.get("summary", {}).get("L1", {})
    l1 = {
        "n": len(l1_rows),
        "structure_ok": l1_sum.get("counts_toward"),
        "natural_close": l1_sum.get("natural_close"),
        "truncated": l1_sum.get("truncated"),
        "loop_ge100": l1_sum.get("loop_ge100"),
        "blank_ratio_mean": l1_sum.get("blank_ratio_mean"),
        "check_pass": l1_sum.get("check_pass"),
        "semantic_ok": l1_sum.get("semantic_ok"),
        "semantic_rate": l1_sum.get("semantic_rate"),
        "unique_skeletons": l1_sum.get("unique_skeletons"),
        "unique_codes": l1_sum.get("unique_codes"),
        "baseline_s3_reference": {
            "source": "reports/StageB_消融_2026-12.md（S3 臂：L0 0/60、L1 0/60、语义 ALL 0/220）",
            "semantic": "0/220 (ALL) / L1 0/60",
            "caveat": "T-0715 同驱动 L1 30 题基线未留存（缺口）；此处只引用现有 S3 参考，不声称 T-1358 优于或等价 S3",
        },
        "guardrail_note": "T-1358 L1 语义 0/30 = 0%，不高于 S3 参考 0%；未达到 G2 的 L1 语义 ≥15/60，距 G2 仍远；不改变 T-1358 未通过结论",
        "tasks": [
            {
                "id": r["id"], "check_pass": r.get("check_pass"), "semantic_ok": r.get("semantic_ok"),
                "natural_close": r.get("natural_close"), "code_len": r.get("code_len"),
                "blank_ratio": r.get("blank_ratio"), "check_error": r.get("check_error", ""),
            }
            for r in l1_rows
        ],
    }

    summary = {
        "task": "T-1358 shadow rescore (read-only; T-1358 official verdict unchanged: FAIL 3/5)",
        "generated_from": {
            "guard": Path(args.guard).name,
            "attr": Path(args.attr).name,
            "outputs": Path(args.outputs).name,
            "ckpt": shadow.get("ckpt"),
            "checker_available": shadow.get("checker_available"),
        },
        "reproduction": reproduction,
        "original_pre_registered": original,
        "D1_B": d1,
        "D2_B": d2,
        "L1": l1,
        "shadow_criteria_under_proposed": {
            "counts_toward": bool(gs.get("counts_toward", 0) >= 12),
            "natural_close": bool(gs.get("natural_close", 0) >= 8),
            "loop_ge100": bool(gs.get("loop_ge100", 99) <= 4),
            "D1_B_blank_gold_excess": d1["proposed_pass"],
            "D2_B_skeleton_diversity": d2["proposed_pass"],
            "passed": sum([
                bool(gs.get("counts_toward", 0) >= 12),
                bool(gs.get("natural_close", 0) >= 8),
                bool(gs.get("loop_ge100", 99) <= 4),
                d1["proposed_pass"],
                d2["proposed_pass"],
            ]),
            "total": 5,
            "note": "shadow 仅用于校准；D3 不追溯，T-1358 官方记录仍为 FAIL 3/5",
        },
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "reproduction_ok": reproduction["ok"],
        "D1_B": {k: d1[k] for k in ("model_blank_mean", "gold_blank_mean", "excess_mean_pp", "nonloop_excess_pp", "closed_excess_pp", "proposed_pass")},
        "D2_B": {k: d2[k] for k in ("model_unique_skeletons", "gold_unique_skeletons", "model_unique_codes", "gold_unique_codes", "proposed_pass")},
        "L1": {k: l1[k] for k in ("n", "check_pass", "semantic_ok", "semantic_rate", "blank_ratio_mean")},
        "shadow_passed": summary["shadow_criteria_under_proposed"]["passed"],
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())