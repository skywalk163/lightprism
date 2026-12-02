# -*- coding: utf-8 -*-
"""T-0579：把真训产物的评测结果按「先定后跑」的判定规则汇总成 reports/eval_true_train_<arm>.json。

输入（都在 run 目录里，由 run_a1.sh / run_a0.sh 产出）：

* ``ladder_matrix.json``  —— ``eval_ladder --matrix --json`` 的整体结果（含 blocks[].summary）
* ``matrix_full.json``    —— ``--out`` 目录下的完整结果（含 rows，用于算控制密度最大值）
* ``continuity36.json``   —— 旧 36 条连续性集（裸生成、max-new-tokens=160）

判定规则（跑之前就写在 reports/真训第一轮_2026-12.md 里，这里只是执行）：

* pass    ：L0 结构 ≥ 85% 且 L1 语义 ≥ 25%，空代码 ≤ 20%，控制密度 mean ≤ 5% 且 max ≤ 15%，盲 PASS ≤ 5%
* partial ：L0 结构 60–84% 或 L1 语义 10–24%
* fail    ：L0 结构 < 60% 或 L1 语义 < 10%
* 其余（例如 L0/L1 达标但空代码或控制密度超标）一律按 fail 记，并在 ``verdict_reasons`` 里写清原因。

不看 val loss：本脚本只读评测产物，不读 train_log 的 loss。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

LEVELS = ("L0", "L1", "L2", "L3")

#: 判定阈值（先定后跑，改这里等于改判据）
GATES = {
    "L0_min": 0.85,
    "L1_min": 0.25,
    "empty_code_max": 0.20,
    "control_density_mean_max": 0.05,
    "control_density_max_max": 0.15,
    "blind_pass_max": 0.05,
    "partial_L0": (0.60, 0.85),
    "partial_L1": (0.10, 0.25),
    "fail_L0": 0.60,
    "fail_L1": 0.10,
}


def _load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _blocks(obj: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """兼容两种写法：``--json`` 整体结果里叫 ``matrix``，``matrix_full.json`` 里叫 ``blocks``。"""
    if not obj:
        return []
    for key in ("blocks", "matrix"):
        val = obj.get(key)
        if isinstance(val, list):
            return val
    return []


def _greedy_block(matrix: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    blocks = _blocks(matrix)
    for blk in blocks:
        if blk.get("run") == "greedy":
            return blk
    return blocks[0] if blocks else None


def _rows_by_level(full: Optional[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for blk in _blocks(full):
        if blk.get("run") != "greedy":
            continue
        for row in blk.get("rows") or []:
            out.setdefault(str(row.get("level")), []).append(row)
        break
    return out


def _level_entry(name: str, stat: Dict[str, Any],
                 rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = int(stat.get("n") or 0)
    ctrl = [float((r.get("density") or {}).get("control_density") or 0.0) for r in rows]
    entry = {
        "n": n,
        "semantic_pass": int(stat.get("semantic") or 0),
        "semantic_rate": float(stat.get("semantic_rate") or 0.0),
        "structure_pass": int(stat.get("structure") or 0),
        "structure_rate": float(stat.get("structure_rate") or 0.0),
        "empty_code": int(stat.get("empty_code") or 0),
        "empty_code_rate": float(stat.get("empty_code_rate") or 0.0),
        "blind_pass": int(stat.get("blind_pass") or 0),
        "truncated": int(stat.get("truncated") or 0),
        "control_density_mean": float(stat.get("control_density_mean") or 0.0),
        "decision_density_mean": float(stat.get("decision_density_mean") or 0.0),
        "categories": stat.get("categories") or {},
        "semantic_wilson95": stat.get("semantic_wilson95"),
    }
    if ctrl:
        entry["control_density_max"] = max(ctrl)
    return entry


def build(arm: str, run_dir: Path) -> Dict[str, Any]:
    matrix = _load(run_dir / "ladder_matrix.json")
    full = _load(run_dir / "matrix_full.json")
    cont = _load(run_dir / "continuity36.json")

    payload: Dict[str, Any] = {
        "task": "T-0579",
        "arm": arm,
        "run_dir": str(run_dir).replace("\\", "/"),
        "inputs": {},
        "levels": {},
        "continuity": {},
        "gates": dict(GATES),
        "verdict": "fail",
        "verdict_reasons": [],
    }
    for name, obj in (("ladder_matrix.json", matrix), ("matrix_full.json", full),
                      ("continuity36.json", cont)):
        payload["inputs"][name] = {"present": obj is not None}

    block = _greedy_block(matrix) if matrix else None
    rows_lv = _rows_by_level(full)

    if block:
        summary = block.get("summary") or {}
        for lv in LEVELS:
            stat = summary.get(lv)
            if stat:
                payload["levels"][lv] = _level_entry(lv, stat, rows_lv.get(lv, []))
        allp = summary.get("ALL") or {}
        payload["all"] = _level_entry("ALL", allp, [r for v in rows_lv.values() for r in v])
        payload["greedy"] = {"ckpt": block.get("ckpt_name"), "elapsed_s": block.get("elapsed_s")}

    if cont:
        per = cont.get("continuity") or {}
        for ckpt, stat in per.items():
            payload["continuity"] = {
                "ckpt": ckpt,
                "n": int(stat.get("n") or 0),
                "semantic_pass": int(stat.get("semantic") or 0),
                "semantic_rate": float(stat.get("semantic_rate") or 0.0),
                "structure_rate": float(stat.get("structure_rate") or 0.0),
                "empty_code": int(stat.get("empty_code") or 0),
                "blind_pass": int(stat.get("blind_pass") or 0),
            }
            break

    # ---- 判定 ----
    reasons: List[str] = []
    l0 = payload["levels"].get("L0") or {}
    l1 = payload["levels"].get("L1") or {}
    allp = payload.get("all") or {}
    if not l0 or not l1:
        payload["verdict"] = "fail"
        reasons.append("缺 L0/L1 分级评测数据，无法判定")
    else:
        # 任务卡的判定口径：L0 看结构通过率，L1 看语义通过率
        l0r = float(l0.get("structure_rate") or 0.0)
        l1r = float(l1.get("semantic_rate") or 0.0)
        empty = max(float(l0.get("empty_code_rate") or 0.0), float(l1.get("empty_code_rate") or 0.0))
        ctrl_mean = float(allp.get("control_density_mean") or 0.0)
        ctrl_max = allp.get("control_density_max")
        blind = float(max(
            (l0.get("blind_pass") or 0) / max(1, l0.get("n") or 1),
            (l1.get("blind_pass") or 0) / max(1, l1.get("n") or 1),
        ))

        pass_ok = (l0r >= GATES["L0_min"] and l1r >= GATES["L1_min"]
                   and empty <= GATES["empty_code_max"]
                   and ctrl_mean <= GATES["control_density_mean_max"]
                   and (ctrl_max is None or ctrl_max <= GATES["control_density_max_max"])
                   and blind <= GATES["blind_pass_max"])
        if pass_ok:
            payload["verdict"] = "pass"
        elif l0r < GATES["fail_L0"] or l1r < GATES["fail_L1"]:
            payload["verdict"] = "fail"
            reasons.append(f"L0 结构={l0r:.1%} / L1 语义={l1r:.1%} 触发 fail 线"
                           f"（L0 结构<60% 或 L1 语义<10%）")
        elif (GATES["partial_L0"][0] <= l0r < GATES["partial_L0"][1]) or \
                (GATES["partial_L1"][0] <= l1r < GATES["partial_L1"][1]):
            payload["verdict"] = "partial"
            reasons.append(f"L0 结构={l0r:.1%} / L1 语义={l1r:.1%} 落在 partial 区间")
        else:
            payload["verdict"] = "fail"
            reasons.append(f"L0 结构={l0r:.1%} / L1 语义={l1r:.1%} 达标但附加闸不合格"
                           f"（空代码 {empty:.1%}、控制密度 mean {ctrl_mean:.1%} / max {ctrl_max}、盲 PASS {blind:.1%}）")

        payload["measured"] = {
            "L0_structure_rate": round(l0r, 4),
            "L1_semantic_rate": round(l1r, 4),
            "empty_code_rate_max_L0L1": round(empty, 4),
            "control_density_mean": round(ctrl_mean, 4),
            "control_density_max": (round(ctrl_max, 4) if ctrl_max is not None else None),
            "blind_pass_rate_max_L0L1": round(blind, 4),
        }
        payload["gate_detail"] = {
            "L0_ok": l0r >= GATES["L0_min"],
            "L1_ok": l1r >= GATES["L1_min"],
            "empty_code_ok": empty <= GATES["empty_code_max"],
            "control_mean_ok": ctrl_mean <= GATES["control_density_mean_max"],
            "control_max_ok": (None if ctrl_max is None
                               else ctrl_max <= GATES["control_density_max_max"]),
            "blind_pass_ok": blind <= GATES["blind_pass_max"],
        }
    payload["verdict_reasons"] = reasons or ["全部闸门通过"]
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-0579 评测汇总与判定")
    ap.add_argument("--arm", required=True, help="a0 / a1")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    payload = build(args.arm, Path(args.run_dir))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"判定={payload['verdict']} 写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())