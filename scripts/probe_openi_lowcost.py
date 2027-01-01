#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1803：OpenI 1 积分档通道探测记录与成本基准（非阻塞，只读/短时）。

本脚本不常驻、不轮询超过 60 秒、不并发创建多个 DEBUG 任务；默认**只读**：
从 ``openi task list --json`` / ``openi task specs --json`` 快照与 2027-01-01
已记录的探测事件生成 ``reports/openi_lowcost_probe_2027-01.json``，并计算：

* 1–2 积分/小时候选规格表（269 Z100L / 229 GCU T20 / 266 BI-V100 / 333 C500 / 328 NPU910）；
* 2027-01-01 两次 Z100L 镜像拉取失败与 C500 DEBUG 资源不足事件（成本 0、无 start_time）；
* 历史任务启动等待/失败表（由 task list 快照计算 wait_s，缺失项用已记录快照补全）；
* 成本公式 ``每 306 步实验积分 = 单价 × (306 × 实测 s/step / 3600)``，
  C500 锚点 2 × (306 × 8.63 / 3600) ≈ 1.47 分，Z100L 要低于该成本需
  ≤ 17.26 s/step；32GB 显存不能做 950M 门槛实测（建议 ≥40GB）；
* 明确 go/no-go：1 积分档暂不作为常规训练通道（默认 **no-go**），C500 仍为主路径。

可选 ``--probe-z100l-60s`` 才会上报一次 60 秒外部镜像短探测结果（由调用方
先确认镜像公开可达；本脚本自身不创建任务、不伪造探测结果）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
TASK_ID = "T-1803"
SCHEMA_VERSION = 1
STEPS_PER_EXPERIMENT = 306
C500_UNIT_PRICE = 2
C500_S_PER_STEP_ANCHOR = 8.63
C500_VRAM_GB = 64
LOW_COST_VRAM_GB = 32
NINE_FIFTY_M_RECOMMENDED_VRAM_GB = 40

CANDIDATE_SPEC_IDS: Sequence[int] = (269, 229, 266, 333, 328)
SPEC_NOTES = {
    269: "DCU Z100L 1 卡 32GB / 1 分；今天两次镜像拉取 unauthorized，历史 TRAIN 0/3 成功启动 → 暂不可用",
    229: "GCU ENFLAME-T20 1 卡 32GB / 1 分；无本项目 PyTorch/MACA 适配记录 → 未验证，不作为主路径",
    266: "ILUVATAR BI-V100 1 卡 32GB / 1 分；不支持外部镜像，无适配记录 → 未验证，不作为主路径",
    333: "METAX C500 1 卡 64GB / 2 分；已跑通 MIX2（8.63 s/step、峰值 5.6GB）与 982396 在线环境 21s 启动运行 57h45m → 主推",
    328: "NPU ASCEND910 32GB / 2 分；不支持外部镜像，无本项目适配记录 → 未验证",
}

#: 2027-01-01 已记录的探测事件（来源：`docs/plans/lightprism-c500-20270101.md` §3.2 与 T-1803 卡面）。
RECORDED_EVENTS: List[Dict[str, Any]] = [
    {
        "event_id": "z100l_probe_1", "when_utc": "2027-01-01T00:03:55Z",
        "job_type": "DEBUG", "spec_id": 269, "acc_card_type": "Z100L",
        "image_ref": "31e30630b30f41369053b3fb1ae0b1f1 (image.sourcefind.cn:5000/dcu/admin/base/...)",
        "scheduled_to_node": True, "phase": "STOPPED", "started": False,
        "start_time": None, "end_time": None, "wait_s_before_failure": None,
        "failure_event": "Pulling → ErrImagePull / ImagePullBackOff: unauthorized to access repository (dcu/admin/base/...)",
        "cost_points": 0.0, "cost_status": "No deduction record",
        "cleaned_up": True, "source": "lightprism-c500-20270101.md §3.2 / T-1803 背景",
    },
    {
        "event_id": "z100l_probe_2", "when_utc": "2027-01-01T00:05:08Z",
        "job_type": "DEBUG", "spec_id": 269, "acc_card_type": "Z100L",
        "image_ref": "471f9d39... (DTK26.04, image.sourcefind.cn:5000/dcu/admin/base/...)",
        "scheduled_to_node": True, "phase": "STOPPED", "started": False,
        "start_time": None, "end_time": None, "wait_s_before_failure": None,
        "failure_event": "ErrImagePull: unauthorized to access repository",
        "cost_points": 0.0, "cost_status": "No deduction record",
        "cleaned_up": True, "source": "lightprism-c500-20270101.md §3.2 / T-1803 背景",
    },
    {
        "event_id": "c500_debug_probe_986259", "when_utc": "2027-01-01T00:06:16Z",
        "job_type": "DEBUG", "spec_id": 333, "acc_card_type": "C500", "task_id": 986259,
        "image_ref": "torch2.8-metax3.7.1-py312-c500 (image_id 484bcc49067a4b9aa811daac1042041e)",
        "scheduled_to_node": False, "phase": "CENTER_PENDING", "started": False,
        "start_time": None, "end_time": None, "wait_s_before_stop": 40,
        "failure_event": "FailedScheduling: all nodes are unavailable; 25 node(s) resource fit failed",
        "cost_points": 0.0, "cost_status": "No deduction record",
        "cleaned_up": True, "source": "lightprism-c500-20270101.md §3.2",
    },
]

#: 快照里已被清理/不存在的历史任务（记录自更早的 task list 快照）。
RECORDED_HISTORY_TASKS: Dict[int, Dict[str, Any]] = {
    962140: {"id": 962140, "job_type": "DEBUG", "acc_card_type": "Z100L", "phase": "STOPPED",
             "created_unix": 1796945519, "start_time": 1796948849, "end_time": 1796950650,
             "formatted_duration": "00:30:01", "source": "更早 task list --json 快照（已清理）"},
    960508: {"id": 960508, "job_type": "DEBUG", "acc_card_type": "Z100L", "phase": "STOPPED",
             "created_unix": 1796813535, "start_time": 0, "end_time": 0,
             "formatted_duration": "00:00:00", "source": "更早 task list --json 快照（已清理）"},
}
HISTORY_TASK_IDS: Sequence[int] = (985566, 982396, 983030, 982373, 962140, 960608, 960525, 960508)


# ---------------------------------------------------------------------------
# 成本模型（纯函数）
# ---------------------------------------------------------------------------
def points_per_experiment(unit_price_per_hour: float, seconds_per_step: float,
                          steps: int = STEPS_PER_EXPERIMENT) -> float:
    """``每 306 步实验积分 = 单价 × (steps × 实测 s/step / 3600)``。"""
    return float(unit_price_per_hour) * (int(steps) * float(seconds_per_step) / 3600.0)


def lowcost_breakeven_s_per_step(c500_points: float, lowcost_unit_price: float = 1.0,
                                 steps: int = STEPS_PER_EXPERIMENT) -> float:
    """1 积分档要低于 C500 单次实验积分所需的最高 s/step。"""
    return float(c500_points) * 3600.0 / (float(lowcost_unit_price) * int(steps))


# ---------------------------------------------------------------------------
# 快照解析
# ---------------------------------------------------------------------------
def load_json_payload(path: Optional[str], fallback_cmd: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    if path:
        text = Path(path).read_text(encoding="utf-8-sig")
        return json.loads(text)
    if fallback_cmd:
        out = subprocess.run(list(fallback_cmd), capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            raise RuntimeError(f"命令失败: {' '.join(fallback_cmd)} rc={out.returncode}: {out.stderr[:200]}")
        return json.loads(out.stdout)
    return {}


def normalize_tasks(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    data = payload.get("data") if isinstance(payload, Mapping) else None
    items = (data or {}).get("tasks") if isinstance(data, Mapping) else None
    rows: List[Dict[str, Any]] = []
    for it in items or []:
        t = it.get("task") if isinstance(it, Mapping) and isinstance(it.get("task"), Mapping) else it
        if isinstance(t, Mapping):
            rows.append(dict(t))
    return rows


def normalize_specs(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    data = payload.get("data") if isinstance(payload, Mapping) else None
    items = (data or {}).get("specs") if isinstance(data, Mapping) else None
    seen: Dict[int, Dict[str, Any]] = {}
    for s in items or []:
        if isinstance(s, Mapping) and s.get("spec_id") is not None:
            seen.setdefault(int(s["spec_id"]), dict(s))
    return list(seen.values())


def spec_to_row(spec: Mapping[str, Any]) -> Dict[str, Any]:
    price = spec.get("price") if isinstance(spec.get("price"), Mapping) else {}
    try:
        unit = float(price.get("unit_price"))
    except (TypeError, ValueError):
        unit = None
    return {
        "spec_id": int(spec.get("spec_id")),
        "compute_source": spec.get("compute_source"),
        "acc_card_type": spec.get("acc_card_type"),
        "cards": int(spec.get("acc_cards_num") or 0),
        "accelerator_memory_gib": spec.get("accelerator_memory_gib"),
        "cpu_cores": spec.get("cpu_cores"),
        "memory_gib": spec.get("memory_gib"),
        "unit_price_points_per_hour": unit,
        "external_image_supported": bool(spec.get("external_image_supported")),
        "note": SPEC_NOTES.get(int(spec.get("spec_id")), ""),
    }


def task_history_row(t: Mapping[str, Any]) -> Dict[str, Any]:
    created = int(t.get("created_unix") or t.get("created") or 0)
    start = int(t.get("start_time") or 0)
    end = int(t.get("end_time") or 0)
    started = start > 0
    wait_s = (start - created) if (started and created > 0) else None
    if started and end > 0:
        ran_s = end - start
    else:
        ran_s = None
    row = {
        "task_id": int(t.get("id")) if t.get("id") is not None else None,
        "job_type": t.get("job_type"),
        "acc_card_type": t.get("acc_card_type"),
        "phase": t.get("phase"),
        "created_unix": created or None,
        "start_time": start or None,
        "end_time": end or None,
        "wait_s": wait_s,
        "ran_s": ran_s,
        "formatted_duration": t.get("formatted_duration"),
        "started": started,
        "outcome": ("started" if started else
                    ("submit_failed" if str(t.get("phase")) == "SUBMIT_FAILED" else "never_started")),
        "failed_reason": str(t.get("failed_reason") or "")[:160] or None,
        "stop_source": t.get("stop_source"),
        "cost_note": "No deduction record（未启动不计费；以平台详情为准）",
        "source": t.get("source") or "openi task list --json 快照",
    }
    return row


def build_report(*, task_list_payload: Mapping[str, Any], specs_payload: Mapping[str, Any],
                 events: Sequence[Mapping[str, Any]] = RECORDED_EVENTS,
                 recorded_history: Mapping[int, Mapping[str, Any]] = RECORDED_HISTORY_TASKS,
                 external_image_probe: Optional[Mapping[str, Any]] = None,
                 snapshot_note: str = "") -> Dict[str, Any]:
    specs_all = normalize_specs(specs_payload)
    by_id = {int(s["spec_id"]): s for s in specs_all}
    spec_rows: List[Dict[str, Any]] = []
    for sid in CANDIDATE_SPEC_IDS:
        if sid in by_id:
            row = spec_to_row(by_id[sid])
        else:
            row = {"spec_id": sid, "missing_in_specs_snapshot": True, "note": SPEC_NOTES.get(sid, "")}
        spec_rows.append(row)
    c500_row = next((r for r in spec_rows if r.get("spec_id") == 333), {})
    c500_price = float(c500_row.get("unit_price_points_per_hour") or C500_UNIT_PRICE)

    tasks = normalize_tasks(task_list_payload)
    by_task = {int(t["id"]): t for t in tasks if t.get("id") is not None}
    history: List[Dict[str, Any]] = []
    for tid in HISTORY_TASK_IDS:
        if tid in by_task:
            history.append(task_history_row(by_task[tid]))
        elif tid in recorded_history:
            history.append(task_history_row(recorded_history[tid]))
        else:
            history.append({"task_id": tid, "missing": True})

    c500_points = points_per_experiment(c500_price, C500_S_PER_STEP_ANCHOR, STEPS_PER_EXPERIMENT)
    breakeven = lowcost_breakeven_s_per_step(c500_points, 1.0, STEPS_PER_EXPERIMENT)
    cost_model = {
        "formula": "每 306 步实验积分 = 单价 × (306 × 实测 s/step / 3600)",
        "steps": STEPS_PER_EXPERIMENT,
        "c500_anchor": {
            "spec_id": 333, "unit_price_points_per_hour": c500_price,
            "measured_s_per_step": C500_S_PER_STEP_ANCHOR,
            "points_per_306_steps": round(c500_points, 4),
            "points_per_306_steps_text": "≈ 1.47 分",
            "anchor_source": "MIX2 306 步 44.0 分钟 / 8.63 s/step（C500 实测）",
        },
        "lowcost_breakeven": {
            "unit_price_points_per_hour": 1.0,
            "max_s_per_step_to_beat_c500": round(breakeven, 2),
            "max_s_per_step_to_beat_c500_text": "≤ 17.26 s/step（约 17.3，306 步 ≤ 88 min）",
            "note": "若 Z100L 实测 25 s/step 则 1 积分档约 2.13 分/次，比 C500 1.47 分更贵",
        },
        "vram_note": (
            f"1 积分档单卡 {LOW_COST_VRAM_GB}GB 显存无法做 950M 门槛实测"
            f"（950M 资源评估建议 ≥{NINE_FIFTY_M_RECOMMENDED_VRAM_GB}GB；C500 {C500_VRAM_GB}GB 是覆盖 300M/950M 的低价档）"),
    }
    z100l_fail_events = [e for e in events if e.get("acc_card_type") == "Z100L" and not e.get("started")]
    go_no_go = {
        "decision": "no-go",
        "low_cost_tier_as_regular_training_channel": False,
        "c500_remains_primary": True,
        "reason": (
            "2027-01-01 两次 Z100L DEBUG 探测均被调度到节点但镜像拉取 unauthorized（ErrImagePull/ImagePullBackOff），"
            "未启动、无 start_time、成本 0；历史 4 次 Z100L 任务仅 1 次 DEBUG 等待 55m30s 后启动，TRAIN 出现 SUBMIT_FAILED 与 0 秒未启动；"
            "GCU T20 / BI-V100 无本项目适配记录；且即使可用，Z100L 需 ≤17.26 s/step 才比 C500 的 1.47 分更省，32GB 显存也无法做 950M 实测。"
        ),
        "upgrade_condition": "仅在拿到 1 积分档真实启动 + 10–50 步计时证据（且 s/step ≤17.26）后才重新评估是否升级为常规通道",
        "not_a_claim": "两次 Z100L 探测未启动/未测，不写成成功；成本 0 来自平台未扣费记录，不做虚假积分扣费结论",
    }
    external = dict(external_image_probe) if external_image_probe else {
        "attempted": False,
        "reason": ("未确认公开可达的 Z100L 外部镜像地址（--external-image-url 需公开镜像；不盲试），"
                   "本轮 T-1803 不做实际 Z100L 外部镜像短探测；只记录已发生事件与历史证据"),
        "success": False,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_ID,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "snapshot_note": snapshot_note,
        "specs_candidates": spec_rows,
        "observed_events": [dict(e) for e in events],
        "observed_lowcost_failure_count": len(z100l_fail_events),
        "history_startup": history,
        "external_image_probe": external,
        "cost_model": cost_model,
        "go_no_go": go_no_go,
        "safety_notes": [
            "本脚本不常驻、不轮询超过 60 秒、不并发创建多个 DEBUG 任务。",
            "未启动/未测不写成成功；成本 0 仅表示平台未扣费（No deduction record）。",
            "不因 1 积分更便宜否定 C500 主路径；C500 spec 333 仍是常规训练/诊断/探测主通道。",
        ],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-1803 OpenI 1 积分档探测记录与成本基准（只读）")
    ap.add_argument("--task-list-json", default="", help="openi task list --json 快照文件")
    ap.add_argument("--specs-json", default="", help="openi task specs --json 快照文件")
    ap.add_argument("--external-probe-json", default="", help="可选：60s Z100L 外部镜像短探测结果 JSON")
    ap.add_argument("--out", default=str(REPO / "reports" / "openi_lowcost_probe_2027-01.json"))
    ap.add_argument("--snapshot-note", default="")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    task_payload = load_json_payload(args.task_list_json or None,
                                     None if args.task_list_json else ["openi", "task", "list", "--json"])
    specs_payload = load_json_payload(args.specs_json or None,
                                      None if args.specs_json else ["openi", "task", "specs", "--json"])
    ext = None
    if args.external_probe_json:
        ext = json.loads(Path(args.external_probe_json).read_text(encoding="utf-8"))
    rep = build_report(task_list_payload=task_payload, specs_payload=specs_payload,
                       external_image_probe=ext, snapshot_note=args.snapshot_note)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"decision": rep["go_no_go"]["decision"],
                      "specs": len(rep["specs_candidates"]),
                      "events": len(rep["observed_events"]),
                      "history": len(rep["history_startup"]),
                      "c500_points": rep["cost_model"]["c500_anchor"]["points_per_306_steps"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
